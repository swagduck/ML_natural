from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from pymongo import ASCENDING, MongoClient

from .archive import (
    ArchivedRun,
    archive_lats_deg,
    archive_lons_deg,
    list_archived_runs,
    load_archive_run,
    prune_old_archives,
)
from .config import ALL_MODEL_IDS, DEFAULT_OUTPUT_DIR, REPO_ROOT, load_pipeline_config, mask_mongo_uri
from .truth import (
    OWN_ANALYSIS_BIAS_NOTE,
    AnalysisTruthProvider,
    Era5TruthProvider,
    TruthFieldBundle,
)

logger = logging.getLogger("pipeline.verify")

VERIFICATION_COLLECTION = "verification"
VERIFICATION_VARIABLES = ("temp", "wind", "pressure")  # Precipitation skipped (no suitable truth in scope)
VERIFICATION_UNITS: dict[str, str] = {
    "temp": "K",
    "wind": "m/s",
    "pressure": "hPa",
}
VERIFICATION_REGIONS = ("global", "tropics", "se_asia")


def cosine_latitude_weights(lats_deg: np.ndarray, lon_count: int = 360) -> np.ndarray:
    """Computes 2D cosine-latitude area weights for a regular (lat, lon) grid."""
    lat_w = np.maximum(np.cos(np.deg2rad(np.asarray(lats_deg, dtype=np.float64))), 0.0)
    return np.broadcast_to(lat_w[:, None], (len(lat_w), lon_count)).copy()


def build_region_mask(
    region: str,
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
) -> np.ndarray:
    """
    Returns a 2D boolean mask (lat, lon) for supported verification regions:
      - 'global':  full globe
      - 'tropics': 30S .. 30N (-30 <= lat <= 30)
      - 'se_asia': 5N .. 25N, 100E .. 115E
    """
    lat_2d = np.asarray(lats_deg, dtype=np.float64)[:, None]
    lon_2d = np.asarray(lons_deg, dtype=np.float64)[None, :]
    if region == "global":
        return np.ones((len(lats_deg), len(lons_deg)), dtype=bool)
    if region == "tropics":
        return np.broadcast_to((lat_2d >= -30.0) & (lat_2d <= 30.0), (len(lats_deg), len(lons_deg))).copy()
    if region == "se_asia":
        return ((lat_2d >= 5.0) & (lat_2d <= 25.0)) & ((lon_2d >= 100.0) & (lon_2d <= 115.0))
    raise ValueError(f"Unknown verification region: {region!r}")


def compute_weighted_rmse_and_bias(
    forecast: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Computes cosine-latitude area-weighted RMSE and bias (forecast - truth).
    Positive bias means forecast is higher/warmer/windier than truth.
    """
    fc = np.asarray(forecast, dtype=np.float64)
    tr = np.asarray(truth, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)

    valid = np.isfinite(fc) & np.isfinite(tr) & np.isfinite(w) & (w > 0.0)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)

    w_sum = float(np.sum(w[valid]))
    if w_sum <= 0.0:
        return 0.0, 0.0

    diff = fc[valid] - tr[valid]
    wv = w[valid]
    bias = float(np.sum(wv * diff) / w_sum)
    mse = float(np.sum(wv * (diff * diff)) / w_sum)
    return float(np.sqrt(max(mse, 0.0))), bias


def compute_rmse_skill_score(model_rmse: float, persistence_rmse: float) -> float:
    """
    Computes RMSE skill score against a persistence baseline:
      SS = 1 - (RMSE_model / RMSE_persistence)
    Returns 0.0 if persistence_rmse is zero (e.g., lead 0h).
    """
    if persistence_rmse <= 1e-9:
        return 0.0
    return float(1.0 - (model_rmse / persistence_rmse))


@dataclass
class _Accumulator:
    mse_sum: float = 0.0
    persist_mse_sum: float = 0.0
    bias_sum: float = 0.0
    n: int = 0
    period_start: datetime | None = None
    period_end: datetime | None = None
    truth_label: str = ""

    def add(self, rmse: float, persist_rmse: float, bias: float, valid_time: datetime, truth_label: str) -> None:
        self.mse_sum += rmse * rmse
        self.persist_mse_sum += persist_rmse * persist_rmse
        self.bias_sum += bias
        self.n += 1
        if self.period_start is None or valid_time < self.period_start:
            self.period_start = valid_time
        if self.period_end is None or valid_time > self.period_end:
            self.period_end = valid_time
        if truth_label:
            self.truth_label = truth_label


def compute_verification_records(
    archive_dir: Path,
    *,
    now_utc: datetime | None = None,
    models: Sequence[str] | None = None,
    include_era5: bool = True,
) -> list[dict[str, Any]]:
    """
    Scores all archived forecast runs whose valid times are observable against
    available truth providers (ERA5 if configured + GFS/IFS analysis mean).
    Returns deterministic aggregated verification documents ready for MongoDB upsert.
    """
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    archive_paths = list_archived_runs(archive_dir, models=models)
    if not archive_paths:
        return []

    runs: list[ArchivedRun] = []
    preloaded: dict[tuple[str, str], ArchivedRun] = {}
    for p in archive_paths:
        try:
            run = load_archive_run(p)
            runs.append(run)
            preloaded[(run.model, run.run_id)] = run
        except Exception as exc:
            logger.warning("Skipping unreadable archive %s: %s", p, exc)

    if not runs:
        return []

    lats = archive_lats_deg()
    lons = archive_lons_deg()
    weights = cosine_latitude_weights(lats, len(lons))
    masks = {reg: build_region_mask(reg, lats, lons) for reg in VERIFICATION_REGIONS}

    analysis_provider = AnalysisTruthProvider(archive_dir, mode="consensus_gfs_ifs", preloaded_runs=preloaded)
    era5_provider = Era5TruthProvider(archive_dir, now_utc=now) if include_era5 else None

    truth_cache: dict[tuple[str, datetime], TruthFieldBundle | None] = {}

    def fetch_truth(provider_key: str, vt: datetime) -> TruthFieldBundle | None:
        ck = (provider_key, vt)
        if ck in truth_cache:
            return truth_cache[ck]
        if provider_key == "era5":
            res = era5_provider.get_truth(vt) if (era5_provider and era5_provider.is_available()) else None
        else:
            res = analysis_provider.get_truth(vt)
        truth_cache[ck] = res
        return res

    # Aggregate keyed by (model, truth_source, region, variable, lead_hour)
    aggs: dict[tuple[str, str, str, str, int], _Accumulator] = defaultdict(_Accumulator)

    provider_keys = ["analysis"]
    if era5_provider and era5_provider.is_available():
        provider_keys.append("era5")

    for run in runs:
        init_idx = run.index_of_lead(0)
        if init_idx is None:
            continue

        for lead_h in run.lead_hours:
            if lead_h <= 0:
                # Lead 0h is the initial state (persistence RMSE = 0); score forecast leads >= 6h
                continue
            valid_time = run.run_time + timedelta(hours=lead_h)
            if valid_time > now:
                continue

            for pkey in provider_keys:
                truth = fetch_truth(pkey, valid_time)
                if truth is None:
                    continue

                for var in VERIFICATION_VARIABLES:
                    fc_field = run.field_at_lead(var, lead_h)
                    persist_field = run.field_at_lead(var, 0)
                    if fc_field is None or persist_field is None:
                        continue
                    tr_field = truth.field_for_variable(var)

                    for reg in VERIFICATION_REGIONS:
                        mask = masks[reg]
                        rmse, bias = compute_weighted_rmse_and_bias(fc_field, tr_field, weights, mask)
                        p_rmse, _ = compute_weighted_rmse_and_bias(persist_field, tr_field, weights, mask)
                        key = (run.model, truth.truth_source, reg, var, int(lead_h))
                        aggs[key].add(rmse, p_rmse, bias, valid_time, truth.truth_label)

    records: list[dict[str, Any]] = []
    for (model, truth_source, region, variable, lead_h), acc in sorted(aggs.items()):
        if acc.n == 0:
            continue
        pooled_rmse = float(np.sqrt(acc.mse_sum / acc.n))
        pooled_persist_rmse = float(np.sqrt(acc.persist_mse_sum / acc.n))
        mean_bias = float(acc.bias_sum / acc.n)
        skill = compute_rmse_skill_score(pooled_rmse, pooled_persist_rmse)

        records.append(
            {
                "model": model,
                "truthSource": truth_source,
                "truthLabel": acc.truth_label or truth_source,
                "region": region,
                "variable": variable,
                "unit": VERIFICATION_UNITS[variable],
                "leadHour": lead_h,
                "rmse": round(pooled_rmse, 4),
                "persistenceRmse": round(pooled_persist_rmse, 4),
                "bias": round(mean_bias, 4),
                "skillScore": round(skill, 4),
                "n": acc.n,
                "periodStart": acc.period_start,
                "periodEnd": acc.period_end,
                "ownAnalysisBiasNote": OWN_ANALYSIS_BIAS_NOTE,
                "updatedAt": now,
            }
        )

    return records


def upsert_verification_records(
    *,
    mongodb_uri: str,
    mongodb_db: str,
    records: Sequence[dict[str, Any]],
) -> int:
    """
    Idempotently writes aggregated verification metrics into MongoDB collection
    `verification` with unique key (model, truthSource, region, variable, leadHour).
    """
    logger.info(
        "Upserting %d verification metric records into MongoDB (%s / db=%s)",
        len(records),
        mask_mongo_uri(mongodb_uri),
        mongodb_db,
    )

    client: MongoClient[dict[str, Any]] = MongoClient(mongodb_uri, serverSelectionTimeoutMS=15_000)
    try:
        db = client[mongodb_db]
        coll = db[VERIFICATION_COLLECTION]
        coll.create_index(
            [
                ("model", ASCENDING),
                ("truthSource", ASCENDING),
                ("region", ASCENDING),
                ("variable", ASCENDING),
                ("leadHour", ASCENDING),
            ],
            unique=True,
            name="idx_verification_key_unique",
        )
        coll.create_index(
            [("region", ASCENDING), ("variable", ASCENDING), ("truthSource", ASCENDING)],
            name="idx_verification_query",
        )

        # Replace stale rows cleanly so recomputing after archive pruning stays exact
        current_keys: set[tuple[str, str, str, str, int]] = set()
        for rec in records:
            key_filter = {
                "model": rec["model"],
                "truthSource": rec["truthSource"],
                "region": rec["region"],
                "variable": rec["variable"],
                "leadHour": rec["leadHour"],
            }
            current_keys.add(
                (rec["model"], rec["truthSource"], rec["region"], rec["variable"], int(rec["leadHour"]))
            )
            coll.update_one(key_filter, {"$set": rec}, upsert=True)

        # Prune any orphaned keys no longer backed by archived runs
        if current_keys:
            for existing in coll.find(
                {},
                {"_id": 1, "model": 1, "truthSource": 1, "region": 1, "variable": 1, "leadHour": 1},
            ):
                ek = (
                    str(existing.get("model", "")),
                    str(existing.get("truthSource", "")),
                    str(existing.get("region", "")),
                    str(existing.get("variable", "")),
                    int(existing.get("leadHour", -1)),
                )
                if ek not in current_keys:
                    coll.delete_one({"_id": existing["_id"]})

        return len(records)
    finally:
        client.close()


DRIFT_MONITOR_MARGIN = 0.10
DRIFT_MIN_RUNS = 5
DRIFT_WINDOWS_DAYS: tuple[int, ...] = (14, 30)
DRIFT_LEADS: tuple[int, ...] = (24, 72)
DRIFT_VARIABLES: tuple[str, ...] = ("temp", "wind")
GFS_V16_UPGRADE_NOTE = "Trained on GFS v16-era data; accuracy may change after a GFS upgrade."


def _load_test_drift_baseline(eval_report_path: Path | None = None) -> tuple[dict[str, dict[str, dict[str, float]]], float, str]:
    """Reads test-period SE Asia gfs_ml/gfs RMSE ratios from evaluation_report.json."""
    candidates = (
        [eval_report_path]
        if eval_report_path is not None
        else [
            REPO_ROOT / "ml" / "artifacts" / "evaluation_report.json",
            DEFAULT_OUTPUT_DIR / "training_report.json",
        ]
    )
    for p in candidates:
        if p and p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                db = data.get("driftBaseline")
                if isinstance(db, dict) and isinstance(db.get("ratios"), dict):
                    margin = float(db.get("margin", DRIFT_MONITOR_MARGIN))
                    desc = str(
                        db.get(
                            "marginDescription",
                            f"Warn when rolling RMSE ratio (gfs_ml / raw_gfs) exceeds test-period ratio by > +{margin:.2f} (or >= 1.0).",
                        )
                    )
                    return db["ratios"], margin, desc
            except Exception:
                pass
    return (
        {},
        DRIFT_MONITOR_MARGIN,
        f"Warn when rolling RMSE ratio (gfs_ml / raw_gfs) exceeds test-period ratio by > +{DRIFT_MONITOR_MARGIN:.2f} (or >= 1.0).",
    )


def compute_drift_monitor(
    archive_dir: Path,
    *,
    now_utc: datetime | None = None,
    eval_report_path: Path | None = None,
    margin_override: float | None = None,
) -> dict[str, Any]:
    """
    Computes rolling 14-day and 30-day closeness-to-ERA5 skill for `gfs_ml` vs raw `gfs`
    over SE Asia (5-25N, 100-115E) at leads 24h and 72h.
    Flags a warning badge when `rmseRatio = gfs_ml / gfs` exceeds `testRatio + margin`
    (or >= 1.0). Purely observational — NEVER disables `gfs_ml` automatically.
    """
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    baseline_ratios, base_margin, margin_desc = _load_test_drift_baseline(eval_report_path)
    margin = float(margin_override) if margin_override is not None else base_margin

    gfs_runs: dict[str, ArchivedRun] = {}
    ml_runs: dict[str, ArchivedRun] = {}
    for p in list_archived_runs(archive_dir, models=("gfs", "gfs_ml")):
        try:
            r = load_archive_run(p)
            if r.model == "gfs":
                gfs_runs[r.run_id] = r
            elif r.model == "gfs_ml":
                ml_runs[r.run_id] = r
        except Exception as exc:
            logger.warning("Skipping unreadable archive in drift monitor %s: %s", p, exc)

    paired_ids = sorted(set(gfs_runs.keys()) & set(ml_runs.keys()))
    lats = archive_lats_deg()
    lons = archive_lons_deg()
    weights = cosine_latitude_weights(lats, len(lons))
    se_mask = build_region_mask("se_asia", lats, lons)

    era5_provider = Era5TruthProvider(archive_dir, now_utc=now)
    era5_cache: dict[datetime, TruthFieldBundle | None] = {}

    def get_era5(vt: datetime) -> TruthFieldBundle | None:
        if vt not in era5_cache:
            era5_cache[vt] = era5_provider.get_truth(vt) if era5_provider.is_available() else None
        return era5_cache[vt]

    # Collect per-(var, lead) paired run MSE observations keyed by valid_time
    obs: dict[tuple[str, int], list[tuple[datetime, float, float]]] = defaultdict(list)
    latest_vt: datetime | None = None

    for rid in paired_ids:
        r_gfs = gfs_runs[rid]
        r_ml = ml_runs[rid]
        for lh in DRIFT_LEADS:
            vt = r_gfs.run_time + timedelta(hours=lh)
            if vt > now:
                continue
            truth = get_era5(vt)
            if truth is None:
                continue
            if latest_vt is None or vt > latest_vt:
                latest_vt = vt
            for var in DRIFT_VARIABLES:
                fg = r_gfs.field_at_lead(var, lh)
                fm = r_ml.field_at_lead(var, lh)
                if fg is None or fm is None:
                    continue
                tr = truth.field_for_variable(var)
                rmse_g, _ = compute_weighted_rmse_and_bias(fg, tr, weights, se_mask)
                rmse_m, _ = compute_weighted_rmse_and_bias(fm, tr, weights, se_mask)
                obs[(var, lh)].append((vt, rmse_g * rmse_g, rmse_m * rmse_m))

    anchor_vt = latest_vt or now
    windows_out: dict[str, dict[str, Any]] = {}
    any_warning = False

    for w_days in DRIFT_WINDOWS_DAYS:
        cutoff = anchor_vt - timedelta(days=w_days)
        rows: list[dict[str, Any]] = []
        win_warn = False

        for var in DRIFT_VARIABLES:
            for lh in DRIFT_LEADS:
                samples = [item for item in obs.get((var, lh), []) if item[0] >= cutoff]
                n = len(samples)
                base_entry = (baseline_ratios.get(var) or {}).get(str(lh))
                test_ratio = float(base_entry["testRatio"]) if base_entry and "testRatio" in base_entry else None
                warn_threshold = round(min(1.0, test_ratio + margin), 4) if test_ratio is not None else 1.0

                if n == 0:
                    rows.append(
                        {
                            "variable": var,
                            "unit": VERIFICATION_UNITS[var],
                            "leadHour": lh,
                            "nRuns": 0,
                            "gfsRmse": None,
                            "gfsMlRmse": None,
                            "rmseRatio": None,
                            "testRatio": test_ratio,
                            "ratioDelta": None,
                            "warnThreshold": warn_threshold,
                            "status": "insufficient",
                        }
                    )
                    continue

                gfs_rmse = float(np.sqrt(np.mean([s[1] for s in samples])))
                ml_rmse = float(np.sqrt(np.mean([s[2] for s in samples])))
                ratio = ml_rmse / max(gfs_rmse, 1e-6)
                delta = (ratio - test_ratio) if test_ratio is not None else None

                if n < DRIFT_MIN_RUNS:
                    status = "insufficient"
                elif ratio >= 1.0 or (test_ratio is not None and ratio > test_ratio + margin):
                    status = "warn"
                    win_warn = True
                    any_warning = True
                else:
                    status = "ok"

                rows.append(
                    {
                        "variable": var,
                        "unit": VERIFICATION_UNITS[var],
                        "leadHour": lh,
                        "nRuns": n,
                        "gfsRmse": round(gfs_rmse, 4),
                        "gfsMlRmse": round(ml_rmse, 4),
                        "rmseRatio": round(ratio, 4),
                        "testRatio": round(test_ratio, 4) if test_ratio is not None else None,
                        "ratioDelta": round(delta, 4) if delta is not None else None,
                        "warnThreshold": warn_threshold,
                        "status": status,
                    }
                )

        valid_times_in_win = [s[0] for vals in obs.values() for s in vals if s[0] >= cutoff]
        windows_out[f"{w_days}d"] = {
            "windowDays": w_days,
            "periodStart": min(valid_times_in_win).strftime("%Y-%m-%dT%H:%M:%SZ") if valid_times_in_win else None,
            "periodEnd": max(valid_times_in_win).strftime("%Y-%m-%dT%H:%M:%SZ") if valid_times_in_win else None,
            "hasWarning": win_warn,
            "metrics": rows,
        }

    return {
        "generatedAt": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "region": "se_asia",
        "regionLabel": "SE Asia (5–25°N, 100–115°E)",
        "truthSource": "era5",
        "truthLabel": "ERA5 Reanalysis (closeness to ERA5; recent months may be preliminary ERA5T)",
        "anchorValidTime": latest_vt.strftime("%Y-%m-%dT%H:%M:%SZ") if latest_vt else None,
        "margin": margin,
        "minRunsForAlert": DRIFT_MIN_RUNS,
        "marginDescription": margin_desc,
        "autoDisablePolicy": "Informational only — GFS-ML is never disabled automatically.",
        "gfsV16UpgradeNote": GFS_V16_UPGRADE_NOTE,
        "resolutionNote": "Live rolling metrics use 1° archived grids vs 0.5° test-period baseline ratios; seasonal wind regime shifts and 1° smoothing can shift ratios.",
        "overallStatus": "warn" if any_warning else ("ok" if latest_vt is not None else "insufficient"),
        "windows": windows_out,
    }


def write_drift_monitor_json(drift_payload: dict[str, Any], output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "drift_monitor.json"
    tmp = out_path.with_name(f".{out_path.stem}.tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(drift_payload, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


def run_verification(
    *,
    archive_dir: Path,
    mongodb_uri: str | None = None,
    mongodb_db: str | None = None,
    skip_db: bool = False,
    archive_keep_days: int = 45,
    models: Sequence[str] | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    prune_info = prune_old_archives(archive_dir, keep_days=archive_keep_days)
    records = compute_verification_records(archive_dir, models=models)
    written = 0
    if not skip_db and mongodb_uri and mongodb_db:
        written = upsert_verification_records(
            mongodb_uri=mongodb_uri,
            mongodb_db=mongodb_db,
            records=records,
        )

    drift_payload = compute_drift_monitor(archive_dir)
    write_drift_monitor_json(drift_payload, output_dir=output_dir)

    truth_sources = sorted({r["truthSource"] for r in records})
    models_scored = sorted({r["model"] for r in records})
    max_n = max((r["n"] for r in records), default=0)

    summary = {
        "recordsComputed": len(records),
        "recordsWritten": written,
        "modelsScored": models_scored,
        "truthSources": truth_sources,
        "maxSampleRuns": max_n,
        "driftMonitorStatus": drift_payload["overallStatus"],
        "archive": prune_info,
    }
    logger.info(
        "Verification complete: records=%d models=%s truth=%s max_n=%d archive=%.2f MB (%d files)",
        summary["recordsComputed"],
        summary["modelsScored"],
        summary["truthSources"],
        summary["maxSampleRuns"],
        prune_info["totalMB"],
        prune_info["fileCount"],
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    parser = argparse.ArgumentParser(
        prog="python -m pipeline.verify",
        description="Compute cosine-latitude weighted forecast RMSE, bias, and persistence skill score from archived runs.",
    )
    parser.add_argument("--archive-dir", type=Path, default=None, help="Archive directory (default: pipeline/archive)")
    parser.add_argument("--keep-days", type=int, default=None, help="Archive retention days (default: 45)")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated models (default: gfs,ifs,aifs)")
    parser.add_argument("--skip-db", action="store_true", help="Compute scores without writing to MongoDB")
    args = parser.parse_args(argv)

    model_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(ALL_MODEL_IDS)
    config = load_pipeline_config(
        archive_dir=args.archive_dir,
        archive_keep_days=args.keep_days,
        models=model_list,
        require_db=not args.skip_db,
    )

    run_verification(
        archive_dir=config.archive_dir,
        mongodb_uri=config.mongodb_uri,
        mongodb_db=config.mongodb_db,
        skip_db=args.skip_db,
        archive_keep_days=config.archive_keep_days,
        models=config.models,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
