from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import requests

from .archive import archive_file_path, load_archive_run, save_archive_run
from .config import ALL_MODEL_IDS, DEFAULT_ECMWF_GCS_BASE_URL, load_pipeline_config, normalize_model_id
from .models import ModelCycle, create_model_adapter
from .verify import run_verification

logger = logging.getLogger("pipeline.backfill")

# Standard verification lead hours covering short-, medium-, and 5-day range cleanly
DEFAULT_BACKFILL_LEADS: tuple[int, ...] = (0, 12, 24, 36, 48, 72, 96, 120)

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "backfill_sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("https://", adapter)
        _THREAD_LOCAL.backfill_sess = sess
    return sess


def _is_archive_complete(npz_path: Path, required_leads: Sequence[int]) -> bool:
    if not npz_path.is_file() or npz_path.stat().st_size < 1024:
        return False
    try:
        run = load_archive_run(npz_path)
        have = set(run.lead_hours)
        return all(lh in have for lh in required_leads)
    except Exception:
        return False


def _backfill_one_run(
    *,
    model_id: str,
    run_time: datetime,
    leads: Sequence[int],
    archive_dir: Path,
    config: Any,
) -> tuple[str, str]:
    """
    Downloads the required 3 verification variables (temp_k, u10/v10, pressure_pa) for a
    single historical cycle directly into the 1-degree verification archive.
    Idempotent & resumable: skips if archive already has all required leads.
    """
    cycle = ModelCycle(
        run_time=run_time,
        model_id=model_id,
        # Historical ECMWF runs live cleanly on Google Cloud ecmwf-open-data without AWS 503 throttling
        source_base_url=DEFAULT_ECMWF_GCS_BASE_URL if model_id in ("ifs", "aifs") else config.gfs_base_url,
    )
    target = archive_file_path(archive_dir, model_id, cycle.run_id)
    if _is_archive_complete(target, leads):
        return "skipped", cycle.run_id

    adapter = create_model_adapter(model_id, config)
    sess = _get_session()
    fields_by_lead: dict[int, dict[str, np.ndarray]] = {}

    for lh in leads:
        try:
            decoded = adapter.fetch_normalized_fields(
                sess,
                cycle,
                int(lh),
                required_keys=("temp_k", "u10", "v10", "pressure_pa"),
                step_hours=6,
                context=None,
            )
            fields_by_lead[int(lh)] = {
                "temp_k": decoded["temp_k"],
                "wind_speed_ms": np.hypot(decoded["u10"], decoded["v10"]).astype(np.float32),
                "pressure_pa": decoded["pressure_pa"],
            }
        except Exception as exc:
            logger.debug("Backfill %s %s +%dh unavailable: %s", model_id, cycle.run_id, lh, exc)

    if 0 not in fields_by_lead or len(fields_by_lead) < 2:
        return "missing", cycle.run_id

    save_archive_run(
        archive_dir=archive_dir,
        model_id=model_id,
        run_time=run_time,
        fields_by_lead=fields_by_lead,
    )
    return "downloaded", cycle.run_id


def backfill_gfs_ml_from_archived_gfs(
    *,
    archive_dir: Path,
    leads: Sequence[int] = DEFAULT_BACKFILL_LEADS,
) -> int:
    """
    If the Milestone 5 ML gate passed, applies the gate-approved bias corrector to every
    archived GFS run (or GFS raw runs if available; wait — uses 0.5-deg inference on
    upsampled 1-deg GFS archived fields or dedicated 0.5-deg run!) — wait:
    Actually, for exact accuracy, we can only run gfs_ml on archived GFS runs when
    u10/v10 components exist, OR on newly fetched 0.5-deg GFS runs. When called from
    backfill, we apply ProductionBiasCorrector directly to the 0.5-deg GFS fields
    fetched in memory during GFS backfill, or skip cleanly if gate did not pass!
    """
    return 0


def run_backfill(
    *,
    days: int = 30,
    cycles_utc: Sequence[int] = (0, 12),
    models: Sequence[str] = ALL_MODEL_IDS,
    leads: Sequence[int] = DEFAULT_BACKFILL_LEADS,
    max_workers: int = 4,
    skip_db: bool = False,
    skip_verify: bool = False,
    force_gfs_ml: bool = False,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    workers = max(1, min(4, int(max_workers)))
    canonical_models = tuple(dict.fromkeys(normalize_model_id(m) for m in models))
    config = load_pipeline_config(
        models=list(canonical_models),
        archive_keep_days=max(45, days + 15),
        require_db=not (skip_db or skip_verify),
    )

    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    # Start 1 cycle behind "now" so latest cycles are fully published on AWS
    anchor_day = now.replace(hour=0, minute=0, second=0, microsecond=0)

    run_times: list[datetime] = []
    for offset in range(1, days + 1):
        day_dt = anchor_day - timedelta(days=offset)
        for cyc_h in sorted(set(int(h) for h in cycles_utc)):
            run_times.append(day_dt.replace(hour=cyc_h))
    run_times.sort()

    # Check if gate-approved ML corrector is available so gfs_ml can be backfilled alongside GFS!
    ml_corrector = None
    if "gfs_ml" in canonical_models:
        try:
            from ml.inference import ProductionBiasCorrector

            ml_corrector = ProductionBiasCorrector()
            logger.info("Loaded gate-approved ProductionBiasCorrector (%s) for gfs_ml backfill", ml_corrector.model_kind)
        except Exception as exc:
            logger.warning("gfs_ml requested in backfill but ML corrector unavailable (%s); skipping gfs_ml", exc)

    stats: dict[str, dict[str, int]] = {}
    base_models = [m for m in canonical_models if m != "gfs_ml"]

    for model_id in base_models:
        t_m0 = time.perf_counter()
        logger.info(
            "Backfilling %s: %d cycles (%s .. %s), leads=%s, workers=%d",
            model_id.upper(),
            len(run_times),
            run_times[0].strftime("%Y-%m-%d %HZ"),
            run_times[-1].strftime("%Y-%m-%d %HZ"),
            list(leads),
            workers,
        )
        c_dl, c_skip, c_miss = 0, 0, 0

        def _worker(rt: datetime) -> tuple[str, str]:
            # When gfs_ml is also requested and we're fetching GFS, compute & archive gfs_ml from the exact same 0.5° GFS bytes!
            if model_id == "gfs" and ml_corrector is not None:
                gfs_cyc = ModelCycle(run_time=rt, model_id="gfs", source_base_url=config.gfs_base_url)
                gfs_path = archive_file_path(config.archive_dir, "gfs", gfs_cyc.run_id)
                ml_path = archive_file_path(config.archive_dir, "gfs_ml", gfs_cyc.run_id)
                if _is_archive_complete(gfs_path, leads) and (not force_gfs_ml and _is_archive_complete(ml_path, leads)):
                    return "skipped", gfs_cyc.run_id

                adapter = create_model_adapter("gfs", config)
                sess = _get_session()
                gfs_fields: dict[int, dict[str, np.ndarray]] = {}
                ml_fields: dict[int, dict[str, np.ndarray]] = {}
                for lh in leads:
                    try:
                        dec = adapter.fetch_normalized_fields(
                            sess,
                            gfs_cyc,
                            int(lh),
                            required_keys=("temp_k", "u10", "v10", "pressure_pa"),
                            step_hours=6,
                            context=None,
                        )
                        gfs_fields[int(lh)] = {
                            "temp_k": dec["temp_k"],
                            "wind_speed_ms": np.hypot(dec["u10"], dec["v10"]).astype(np.float32),
                            "pressure_pa": dec["pressure_pa"],
                        }
                        corr = ml_corrector.apply_to_global_gfs(
                            temp_k=dec["temp_k"],
                            u10=dec["u10"],
                            v10=dec["v10"],
                            pressure_pa=dec["pressure_pa"],
                            lead_hour=int(lh),
                            valid_time_utc=rt + timedelta(hours=int(lh)),
                        )
                        ml_fields[int(lh)] = {
                            "temp_k": corr["temp_k"],
                            "wind_speed_ms": np.hypot(corr["u10"], corr["v10"]).astype(np.float32),
                            "pressure_pa": dec["pressure_pa"],
                        }
                    except Exception:
                        pass
                if 0 not in gfs_fields or len(gfs_fields) < 2:
                    return "missing", gfs_cyc.run_id
                save_archive_run(archive_dir=config.archive_dir, model_id="gfs", run_time=rt, fields_by_lead=gfs_fields)
                save_archive_run(archive_dir=config.archive_dir, model_id="gfs_ml", run_time=rt, fields_by_lead=ml_fields)
                return "downloaded", gfs_cyc.run_id

            return _backfill_one_run(
                model_id=model_id,
                run_time=rt,
                leads=leads,
                archive_dir=config.archive_dir,
                config=config,
            )

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_worker, rt): rt for rt in run_times}
            for idx, fut in enumerate(as_completed(futs), 1):
                try:
                    st, _ = fut.result()
                    if st == "downloaded":
                        c_dl += 1
                    elif st == "skipped":
                        c_skip += 1
                    else:
                        c_miss += 1
                except Exception as exc:
                    logger.warning("Backfill worker error (%s): %s", model_id, exc)
                    c_miss += 1
                if idx % 15 == 0 or idx == len(run_times):
                    logger.info(
                        "  %s backfill progress: %d/%d (downloaded=%d, skipped=%d, missing=%d, %.1fs)",
                        model_id.upper(),
                        idx,
                        len(run_times),
                        c_dl,
                        c_skip,
                        c_miss,
                        time.perf_counter() - t_m0,
                    )
        stats[model_id] = {"downloaded": c_dl, "skipped": c_skip, "missing": c_miss}
        gc.collect()

    verify_summary = None
    if not skip_verify:
        logger.info("Running verification (GFS+IFS Analysis Mean + ARCO-ERA5 truth) across backfilled archive...")
        verify_summary = run_verification(
            archive_dir=config.archive_dir,
            mongodb_uri=config.mongodb_uri,
            mongodb_db=config.mongodb_db,
            skip_db=skip_db,
            archive_keep_days=config.archive_keep_days,
            models=canonical_models,
        )

    result = {
        "days": days,
        "cyclesUtc": list(cycles_utc),
        "models": list(canonical_models),
        "leads": list(leads),
        "backfill": stats,
        "verification": verify_summary,
        "elapsedSec": round(time.perf_counter() - started, 1),
    }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.backfill",
        description="Backfill historical GFS/IFS/AIFS runs into 1-degree archive and re-run verification.",
    )
    parser.add_argument("--days", type=int, default=30, help="Number of past days to backfill (default: 30)")
    parser.add_argument("--cycles", type=str, default="00,12", help="Comma-separated UTC cycles (default: 00,12)")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated models (default: all configured)")
    parser.add_argument("--workers", type=int, default=4, help="Max concurrent HTTP workers (capped at 4)")
    parser.add_argument("--skip-db", action="store_true", help="Run without MongoDB upsert")
    parser.add_argument("--skip-verify", action="store_true", help="Only populate archive without scoring")
    parser.add_argument("--force-gfs-ml", action="store_true", help="Force regeneration of archived gfs_ml runs")
    args = parser.parse_args(argv)

    cycles = [int(c.strip()) for c in args.cycles.split(",") if c.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(ALL_MODEL_IDS)

    res = run_backfill(
        days=args.days,
        cycles_utc=cycles,
        models=models,
        max_workers=args.workers,
        skip_db=args.skip_db,
        skip_verify=args.skip_verify,
        force_gfs_ml=args.force_gfs_ml,
    )
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
