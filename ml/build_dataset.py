from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import requests

from pipeline.models.base import ModelCycle, decode_grib2_with_coords
from pipeline.models.ecmwf_aifs import EcmwfAifsAdapter
from pipeline.models.ecmwf_ifs import EcmwfIfsAdapter
from pipeline.models.gfs import parse_gfs_idx
from pipeline.regrid import regrid_to_half_degree

from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    DEFAULT_INIT_STRIDE_DAYS,
    ECMWF_TEST_DIR,
    ERA5_CACHE_DIR,
    GFS_ERA5_DIR,
    GFS_S3_BASE_URL,
    GLOBAL_COL_END,
    GLOBAL_COL_START,
    GLOBAL_ROW_END,
    GLOBAL_ROW_START,
    INIT_CYCLE_UTC,
    LEAD_HOURS,
    ML_DATA_DIR,
    QUALITY_REPORT_PATH,
    STATIC_FIELDS_PATH,
)
from .era5_client import ensure_static_fields, load_cached_era5_slice, populate_era5_cache
from .splits import DEFAULT_SPLIT_SPEC, generate_split_dates

logger = logging.getLogger("ml.build_dataset")

_THREAD_LOCAL = threading.local()

_GFS_ML_VARS: dict[str, tuple[str, str]] = {
    "t2m_k": ("TMP", "2 m above ground"),
    "u10": ("UGRD", "10 m above ground"),
    "v10": ("VGRD", "10 m above ground"),
    "mslp_pa": ("PRMSL", "mean sea level"),
}


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def _request_s3_with_backoff(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    max_retries: int = 6,
) -> requests.Response:
    """Polite S3 requester handling HTTP 503 SlowDown and 429 with jittered exponential backoff."""
    sess = _get_session()
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = sess.get(url, headers=headers, timeout=timeout)
            if resp.status_code in (200, 206):
                return resp
            if resp.status_code == 404:
                return resp
            if resp.status_code in (408, 429, 500, 502, 503, 504):
                if attempt == max_retries:
                    resp.raise_for_status()
                # Extra backoff for S3 503 SlowDown
                base_wait = 1.8 if resp.status_code == 503 else 1.0
                delay = min(base_wait * (2.0**attempt), 30.0) * (0.85 + 0.3 * random.random())
                logger.warning("HTTP %s on %s (retry %d/%d in %.1fs)", resp.status_code, url, attempt + 1, max_retries, delay)
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_err = exc
            if attempt == max_retries:
                raise
            delay = min(1.5 * (2.0**attempt), 30.0) * (0.85 + 0.3 * random.random())
            logger.warning("Network error on %s (%s); retry %d/%d in %.1fs", url, exc, attempt + 1, max_retries, delay)
            time.sleep(delay)
    assert last_err is not None
    raise last_err


def _crop_global_half_deg(global_361x720: np.ndarray) -> np.ndarray:
    sub = global_361x720[GLOBAL_ROW_START:GLOBAL_ROW_END, GLOBAL_COL_START:GLOBAL_COL_END]
    assert sub.shape == (BOX_HEIGHT, BOX_WIDTH)
    return np.ascontiguousarray(sub, dtype=np.float32)


def _fetch_gfs_lead_box(init_date: date, lead_hour: int) -> dict[str, np.ndarray] | None:
    dstr = init_date.strftime("%Y%m%d")
    cyc = f"{INIT_CYCLE_UTC:02d}"
    stem = f"{GFS_S3_BASE_URL}/gfs.{dstr}/{cyc}/atmos/gfs.t{cyc}z.pgrb2.0p50.f{lead_hour:03d}"
    idx_resp = _request_s3_with_backoff(f"{stem}.idx", timeout=20.0)
    if idx_resp.status_code == 404:
        return None

    entries = parse_gfs_idx(idx_resp.text)
    selected: dict[str, Any] = {}
    for key, (var, lev) in _GFS_ML_VARS.items():
        matches = [e for e in entries if e.var == var and e.level == lev]
        if not matches:
            return None
        inst = [e for e in matches if "ave" not in e.forecast_desc.lower()]
        selected[key] = inst[0] if inst else matches[0]

    out: dict[str, np.ndarray] = {}
    for key, entry in selected.items():
        rng = f"bytes={entry.start_byte}-{entry.end_byte}" if entry.end_byte is not None else f"bytes={entry.start_byte}-"
        resp = _request_s3_with_backoff(stem, headers={"Range": rng}, timeout=30.0)
        if resp.status_code not in (200, 206):
            return None
        arr, lats, lons = decode_grib2_with_coords(resp.content)
        half = regrid_to_half_degree(arr, lats=lats, lons=lons)
        out[key] = _crop_global_half_deg(half)

    t2m_c = out["t2m_k"] - np.float32(273.15)
    u10 = out["u10"]
    v10 = out["v10"]
    mslp_hpa = out["mslp_pa"] / np.float32(100.0)

    if not (np.all(np.isfinite(t2m_c)) and np.all(np.isfinite(u10)) and np.all(np.isfinite(v10)) and np.all(np.isfinite(mslp_hpa))):
        return None
    if float(np.min(t2m_c)) < -45.0 or float(np.max(t2m_c)) > 55.0:
        return None
    if float(np.min(mslp_hpa)) < 850.0 or float(np.max(mslp_hpa)) > 1085.0:
        return None

    return {
        "t2m_c": t2m_c,
        "u10": u10,
        "v10": v10,
        "wind_speed_ms": np.hypot(u10, v10).astype(np.float32),
        "mslp_hpa": mslp_hpa,
    }


def date_sample_path(init_date: date, out_dir: Path = GFS_ERA5_DIR) -> Path:
    return out_dir / f"{init_date.strftime('%Y-%m-%d')}.npz"


def is_valid_date_sample(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            leads = tuple(int(x) for x in d["lead_hours"].tolist())
            if leads != LEAD_HOURS:
                return False
            for k in ("gfs_t2m_c", "gfs_u10", "gfs_v10", "gfs_mslp_hpa", "era5_t2m_c", "era5_wind_ms"):
                arr = d[k]
                if arr.shape != (len(LEAD_HOURS), BOX_HEIGHT, BOX_WIDTH):
                    return False
                if not np.all(np.isfinite(arr)):
                    return False
        return True
    except Exception:
        return False


def _build_one_date(
    init_date: date,
    *,
    out_dir: Path = GFS_ERA5_DIR,
    era5_dir: Path = ERA5_CACHE_DIR,
) -> tuple[str, str]:
    """
    Fetches all 6 GFS 00Z leads for `init_date`, pairs with cached ERA5 truth,
    and writes compact float16 `.npz` atomically. Returns (status, detail).
    """
    target = date_sample_path(init_date, out_dir)
    if is_valid_date_sample(target):
        return "skipped", "exists"

    init_dt = datetime(init_date.year, init_date.month, init_date.day, INIT_CYCLE_UTC, 0, tzinfo=timezone.utc)
    n_leads = len(LEAD_HOURS)

    # First verify all 6 ERA5 valid-time targets exist in cache before pulling GFS bytes
    era5_by_lead: list[dict[str, np.ndarray]] = []
    for lh in LEAD_HOURS:
        vt = init_dt + timedelta(hours=lh)
        e_slice = load_cached_era5_slice(vt, cache_dir=era5_dir)
        if e_slice is None:
            return "missing_era5", f"lead +{lh}h valid {vt.strftime('%Y-%m-%dT%HZ')}"
        era5_by_lead.append(e_slice)

    gfs_t2m = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float16)
    gfs_u10 = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float16)
    gfs_v10 = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float16)
    gfs_mslp = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float16)
    era5_t2m = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float16)
    era5_wind = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float16)

    for i, lh in enumerate(LEAD_HOURS):
        fields = _fetch_gfs_lead_box(init_date, lh)
        if fields is None:
            return "missing_gfs", f"lead +{lh}h"
        gfs_t2m[i] = fields["t2m_c"].astype(np.float16)
        gfs_u10[i] = fields["u10"].astype(np.float16)
        gfs_v10[i] = fields["v10"].astype(np.float16)
        gfs_mslp[i] = fields["mslp_hpa"].astype(np.float16)
        era5_t2m[i] = era5_by_lead[i]["t2m_c"].astype(np.float16)
        era5_wind[i] = era5_by_lead[i]["wind_speed_ms"].astype(np.float16)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
    try:
        np.savez_compressed(
            tmp,
            init_date=np.array(init_date.strftime("%Y-%m-%d")),
            init_cycle_utc=np.int16(INIT_CYCLE_UTC),
            lead_hours=np.array(LEAD_HOURS, dtype=np.int16),
            gfs_t2m_c=gfs_t2m,
            gfs_u10=gfs_u10,
            gfs_v10=gfs_v10,
            gfs_mslp_hpa=gfs_mslp,
            era5_t2m_c=era5_t2m,
            era5_wind_ms=era5_wind,
        )
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise

    return "built", "ok"


def ecmwf_test_sample_path(model_id: str, init_date: date, out_dir: Path = ECMWF_TEST_DIR) -> Path:
    return out_dir / model_id / f"{init_date.strftime('%Y-%m-%d')}.npz"


def _fetch_ecmwf_test_date(
    model_id: str,
    init_date: date,
    *,
    out_dir: Path = ECMWF_TEST_DIR,
) -> tuple[str, str]:
    target = ecmwf_test_sample_path(model_id, init_date, out_dir)
    if target.is_file() and target.stat().st_size > 1024:
        try:
            with np.load(target, allow_pickle=False) as d:
                if d["t2m_c"].shape == (len(LEAD_HOURS), BOX_HEIGHT, BOX_WIDTH) and np.all(np.isfinite(d["t2m_c"])):
                    return "skipped", "exists"
        except Exception:
            pass

    adapter = EcmwfIfsAdapter() if model_id == "ifs" else EcmwfAifsAdapter()
    init_dt = datetime(init_date.year, init_date.month, init_date.day, INIT_CYCLE_UTC, 0, tzinfo=timezone.utc)
    # Use GCS ecmwf-open-data mirror first (fast, full 2025-2026 history, zero AWS S3 503 SlowDowns)
    gcs_base = "https://storage.googleapis.com/ecmwf-open-data"
    cycle = ModelCycle(run_time=init_dt, model_id=model_id, source_base_url=gcs_base)
    sess = _get_session()

    n_leads = len(LEAD_HOURS)
    t2m_arr = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float16)
    wind_arr = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float16)

    for i, lh in enumerate(LEAD_HOURS):
        try:
            decoded = adapter.fetch_normalized_fields(
                sess,
                cycle,
                lh,
                required_keys=("temp_k", "u10", "v10"),
                step_hours=6,
                context=None,
            )
        except Exception as exc:
            return "missing", f"lead +{lh}h ({type(exc).__name__})"

        t2m_box = _crop_global_half_deg(decoded["temp_k"]) - np.float32(273.15)
        u_box = _crop_global_half_deg(decoded["u10"])
        v_box = _crop_global_half_deg(decoded["v10"])
        ws_box = np.hypot(u_box, v_box).astype(np.float32)

        if not (np.all(np.isfinite(t2m_box)) and np.all(np.isfinite(ws_box))):
            return "nan", f"lead +{lh}h"

        t2m_arr[i] = t2m_box.astype(np.float16)
        wind_arr[i] = ws_box.astype(np.float16)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
    try:
        np.savez_compressed(
            tmp,
            model=np.array(model_id),
            init_date=np.array(init_date.strftime("%Y-%m-%d")),
            lead_hours=np.array(LEAD_HOURS, dtype=np.int16),
            t2m_c=t2m_arr,
            wind_speed_ms=wind_arr,
        )
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return "built", "ok"


def _compute_quality_report(
    split_dates: dict[str, list[date]],
    missing_gfs: dict[str, str],
    era5_summary: dict[str, Any],
    ecmwf_counts: dict[str, dict[str, int]],
    elapsed_sec: float,
    stride_days: int,
) -> dict[str, Any]:
    """Scans built dataset files to produce a verified data-quality & summary report."""
    counts: dict[str, int] = {}
    t2m_min, t2m_max = float("inf"), float("-inf")
    wind_min, wind_max = float("inf"), float("-inf")
    err_t2m_sum, err_t2m_sq, err_wind_sum, err_wind_sq = 0.0, 0.0, 0.0, 0.0
    n_elems = 0
    outlier_t2m_err = 0
    outlier_wind_err = 0
    nan_files = 0

    for sp, dlist in split_dates.items():
        ok = 0
        for d in dlist:
            p = date_sample_path(d)
            if not p.is_file():
                continue
            with np.load(p, allow_pickle=False) as f:
                gt = f["gfs_t2m_c"].astype(np.float32)
                et = f["era5_t2m_c"].astype(np.float32)
                gu = f["gfs_u10"].astype(np.float32)
                gv = f["gfs_v10"].astype(np.float32)
                gw = np.hypot(gu, gv)
                ew = f["era5_wind_ms"].astype(np.float32)
                if not (np.all(np.isfinite(gt)) and np.all(np.isfinite(et)) and np.all(np.isfinite(gw)) and np.all(np.isfinite(ew))):
                    nan_files += 1
                    continue
                ok += 1
                t2m_min = min(t2m_min, float(np.min(et)), float(np.min(gt)))
                t2m_max = max(t2m_max, float(np.max(et)), float(np.max(gt)))
                wind_min = min(wind_min, float(np.min(ew)), float(np.min(gw)))
                wind_max = max(wind_max, float(np.max(ew)), float(np.max(gw)))
                dt = et - gt
                dw = ew - gw
                err_t2m_sum += float(np.sum(dt))
                err_t2m_sq += float(np.sum(dt * dt))
                err_wind_sum += float(np.sum(dw))
                err_wind_sq += float(np.sum(dw * dw))
                outlier_t2m_err += int(np.sum(np.abs(dt) > 15.0))
                outlier_wind_err += int(np.sum(np.abs(dw) > 20.0))
                n_elems += dt.size
        counts[sp] = ok

    total_bytes = sum(p.stat().st_size for p in ML_DATA_DIR.rglob("*") if p.is_file()) if ML_DATA_DIR.exists() else 0
    gfs_era5_bytes = sum(p.stat().st_size for p in GFS_ERA5_DIR.glob("*.npz")) if GFS_ERA5_DIR.exists() else 0
    ecmwf_bytes = sum(p.stat().st_size for p in ECMWF_TEST_DIR.rglob("*.npz")) if ECMWF_TEST_DIR.exists() else 0

    report = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "region": {
            "latMin": 0.0,
            "latMax": 30.0,
            "lonMin": 90.0,
            "lonMax": 130.0,
            "resolutionDeg": 0.5,
            "shape": [BOX_HEIGHT, BOX_WIDTH],
            "gridPoints": BOX_HEIGHT * BOX_WIDTH,
        },
        "leadHours": list(LEAD_HOURS),
        "initCycleUtc": INIT_CYCLE_UTC,
        "strideDays": stride_days,
        "splitSpec": {
            "train": [DEFAULT_SPLIT_SPEC.train_start.isoformat(), DEFAULT_SPLIT_SPEC.train_end.isoformat()],
            "val": [DEFAULT_SPLIT_SPEC.val_start.isoformat(), DEFAULT_SPLIT_SPEC.val_end.isoformat()],
            "test": [DEFAULT_SPLIT_SPEC.test_start.isoformat(), DEFAULT_SPLIT_SPEC.test_end.isoformat()],
            "gapDays": DEFAULT_SPLIT_SPEC.gap_days,
        },
        "expectedDates": {k: len(v) for k, v in split_dates.items()},
        "completedDates": counts,
        "totalCompletedDates": sum(counts.values()),
        "totalGridLeadSamples": n_elems,
        "missingGfsOrEra5Count": len(missing_gfs),
        "missingDatesSample": dict(list(missing_gfs.items())[:25]),
        "nanFilesCount": nan_files,
        "era5FetchSummary": {k: v for k, v in era5_summary.items() if k != "failures"},
        "ecmwfTestBaselines": ecmwf_counts,
        "stats": {
            "t2mRangeC": [round(t2m_min, 2), round(t2m_max, 2)] if n_elems else None,
            "windRangeMs": [round(wind_min, 2), round(wind_max, 2)] if n_elems else None,
            "meanTargetErrT2mC": round(err_t2m_sum / max(1, n_elems), 4),
            "rmsTargetErrT2mC": round(float(np.sqrt(err_t2m_sq / max(1, n_elems))), 4),
            "meanTargetErrWindMs": round(err_wind_sum / max(1, n_elems), 4),
            "rmsTargetErrWindMs": round(float(np.sqrt(err_wind_sq / max(1, n_elems))), 4),
            "outlierT2mErrGt15C": outlier_t2m_err,
            "outlierWindErrGt20Ms": outlier_wind_err,
        },
        "diskMB": {
            "totalMlDataMB": round(total_bytes / (1024 * 1024), 2),
            "gfsEra5DatasetMB": round(gfs_era5_bytes / (1024 * 1024), 2),
            "ecmwfTestMB": round(ecmwf_bytes / (1024 * 1024), 2),
        },
        "buildElapsedSec": round(elapsed_sec, 1),
    }

    QUALITY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = QUALITY_REPORT_PATH.with_name(f".{QUALITY_REPORT_PATH.stem}.tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp, QUALITY_REPORT_PATH)
    return report


def build_dataset(
    *,
    stride_days: int = DEFAULT_INIT_STRIDE_DAYS,
    max_workers: int = 4,
    skip_ecmwf: bool = False,
    prefer_earthmover: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    workers = max(1, min(4, int(max_workers)))
    split_dates = generate_split_dates(DEFAULT_SPLIT_SPEC, stride_days=stride_days)
    all_dates = split_dates["train"] + split_dates["val"] + split_dates["test"]

    logger.info(
        "Building SE Asia ML dataset (stride=%dd, workers=%d): train=%d, val=%d, test=%d (total=%d dates)",
        stride_days,
        workers,
        len(split_dates["train"]),
        len(split_dates["val"]),
        len(split_dates["test"]),
        len(all_dates),
    )

    # 1. Static elevation & land-sea mask
    ensure_static_fields(STATIC_FIELDS_PATH)

    # 2. Identify dates still missing from gfs_era5 so we only fetch ERA5 timestamps actually needed
    pending_dates = [d for d in all_dates if not is_valid_date_sample(date_sample_path(d))]
    needed_valid_times: set[datetime] = set()
    for d in pending_dates:
        init_dt = datetime(d.year, d.month, d.day, INIT_CYCLE_UTC, 0, tzinfo=timezone.utc)
        for lh in LEAD_HOURS:
            needed_valid_times.add(init_dt + timedelta(hours=lh))

    era5_summary = populate_era5_cache(
        needed_valid_times,
        cache_dir=ERA5_CACHE_DIR,
        max_workers=workers,
        prefer_earthmover=prefer_earthmover,
    )
    gc.collect()

    # 3. Fetch GFS leads & write compact float16 date samples
    missing_gfs: dict[str, str] = {}
    built_count = 0
    skipped_count = len(all_dates) - len(pending_dates)

    if pending_dates:
        logger.info("Fetching GFS 00Z byte-ranges for %d pending dates (%d workers)...", len(pending_dates), workers)
        t_gfs = time.perf_counter()
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_build_one_date, d): d for d in pending_dates}
            for fut in as_completed(futs):
                d = futs[fut]
                done += 1
                try:
                    status, detail = fut.result()
                    if status == "built":
                        built_count += 1
                    elif status == "skipped":
                        skipped_count += 1
                    else:
                        missing_gfs[d.isoformat()] = f"{status}:{detail}"
                except Exception as exc:
                    missing_gfs[d.isoformat()] = f"exception:{exc}"
                if done % 20 == 0 or done == len(pending_dates):
                    logger.info(
                        "  GFS+ERA5 progress: %d/%d (built=%d, missing=%d, %.1fs elapsed)",
                        done,
                        len(pending_dates),
                        built_count,
                        len(missing_gfs),
                        time.perf_counter() - t_gfs,
                    )
        gc.collect()

    # 4. Fetch ECMWF IFS & AIFS baselines on the TEST split (where available on AWS)
    ecmwf_counts: dict[str, dict[str, int]] = {}
    if not skip_ecmwf:
        test_dates = [d for d in split_dates["test"] if is_valid_date_sample(date_sample_path(d))]
        for model_id in ("ifs", "aifs"):
            logger.info("Fetching ECMWF %s test baselines for %d test dates (%d workers)...", model_id.upper(), len(test_dates), workers)
            t_ec = time.perf_counter()
            c_built = 0
            c_skip = 0
            c_miss = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_fetch_ecmwf_test_date, model_id, d): d for d in test_dates}
                for done_i, fut in enumerate(as_completed(futs), 1):
                    try:
                        st, _ = fut.result()
                        if st == "built":
                            c_built += 1
                        elif st == "skipped":
                            c_skip += 1
                        else:
                            c_miss += 1
                    except Exception:
                        c_miss += 1
                    if done_i % 25 == 0 or done_i == len(test_dates):
                        logger.info(
                            "  ECMWF %s progress: %d/%d (built=%d, skip=%d, miss=%d, %.1fs)",
                            model_id.upper(),
                            done_i,
                            len(test_dates),
                            c_built,
                            c_skip,
                            c_miss,
                            time.perf_counter() - t_ec,
                        )
            ecmwf_counts[model_id] = {"built": c_built, "skipped": c_skip, "missing": c_miss, "totalReady": c_built + c_skip}
            gc.collect()

    elapsed = time.perf_counter() - started
    report = _compute_quality_report(
        split_dates=split_dates,
        missing_gfs=missing_gfs,
        era5_summary=era5_summary,
        ecmwf_counts=ecmwf_counts,
        elapsed_sec=elapsed,
        stride_days=stride_days,
    )
    logger.info(
        "Dataset build finished in %.1fs: %s dates complete, %.1f MB on disk -> %s",
        elapsed,
        report["completedDates"],
        report["diskMB"]["totalMlDataMB"],
        QUALITY_REPORT_PATH,
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Build resumable SE Asia GFS + ERA5 (+ test IFS/AIFS) ML dataset")
    parser.add_argument("--stride", type=int, default=DEFAULT_INIT_STRIDE_DAYS, help="Init date stride in days (default: 4)")
    parser.add_argument("--workers", type=int, default=4, help="Max concurrent HTTP workers (capped at 4)")
    parser.add_argument("--skip-ecmwf", action="store_true", help="Skip downloading test-set IFS/AIFS baselines")
    parser.add_argument("--arco-only", action="store_true", help="Use ARCO-ERA5 GCS for all years instead of Earthmover for <=2024")
    args = parser.parse_args(argv)

    report = build_dataset(
        stride_days=args.stride,
        max_workers=args.workers,
        skip_ecmwf=args.skip_ecmwf,
        prefer_earthmover=not args.arco_only,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
