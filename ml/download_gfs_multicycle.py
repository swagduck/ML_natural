from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import random
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import requests

from pipeline.models.base import decode_grib2_with_coords
from pipeline.models.gfs import parse_gfs_idx
from pipeline.regrid import regrid_to_half_degree

from .config import (
    BOX_HEIGHT,
    BOX_LAT_MAX,
    BOX_LAT_MIN,
    BOX_LON_MAX,
    BOX_LON_MIN,
    BOX_WIDTH,
    GFS_ERA5_DIR,
    GFS_S3_BASE_URL,
    GLOBAL_COL_END,
    GLOBAL_COL_START,
    GLOBAL_ROW_END,
    GLOBAL_ROW_START,
    LEAD_HOURS as M5_LEAD_HOURS,
    ML_DATA_DIR,
    ML_MODELS_DIR,
    STATIC_FIELDS_PATH,
)
from .dataset_io import load_static_fields
from .splits import DEFAULT_SPLIT_SPEC, generate_split_dates
from .stations_io import (
    ML_STATIONS_DIR,
    STATION_CATALOG_PATH,
    STATIONS_DOCS_DIR,
    STATIONS_OBS_DIR,
    assess_station_coastal_flag,
    bilinear_sample_box,
    classify_station_region,
    download_station_obs,
)

logger = logging.getLogger("ml.download_gfs_multicycle")

GFS_MULTICYCLE_DIR = ML_DATA_DIR / "gfs_multicycle"
GFS_MULTICYCLE_OPT_DIR = ML_DATA_DIR / "gfs_multicycle_opt"
M7_QUALITY_REPORT_PATH = ML_DATA_DIR / "gfs_multicycle_quality_report.json"
M7_STATION_CATALOG_PATH = ML_STATIONS_DIR / "station_catalog_m7.json"

ALL_CYCLES_UTC: tuple[int, ...] = (0, 6, 12, 18)
CORE_LEADS_H: tuple[int, ...] = (0, 6, 12, 24, 48, 72, 120)
EXTRA_3H_LEADS_H: tuple[int, ...] = (3, 9, 15, 21)
OP30D_LEADS_H: tuple[int, ...] = (0, 3, 6, 9, 12, 18, 24, 48)

DEFAULT_TRAIN_STRIDE_DAYS = 20  # 55 init dates across 2022-01-01..2024-12-24
DEFAULT_VAL_STRIDE_DAYS = 12    # 15 init dates across 2025-01-01..2025-06-22
# Test uses the exact 125 locked M5/M6 test dates (stride 4, 2025-07-01..2026-11-09)
OP30D_START_DATE = date(2026, 10, 30)
OP30D_END_DATE = date(2026, 11, 27)
OP30D_STRIDE_DAYS = 3

MIN_TRAIN_3H_FRAC = 0.40

_CORE_GFS_VARS: dict[str, tuple[str, str]] = {
    "t2m_k": ("TMP", "2 m above ground"),
    "rh2m_pct": ("RH", "2 m above ground"),
    "u10": ("UGRD", "10 m above ground"),
    "v10": ("VGRD", "10 m above ground"),
    "mslp_pa": ("PRMSL", "mean sea level"),
}

_OPT_GFS_VARS: dict[str, tuple[str, str]] = {
    "tcdc_pct": ("TCDC", "entire atmosphere"),
    "rh2m_pct": ("RH", "2 m above ground"),
    "t850_k": ("TMP", "850 mb"),
    "u850": ("UGRD", "850 mb"),
    "v850": ("VGRD", "850 mb"),
}

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def _request_s3_with_backoff(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 35.0,
    max_retries: int = 6,
) -> requests.Response:
    sess = _get_session()
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = sess.get(url, headers=headers, timeout=timeout)
            if resp.status_code in (200, 206, 404):
                return resp
            if resp.status_code in (408, 429, 500, 502, 503, 504):
                if attempt == max_retries:
                    resp.raise_for_status()
                base_wait = 2.0 if resp.status_code == 503 else 1.0
                delay = min(base_wait * (2.0**attempt), 35.0) * (0.85 + 0.3 * random.random())
                logger.warning(
                    "HTTP %s on %s (retry %d/%d in %.1fs)",
                    resp.status_code,
                    url,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_err = exc
            if attempt == max_retries:
                raise
            delay = min(1.5 * (2.0**attempt), 35.0) * (0.85 + 0.3 * random.random())
            logger.warning("Network error on %s (%s); retry %d/%d in %.1fs", url, exc, attempt + 1, max_retries, delay)
            time.sleep(delay)
    assert last_err is not None
    raise last_err


def _crop_global_half_deg(global_361x720: np.ndarray) -> np.ndarray:
    sub = global_361x720[GLOBAL_ROW_START:GLOBAL_ROW_END, GLOBAL_COL_START:GLOBAL_COL_END]
    assert sub.shape == (BOX_HEIGHT, BOX_WIDTH)
    return np.ascontiguousarray(sub, dtype=np.float32)


def _stride_dates(start: date, end: date, stride_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur += timedelta(days=stride_days)
    return out


def generate_m7_schedule(
    *,
    train_stride: int = DEFAULT_TRAIN_STRIDE_DAYS,
    val_stride: int = DEFAULT_VAL_STRIDE_DAYS,
) -> dict[str, list[tuple[date, int, int]]]:
    """
    Returns exact deterministic `(init_date, cycle_utc, lead_hour)` schedules for:
      - train: 2022-01-01..2024-12-24 (stride `train_stride`)
      - val:   2025-01-01..2025-06-22 (stride `val_stride`)
      - test:  exact 125 locked M5/M6 test dates (2025-07-01..2026-11-09, stride 4)
      - op30d: recent 30-day operational check (2026-10-30..2026-11-27, stride 3)
    On ~25% of dates (every 4th date index), adds 3-hourly leads `(3, 9, 15, 21)`.
    """
    m5_splits = generate_split_dates(DEFAULT_SPLIT_SPEC)
    train_dates = _stride_dates(DEFAULT_SPLIT_SPEC.train_start, DEFAULT_SPLIT_SPEC.train_end, train_stride)
    val_dates = _stride_dates(DEFAULT_SPLIT_SPEC.val_start, DEFAULT_SPLIT_SPEC.val_end, val_stride)
    test_dates = list(m5_splits["test"])
    op30d_dates = _stride_dates(OP30D_START_DATE, OP30D_END_DATE, OP30D_STRIDE_DAYS)

    def _expand(dates: list[date], core_leads: tuple[int, ...], add_3h: bool) -> list[tuple[date, int, int]]:
        tasks: list[tuple[date, int, int]] = []
        for idx, d in enumerate(dates):
            leads = list(core_leads)
            if add_3h and (idx % 4 == 0):
                leads.extend(EXTRA_3H_LEADS_H)
            leads = sorted(set(leads))
            for cyc in ALL_CYCLES_UTC:
                for lh in leads:
                    tasks.append((d, cyc, lh))
        return tasks

    return {
        "train": _expand(train_dates, CORE_LEADS_H, add_3h=True),
        "val": _expand(val_dates, CORE_LEADS_H, add_3h=True),
        "test": _expand(test_dates, CORE_LEADS_H, add_3h=True),
        "op30d": _expand(op30d_dates, OP30D_LEADS_H, add_3h=False),
    }


def generate_opt_ablation_schedule(
    *,
    train_stride: int = DEFAULT_TRAIN_STRIDE_DAYS,
    val_stride: int = DEFAULT_VAL_STRIDE_DAYS,
) -> list[tuple[date, int, int]]:
    """
    Compact validation-only ablation schedule for Step 2 optional GFS variables
    (TCDC, RH 2m, TMP 850 hPa, U/V 850 hPa):
      - Every 3rd train date (~19 dates) + all 15 val dates
      - All 4 cycles (00/06/12/18Z)
      - Leads (12, 24) -> covers all 4 synoptic diurnal hours (00Z/06Z/12Z/18Z) evenly
      - Total: ~272 leads (~18 min download, zero test dates touched!).
    """
    train_dates = _stride_dates(DEFAULT_SPLIT_SPEC.train_start, DEFAULT_SPLIT_SPEC.train_end, train_stride)[::3]
    val_dates = _stride_dates(DEFAULT_SPLIT_SPEC.val_start, DEFAULT_SPLIT_SPEC.val_end, val_stride)
    tasks: list[tuple[date, int, int]] = []
    for d in train_dates + val_dates:
        for cyc in ALL_CYCLES_UTC:
            for lh in (12, 24):
                tasks.append((d, cyc, lh))
    return tasks


def crop_path(init_date: date, cycle_utc: int, lead_hour: int, root: Path = GFS_MULTICYCLE_DIR) -> Path:
    return root / init_date.strftime("%Y-%m-%d") / f"{cycle_utc:02d}" / f"f{lead_hour:03d}.npz"


def is_valid_crop(path: Path, required_keys: Sequence[str] = ("t2m_c", "u10", "v10", "mslp_hpa", "rh2m_pct")) -> bool:
    if not path.is_file() or path.stat().st_size < 512:
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            for k in required_keys:
                if k not in d:
                    return False
                arr = d[k]
                if arr.shape != (BOX_HEIGHT, BOX_WIDTH) or not np.all(np.isfinite(arr)):
                    return False
        return True
    except Exception:
        return False


def _save_crop_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
    try:
        np.savez_compressed(tmp, **{k: np.asarray(v, dtype=np.float16) for k, v in arrays.items()})
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _try_reuse_from_gfs_era5(init_date: date, cycle_utc: int, lead_hour: int, out_path: Path) -> bool:
    """Reuses existing 00Z regional GFS crop from ml/data/gfs_era5 with zero S3 network traffic."""
    if cycle_utc != 0 or lead_hour not in M5_LEAD_HOURS:
        return False
    src = GFS_ERA5_DIR / f"{init_date.strftime('%Y-%m-%d')}.npz"
    if not src.is_file():
        return False
    try:
        with np.load(src, allow_pickle=False) as d:
            leads = [int(x) for x in d["lead_hours"].tolist()]
            if lead_hour not in leads:
                return False
            li = leads.index(lead_hour)
            t2m = d["gfs_t2m_c"][li].astype(np.float32)
            u10 = d["gfs_u10"][li].astype(np.float32)
            v10 = d["gfs_v10"][li].astype(np.float32)
            mslp = d["gfs_mslp_hpa"][li].astype(np.float32)
        if not (np.all(np.isfinite(t2m)) and np.all(np.isfinite(u10)) and np.all(np.isfinite(v10)) and np.all(np.isfinite(mslp))):
            return False
        _save_crop_atomic(out_path, {"t2m_c": t2m, "u10": u10, "v10": v10, "mslp_hpa": mslp})
        return True
    except Exception:
        return False


def _select_idx_entries(entries: list[Any], var_spec: dict[str, tuple[str, str]]) -> dict[str, Any] | None:
    selected: dict[str, Any] = {}
    for key, (var, lev) in var_spec.items():
        matches = [e for e in entries if e.var == var and e.level == lev]
        if not matches:
            return None
        inst = [e for e in matches if "ave" not in e.forecast_desc.lower()]
        selected[key] = inst[0] if inst else matches[0]
    return selected


def _fetch_grib_entries_merged(stem: str, selected: dict[str, Any]) -> tuple[dict[str, np.ndarray] | None, int]:
    """
    Fetches selected GRIB2 entries from S3, coalescing strictly contiguous byte ranges
    (e.g. UGRD+VGRD are 1 byte apart) to save HTTP round-trips without downloading wasted bytes.
    """
    ordered = sorted(selected.items(), key=lambda kv: kv[1].start_byte)
    groups: list[list[tuple[str, Any]]] = []
    for key, entry in ordered:
        if (
            groups
            and groups[-1][-1][1].end_byte is not None
            and entry.start_byte == groups[-1][-1][1].end_byte + 1
        ):
            groups[-1].append((key, entry))
        else:
            groups.append([(key, entry)])

    out: dict[str, np.ndarray] = {}
    total_bytes = 0
    for grp in groups:
        start_b = grp[0][1].start_byte
        end_b = grp[-1][1].end_byte
        rng = f"bytes={start_b}-{end_b}" if end_b is not None else f"bytes={start_b}-"
        resp = _request_s3_with_backoff(stem, headers={"Range": rng}, timeout=35.0)
        if resp.status_code not in (200, 206):
            return None, total_bytes
        buf = resp.content
        total_bytes += len(buf)
        for key, entry in grp:
            rel_start = entry.start_byte - start_b
            rel_end = (entry.end_byte - start_b + 1) if entry.end_byte is not None else len(buf)
            chunk = buf[rel_start:rel_end]
            arr, lats, lons = decode_grib2_with_coords(chunk)
            half = regrid_to_half_degree(arr, lats=lats, lons=lons)
            out[key] = _crop_global_half_deg(half)
    return out, total_bytes


def _fetch_single_rh2m(init_date: date, cycle_utc: int, lead_hour: int) -> tuple[np.ndarray | None, int]:
    """Fetches RH:2m from local opt cache if present, else via 1 byte-range S3 GET (~230 KB)."""
    opt_p = crop_path(init_date, cycle_utc, lead_hour, root=GFS_MULTICYCLE_OPT_DIR)
    if opt_p.is_file():
        try:
            with np.load(opt_p, allow_pickle=False) as od:
                if "rh2m_pct" in od:
                    rh = np.clip(od["rh2m_pct"].astype(np.float32), 0.0, 100.0)
                    if rh.shape == (BOX_HEIGHT, BOX_WIDTH) and np.all(np.isfinite(rh)):
                        return rh, 0
        except Exception:
            pass

    dstr = init_date.strftime("%Y%m%d")
    cyc = f"{cycle_utc:02d}"
    stem = f"{GFS_S3_BASE_URL}/gfs.{dstr}/{cyc}/atmos/gfs.t{cyc}z.pgrb2.0p50.f{lead_hour:03d}"
    idx_resp = _request_s3_with_backoff(f"{stem}.idx", timeout=25.0)
    if idx_resp.status_code == 404:
        return None, 0
    net_b = len(idx_resp.content)
    entries = parse_gfs_idx(idx_resp.text)
    selected = _select_idx_entries(entries, {"rh2m_pct": ("RH", "2 m above ground")})
    if selected is None:
        return None, net_b
    decoded, gb = _fetch_grib_entries_merged(stem, selected)
    net_b += gb
    if decoded is None:
        return None, net_b
    rh = np.clip(decoded["rh2m_pct"], 0.0, 100.0).astype(np.float32)
    if not np.all(np.isfinite(rh)):
        return None, net_b
    return rh, net_b


def fetch_and_store_core_crop(
    init_date: date,
    cycle_utc: int,
    lead_hour: int,
    *,
    out_root: Path = GFS_MULTICYCLE_DIR,
    force: bool = False,
) -> tuple[str, int]:
    """Returns (status, bytes_downloaded) where status in ('cached', 'reused_era5', 'backfilled_rh2m', 'downloaded', 'missing', 'error')."""
    out_path = crop_path(init_date, cycle_utc, lead_hour, root=out_root)
    if not force and is_valid_crop(out_path):
        return "cached", 0

    # If the 4 core fields already exist on disk (or can be reused from gfs_era5), only fetch RH 2m (~230 KB)!
    base_keys = ("t2m_c", "u10", "v10", "mslp_hpa")
    have_base = (not force) and (
        is_valid_crop(out_path, required_keys=base_keys)
        or _try_reuse_from_gfs_era5(init_date, cycle_utc, lead_hour, out_path)
    )
    if have_base:
        try:
            rh, nb = _fetch_single_rh2m(init_date, cycle_utc, lead_hour)
            if rh is None:
                return "missing", nb
            with np.load(out_path, allow_pickle=False) as d:
                payload = {k: d[k].astype(np.float32) for k in base_keys}
            payload["rh2m_pct"] = rh
            _save_crop_atomic(out_path, payload)
            return ("reused_era5" if nb == 0 else "backfilled_rh2m"), nb
        except Exception as exc:
            logger.warning("Failed RH2m backfill %s %02dZ f%03d: %s", init_date, cycle_utc, lead_hour, exc)
            return "error", 0

    dstr = init_date.strftime("%Y%m%d")
    cyc = f"{cycle_utc:02d}"
    stem = f"{GFS_S3_BASE_URL}/gfs.{dstr}/{cyc}/atmos/gfs.t{cyc}z.pgrb2.0p50.f{lead_hour:03d}"
    try:
        idx_resp = _request_s3_with_backoff(f"{stem}.idx", timeout=25.0)
        if idx_resp.status_code == 404:
            return "missing", 0
        net_bytes = len(idx_resp.content)
        entries = parse_gfs_idx(idx_resp.text)
        selected = _select_idx_entries(entries, _CORE_GFS_VARS)
        if selected is None:
            return "missing", net_bytes
        decoded, gb = _fetch_grib_entries_merged(stem, selected)
        net_bytes += gb
        if decoded is None:
            return "missing", net_bytes

        t2m_c = decoded["t2m_k"] - np.float32(273.15)
        rh2m_pct = np.clip(decoded["rh2m_pct"], 0.0, 100.0).astype(np.float32)
        u10 = decoded["u10"]
        v10 = decoded["v10"]
        mslp_hpa = decoded["mslp_pa"] / np.float32(100.0)
        if not (
            np.all(np.isfinite(t2m_c))
            and np.all(np.isfinite(rh2m_pct))
            and np.all(np.isfinite(u10))
            and np.all(np.isfinite(v10))
            and np.all(np.isfinite(mslp_hpa))
        ):
            return "error", net_bytes
        if float(np.min(t2m_c)) < -45.0 or float(np.max(t2m_c)) > 55.0:
            return "error", net_bytes
        if float(np.min(mslp_hpa)) < 850.0 or float(np.max(mslp_hpa)) > 1085.0:
            return "error", net_bytes

        _save_crop_atomic(
            out_path,
            {"t2m_c": t2m_c, "rh2m_pct": rh2m_pct, "u10": u10, "v10": v10, "mslp_hpa": mslp_hpa},
        )
        return "downloaded", net_bytes
    except Exception as exc:
        logger.warning("Failed core crop %s %02dZ f%03d: %s", init_date, cycle_utc, lead_hour, exc)
        return "error", 0


def fetch_and_store_opt_crop(
    init_date: date,
    cycle_utc: int,
    lead_hour: int,
    *,
    out_root: Path = GFS_MULTICYCLE_OPT_DIR,
    force: bool = False,
) -> tuple[str, int]:
    req_keys = ("tcdc_pct", "rh2m_pct", "t850_c", "u850", "v850")
    out_path = crop_path(init_date, cycle_utc, lead_hour, root=out_root)
    if not force and is_valid_crop(out_path, required_keys=req_keys):
        return "cached", 0

    dstr = init_date.strftime("%Y%m%d")
    cyc = f"{cycle_utc:02d}"
    stem = f"{GFS_S3_BASE_URL}/gfs.{dstr}/{cyc}/atmos/gfs.t{cyc}z.pgrb2.0p50.f{lead_hour:03d}"
    try:
        idx_resp = _request_s3_with_backoff(f"{stem}.idx", timeout=25.0)
        if idx_resp.status_code == 404:
            return "missing", 0
        net_bytes = len(idx_resp.content)
        entries = parse_gfs_idx(idx_resp.text)
        selected = _select_idx_entries(entries, _OPT_GFS_VARS)
        if selected is None:
            return "missing", net_bytes
        decoded, gb = _fetch_grib_entries_merged(stem, selected)
        net_bytes += gb
        if decoded is None:
            return "missing", net_bytes

        tcdc = np.clip(decoded["tcdc_pct"], 0.0, 100.0).astype(np.float32)
        rh2m = np.clip(decoded["rh2m_pct"], 0.0, 100.0).astype(np.float32)
        t850_c = decoded["t850_k"] - np.float32(273.15)
        u850 = decoded["u850"]
        v850 = decoded["v850"]
        if not all(np.all(np.isfinite(x)) for x in (tcdc, rh2m, t850_c, u850, v850)):
            return "error", net_bytes

        _save_crop_atomic(
            out_path,
            {"tcdc_pct": tcdc, "rh2m_pct": rh2m, "t850_c": t850_c, "u850": u850, "v850": v850},
        )
        return "downloaded", net_bytes
    except Exception as exc:
        logger.warning("Failed opt crop %s %02dZ f%03d: %s", init_date, cycle_utc, lead_hour, exc)
        return "error", 0


def build_m7_station_catalog(*, max_workers: int = 4) -> dict[str, Any]:
    """
    Defines BOTH M7 station sets reusing ml/data/stations/:
      (i)  Locked M6 evaluation set (406 T2m / 369 Wind from station_catalog.json)
      (ii) Wider M7 training set: all candidate box stations with >= 40% valid obs at
           3-hourly slots (00,03,06,09,12,15,18,21Z, +-30 min) across 2022-2024.
    Downloads any missing 2022-2024 candidate stations (those with >= 3,000 raw obs in
    ghcnh-inventory.txt outside the M6 443) politely into ml/data/stations/obs/.
    """
    t0 = time.perf_counter()
    m6_cat = json.loads(STATION_CATALOG_PATH.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {st["id"]: dict(st) for st in m6_cat["stations"]}

    # Scan full GHCNh station list + inventory for extra 2022-2024 training candidates
    countries: dict[str, str] = {}
    ct_path = STATIONS_DOCS_DIR / "ghcn-countries.txt"
    if ct_path.is_file():
        for line in ct_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if len(line) >= 4:
                countries[line[:2].strip()] = line[3:].strip()
    box_meta: dict[str, dict[str, str]] = {}
    with (STATIONS_DOCS_DIR / "ghcnh-station-list.csv").open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                lat = float(row["LATITUDE"])
                lon = float(row["LONGITUDE"])
                elev = float((row.get("ELEVATION") or "").strip())
            except (ValueError, TypeError, KeyError):
                continue
            if (
                BOX_LAT_MIN <= lat <= BOX_LAT_MAX
                and BOX_LON_MIN <= lon <= BOX_LON_MAX
                and -500.0 < elev <= 6000.0
            ):
                box_meta[row["GHCN_ID"].strip()] = row

    inv_22_24: dict[str, int] = defaultdict(int)
    with (STATIONS_DOCS_DIR / "ghcnh-inventory.txt").open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 14:
                continue
            sid = parts[0]
            if sid not in box_meta:
                continue
            try:
                yr = int(parts[1])
            except ValueError:
                continue
            if yr in (2022, 2023, 2024):
                inv_22_24[sid] += sum(int(x) for x in parts[2:14])

    static_path = STATIC_FIELDS_PATH if STATIC_FIELDS_PATH.is_file() else (ML_MODELS_DIR / "static_fields.npz")
    elev_box, lsm_box = load_static_fields(static_path)

    extra_metas: list[dict[str, Any]] = []
    for sid, cnt in sorted(inv_22_24.items()):
        if cnt < 3000 or sid in by_id:
            continue
        row = box_meta[sid]
        lat = float(row["LATITUDE"])
        lon = float(row["LONGITUDE"])
        elev_m = float(row["ELEVATION"])
        iso = (row.get("ISO_CODE") or "").strip()
        cc = sid[:2]
        is_vn = cc == "VM" or iso == "VN"
        model_elev = float(bilinear_sample_box(elev_box, [lat], [lon])[0])
        land_frac, is_coastal = assess_station_coastal_flag(lsm_box, lat, lon)
        extra_metas.append(
            {
                "id": sid,
                "name": (row.get("NAME") or "").strip(),
                "countryCode": cc,
                "country": countries.get(cc, iso or cc),
                "isoCode": iso or cc,
                "wmoId": (row.get("WMO_ID") or "").strip(),
                "icaoId": (row.get("ICAO") or "").strip(),
                "lat": round(lat, 4),
                "lon": round(lon, 4),
                "elevationM": round(elev_m, 1),
                "modelElevM": round(model_elev, 1),
                "landFraction": land_frac,
                "isCoastalOrIsland": is_coastal,
                "isVietnam": is_vn,
                "region": classify_station_region(lat, is_vn),
            }
        )

    if extra_metas:
        logger.info("Downloading %d extra 2022-2024 training candidate stations...", len(extra_metas))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(download_station_obs, meta) for meta in extra_metas]
            for fut in as_completed(futs):
                rec = fut.result()
                rec.pop("cached", None)
                # Keep M6 evaluation flags strictly False for stations outside locked M6 set
                rec["quality"]["includeT2m"] = False
                rec["quality"]["includeWind"] = False
                by_id[rec["id"]] = rec

    # Compute exact 3-hourly (00,03,06,09,12,15,18,21Z) 2022-2024 valid fraction for all stations
    t_start_22 = int(datetime(2022, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp())
    t_end_24 = int(datetime(2024, 12, 31, 21, 30, tzinfo=timezone.utc).timestamp())
    n_slots_3h = 1096 * 8  # 8,768 3-hourly targets across 2022-2024

    all_stations: list[dict[str, Any]] = []
    m6_t2m_by_c: Counter[str] = Counter()
    m6_w_by_c: Counter[str] = Counter()
    m7_t2m_by_c: Counter[str] = Counter()
    m7_w_by_c: Counter[str] = Counter()
    m7_t2m_vn: Counter[str] = Counter()
    m7_w_vn: Counter[str] = Counter()

    for sid in sorted(by_id.keys()):
        st = dict(by_id[sid])
        obs_p = STATIONS_OBS_DIR / f"{sid}.npz"
        frac_t3h = 0.0
        frac_w3h = 0.0
        if obs_p.is_file():
            with np.load(obs_p, allow_pickle=False) as d:
                ts = d["ts_s"]
                t2m = d["temp_c"]
                w = d["wind_ms"]
            m = (ts >= t_start_22 - 1800) & (ts <= t_end_24)
            ts_m, t2m_m, w_m = ts[m], t2m[m], w[m]
            slot = np.round((ts_m - t_start_22) / 10800.0).astype(np.int64)
            diff = np.abs(ts_m - (t_start_22 + slot * 10800))
            ok_win = (diff <= 1800) & (slot >= 0) & (slot < n_slots_3h)
            frac_t3h = len(np.unique(slot[ok_win & np.isfinite(t2m_m)])) / float(n_slots_3h)
            frac_w3h = len(np.unique(slot[ok_win & np.isfinite(w_m)])) / float(n_slots_3h)

        in_m6_t = bool(st["quality"].get("includeT2m", False))
        in_m6_w = bool(st["quality"].get("includeWind", False))
        # Wider training set: >= 40% valid at 3-hourly times in 2022-2024
        in_m7_t = bool(frac_t3h >= MIN_TRAIN_3H_FRAC)
        in_m7_w = bool(frac_w3h >= MIN_TRAIN_3H_FRAC)

        q = dict(st["quality"])
        q["train3hTempFrac"] = round(frac_t3h, 4)
        q["train3hWindFrac"] = round(frac_w3h, 4)
        q["inM6EvalT2m"] = in_m6_t
        q["inM6EvalWind"] = in_m6_w
        q["inM7TrainT2m"] = in_m7_t
        q["inM7TrainWind"] = in_m7_w
        st["quality"] = q
        all_stations.append(st)

        c = str(st["country"])
        if in_m6_t:
            m6_t2m_by_c[c] += 1
        if in_m6_w:
            m6_w_by_c[c] += 1
        if in_m7_t:
            m7_t2m_by_c[c] += 1
            if st.get("isVietnam"):
                m7_t2m_vn[str(st.get("region", "other"))] += 1
        if in_m7_w:
            m7_w_by_c[c] += 1
            if st.get("isVietnam"):
                m7_w_vn[str(st.get("region", "other"))] += 1

    catalog = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": m6_cat["source"],
        "attribution": m6_cat["attribution"],
        "m7TrainRule": {"minTrain3hFrac2022_2024": MIN_TRAIN_3H_FRAC, "matchWindowMinutes": 30},
        "counts": {
            "totalCatalogStations": len(all_stations),
            "extraDownloadedBeyondM6": len(extra_metas),
            "m6EvalT2mBox": sum(m6_t2m_by_c.values()),
            "m6EvalWindBox": sum(m6_w_by_c.values()),
            "m6EvalT2mVietnam": m6_t2m_by_c.get("Vietnam", 0),
            "m6EvalWindVietnam": m6_w_by_c.get("Vietnam", 0),
            "m7TrainT2mBox": sum(m7_t2m_by_c.values()),
            "m7TrainWindBox": sum(m7_w_by_c.values()),
            "m7TrainT2mVietnam": sum(m7_t2m_vn.values()),
            "m7TrainWindVietnam": sum(m7_w_vn.values()),
            "m7TrainT2mByCountry": dict(m7_t2m_by_c.most_common()),
            "m7TrainWindByCountry": dict(m7_w_by_c.most_common()),
            "m7TrainT2mVietnamByRegion": dict(m7_t2m_vn),
            "m7TrainWindVietnamByRegion": dict(m7_w_vn),
        },
        "elapsedSec": round(time.perf_counter() - t0, 1),
        "stations": all_stations,
    }
    M7_STATION_CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = M7_STATION_CATALOG_PATH.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    os.replace(tmp, M7_STATION_CATALOG_PATH)
    logger.info(
        "M7 station catalog saved: total=%d, M6 eval=%d/%d (VN %d/%d), M7 train=%d/%d (VN %d/%d)",
        catalog["counts"]["totalCatalogStations"],
        catalog["counts"]["m6EvalT2mBox"],
        catalog["counts"]["m6EvalWindBox"],
        catalog["counts"]["m6EvalT2mVietnam"],
        catalog["counts"]["m6EvalWindVietnam"],
        catalog["counts"]["m7TrainT2mBox"],
        catalog["counts"]["m7TrainWindBox"],
        catalog["counts"]["m7TrainT2mVietnam"],
        catalog["counts"]["m7TrainWindVietnam"],
    )
    return catalog


def run_download(
    *,
    splits: Sequence[str] = ("train", "val", "test", "op30d"),
    train_stride: int = DEFAULT_TRAIN_STRIDE_DAYS,
    val_stride: int = DEFAULT_VAL_STRIDE_DAYS,
    max_workers: int = 4,
    include_opt_ablation: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    schedule = generate_m7_schedule(train_stride=train_stride, val_stride=val_stride)
    # Deduplicate overlapping tasks across splits (e.g. if op30d overlaps test)
    seen: set[tuple[date, int, int]] = set()
    tasks: list[tuple[date, int, int]] = []
    split_counts: dict[str, int] = {}
    for sp in splits:
        sp_tasks = schedule[sp]
        split_counts[sp] = len(sp_tasks)
        for item in sp_tasks:
            if item not in seen:
                seen.add(item)
                tasks.append(item)

    logger.info(
        "Starting multi-cycle GFS core crop download: splits=%s, unique_leads=%d, workers=%d",
        list(splits),
        len(tasks),
        max_workers,
    )

    counts: Counter[str] = Counter()
    total_net_bytes = 0
    done = 0
    log_every = 100

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(fetch_and_store_core_crop, d, c, lh, force=force): (d, c, lh)
            for (d, c, lh) in tasks
        }
        for fut in as_completed(futs):
            done += 1
            st, nb = fut.result()
            counts[st] += 1
            total_net_bytes += nb
            if done % log_every == 0 or done == len(tasks):
                elapsed = time.perf_counter() - started
                dl_n = counts["downloaded"]
                rate = (dl_n / elapsed) if elapsed > 0 and dl_n > 0 else 0.0
                rem = len(tasks) - done
                eta_min = (rem / (done / elapsed)) / 60.0 if done > 0 and elapsed > 0 else 0.0
                logger.info(
                    "Core progress %d/%d | dl=%d cached=%d reused_era5=%d miss=%d err=%d | %.1f MB net | elapsed=%.1fm | ETA=%.1fm",
                    done,
                    len(tasks),
                    dl_n,
                    counts["cached"],
                    counts["reused_era5"],
                    counts["missing"],
                    counts["error"],
                    total_net_bytes / 1e6,
                    elapsed / 60.0,
                    eta_min,
                )

    opt_summary: dict[str, Any] | None = None
    if include_opt_ablation:
        opt_started = time.perf_counter()
        opt_tasks = generate_opt_ablation_schedule(train_stride=train_stride, val_stride=val_stride)
        logger.info("Starting Step 2 optional-var ablation download: %d leads, workers=%d", len(opt_tasks), max_workers)
        opt_counts: Counter[str] = Counter()
        opt_bytes = 0
        opt_done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(fetch_and_store_opt_crop, d, c, lh, force=force): (d, c, lh)
                for (d, c, lh) in opt_tasks
            }
            for fut in as_completed(futs):
                opt_done += 1
                st, nb = fut.result()
                opt_counts[st] += 1
                opt_bytes += nb
                if opt_done % 50 == 0 or opt_done == len(opt_tasks):
                    logger.info(
                        "Opt ablation progress %d/%d | dl=%d cached=%d miss=%d err=%d | %.1f MB",
                        opt_done,
                        len(opt_tasks),
                        opt_counts["downloaded"],
                        opt_counts["cached"],
                        opt_counts["missing"],
                        opt_counts["error"],
                        opt_bytes / 1e6,
                    )
        opt_summary = {
            "totalLeads": len(opt_tasks),
            "statusCounts": dict(opt_counts),
            "networkMB": round(opt_bytes / 1e6, 2),
            "elapsedSec": round(time.perf_counter() - opt_started, 1),
        }

    # Measure total disk usage under gfs_multicycle (+ opt if present)
    disk_bytes = 0
    file_count = 0
    for root in (GFS_MULTICYCLE_DIR, GFS_MULTICYCLE_OPT_DIR):
        if root.is_dir():
            for p in root.rglob("*.npz"):
                file_count += 1
                disk_bytes += p.stat().st_size

    report = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "splitsRun": list(splits),
        "splitScheduledCounts": split_counts,
        "uniqueCoreLeadsProcessed": len(tasks),
        "trainStrideDays": train_stride,
        "valStrideDays": val_stride,
        "cyclesUtc": list(ALL_CYCLES_UTC),
        "coreLeadsH": list(CORE_LEADS_H),
        "extra3hLeadsH": list(EXTRA_3H_LEADS_H),
        "op30dLeadsH": list(OP30D_LEADS_H),
        "coreStatusCounts": dict(counts),
        "coreNetworkMB": round(total_net_bytes / 1e6, 2),
        "optAblation": opt_summary,
        "totalDiskFiles": file_count,
        "totalDiskMB": round(disk_bytes / 1e6, 2),
        "elapsedSec": round(time.perf_counter() - started, 1),
    }

    # Merge cumulative quality report if previous splits ran earlier
    prev: dict[str, Any] = {}
    if M7_QUALITY_REPORT_PATH.is_file():
        try:
            prev = json.loads(M7_QUALITY_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    runs = list(prev.get("runs", []))
    runs.append(report)
    combined = {**report, "runs": runs}
    M7_QUALITY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    M7_QUALITY_REPORT_PATH.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    gc.collect()
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Milestone 7 multi-cycle GFS crop & station training catalog downloader")
    parser.add_argument("--stations-only", action="store_true", help="Only build wider M7 station catalog")
    parser.add_argument("--skip-stations", action="store_true", help="Skip station catalog refresh")
    parser.add_argument("--splits", default="train,val", help="Comma-separated splits: train,val,test,op30d")
    parser.add_argument("--train-stride", type=int, default=DEFAULT_TRAIN_STRIDE_DAYS)
    parser.add_argument("--val-stride", type=int, default=DEFAULT_VAL_STRIDE_DAYS)
    parser.add_argument("--max-workers", type=int, default=4, help="Max S3 connections (capped at 4)")
    parser.add_argument("--include-opt-ablation", action="store_true", help="Also fetch Step 2 optional vars on train+val subset")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    workers = max(1, min(4, int(args.max_workers)))
    if not args.skip_stations:
        cat = build_m7_station_catalog(max_workers=workers)
        print(json.dumps(cat["counts"], indent=2))
    if args.stations_only:
        return

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    rep = run_download(
        splits=splits,
        train_stride=args.train_stride,
        val_stride=args.val_stride,
        max_workers=workers,
        include_opt_ablation=args.include_opt_ablation,
        force=args.force,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
