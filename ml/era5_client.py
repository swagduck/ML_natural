from __future__ import annotations

import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numcodecs
import numpy as np
import requests

from .config import (
    ARCO_ERA5_BASE_URL,
    BOX_HEIGHT,
    BOX_WIDTH,
    EARTHMOVER_ERA5_BUCKET,
    EARTHMOVER_ERA5_PREFIX,
    EARTHMOVER_ERA5_REGION,
    ERA5_CACHE_DIR,
    ERA5_COL_END,
    ERA5_COL_START,
    ERA5_ROW_END,
    ERA5_ROW_START,
    STATIC_FIELDS_PATH,
)

logger = logging.getLogger("ml.era5_client")

_ARCO_EPOCH = datetime(1900, 1, 1, 0, 0, tzinfo=timezone.utc)
_G_ACCEL = np.float32(9.80665)
_BLOSC = numcodecs.Blosc()
_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def _http_get_with_retry(
    url: str,
    *,
    timeout: float = 35.0,
    max_retries: int = 5,
    initial_delay: float = 1.0,
) -> requests.Response:
    sess = _get_session()
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                return resp
            if resp.status_code in (408, 429) or resp.status_code >= 500:
                if attempt == max_retries:
                    resp.raise_for_status()
                delay = min(initial_delay * (2.0**attempt), 25.0) * (0.85 + 0.3 * random.random())
                logger.warning("ERA5 HTTP %s for %s; retry %d/%d in %.1fs", resp.status_code, url, attempt + 1, max_retries, delay)
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_err = exc
            if attempt == max_retries:
                raise
            delay = min(initial_delay * (2.0**attempt), 25.0) * (0.85 + 0.3 * random.random())
            logger.warning("ERA5 network error for %s (%s); retry %d/%d in %.1fs", url, exc, attempt + 1, max_retries, delay)
            time.sleep(delay)
    assert last_err is not None
    raise last_err


def _antialias_crop_0p25_to_box(patch_123x163: np.ndarray) -> np.ndarray:
    """
    Applies a 3x3 binomial anti-alias filter ([0.25, 0.5, 0.25]) to a 1-pixel-padded
    0.25° patch of shape (123, 163) and strides 2x -> exact (61, 81) 0.5° box grid
    aligned with GFS pgrb2.0p50 (lat +30..0, lon +90..+130).
    """
    arr = np.asarray(patch_123x163, dtype=np.float32)
    if arr.shape != (123, 163):
        raise ValueError(f"Expected padded 0.25° patch shape (123, 163), got {arr.shape}")
    sy = np.float32(0.25) * arr[:-2, :] + np.float32(0.5) * arr[1:-1, :] + np.float32(0.25) * arr[2:, :]
    sx = np.float32(0.25) * sy[:, :-2] + np.float32(0.5) * sy[:, 1:-1] + np.float32(0.25) * sy[:, 2:]
    out = sx[::2, ::2]
    assert out.shape == (BOX_HEIGHT, BOX_WIDTH)
    return np.ascontiguousarray(out, dtype=np.float32)


def _crop_global_0p25_to_box(global_721x1440: np.ndarray) -> np.ndarray:
    """Crops a global 0.25° (721, 1440) ERA5 grid (lat +90..-90, lon 0..359.75) to (61, 81)."""
    # Pad by 1 pixel on each side for exact binomial filter without boundary artifacts
    r0 = ERA5_ROW_START - 1  # 239
    r1 = ERA5_ROW_END + 1  # 362
    c0 = ERA5_COL_START - 1  # 359
    c1 = ERA5_COL_END + 1  # 522
    patch = global_721x1440[r0:r1, c0:c1]
    return _antialias_crop_0p25_to_box(patch)


def _arco_time_index(dt_utc: datetime) -> int:
    vt = dt_utc.astimezone(timezone.utc) if dt_utc.tzinfo else dt_utc.replace(tzinfo=timezone.utc)
    return int((vt - _ARCO_EPOCH).total_seconds() // 3600)


def _fetch_arco_chunk_2d(variable: str, time_index: int) -> np.ndarray | None:
    url = f"{ARCO_ERA5_BASE_URL}/{variable}/{time_index}.0.0"
    resp = _http_get_with_retry(url)
    if resp.status_code == 404:
        return None
    raw = _BLOSC.decode(resp.content)
    arr = np.frombuffer(raw, dtype="<f4").reshape(721, 1440)
    return arr


def ensure_static_fields(static_path: Path = STATIC_FIELDS_PATH) -> tuple[np.ndarray, np.ndarray]:
    """
    Loads or fetches static regional elevation (m, from ERA5 surface geopotential / g)
    and land-sea mask (0..1) on the (61, 81) 0.5° box. Cached permanently on disk.
    """
    if static_path.is_file():
        with np.load(static_path, allow_pickle=False) as d:
            elev = d["elevation_m"].astype(np.float32)
            lsm = d["land_sea_mask"].astype(np.float32)
            if elev.shape == (BOX_HEIGHT, BOX_WIDTH) and lsm.shape == (BOX_HEIGHT, BOX_WIDTH):
                return elev, lsm

    logger.info("Fetching static ERA5 surface geopotential & land-sea mask from ARCO-ERA5...")
    ref_idx = _arco_time_index(datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc))
    z_global = _fetch_arco_chunk_2d("geopotential_at_surface", ref_idx)
    lsm_global = _fetch_arco_chunk_2d("land_sea_mask", ref_idx)
    if z_global is None or lsm_global is None:
        raise RuntimeError("Failed to fetch static geopotential_at_surface / land_sea_mask from ARCO-ERA5")

    elev = (_crop_global_0p25_to_box(z_global) / _G_ACCEL).astype(np.float32)
    lsm = np.clip(_crop_global_0p25_to_box(lsm_global), 0.0, 1.0).astype(np.float32)

    static_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = static_path.with_name(f".{static_path.stem}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, elevation_m=elev, land_sea_mask=lsm)
    os.replace(tmp, static_path)
    logger.info(
        "Saved static fields to %s (elev %.0f..%.0fm, land frac %.2f)",
        static_path,
        float(np.min(elev)),
        float(np.max(elev)),
        float(np.mean(lsm >= 0.5)),
    )
    return elev, lsm


def era5_cache_path(valid_time_utc: datetime, cache_dir: Path = ERA5_CACHE_DIR) -> Path:
    vt = valid_time_utc.astimezone(timezone.utc) if valid_time_utc.tzinfo else valid_time_utc.replace(tzinfo=timezone.utc)
    return cache_dir / f"{vt.strftime('%Y-%m-%dT%H')}Z.npz"


def validate_era5_slice(t2m_c: np.ndarray, u10: np.ndarray, v10: np.ndarray) -> tuple[bool, str | None]:
    """Checks finiteness and physical sanity bounds for SE Asia ERA5 targets."""
    if not (np.all(np.isfinite(t2m_c)) and np.all(np.isfinite(u10)) and np.all(np.isfinite(v10))):
        return False, "contains_nan_or_inf"
    if float(np.min(t2m_c)) < -45.0 or float(np.max(t2m_c)) > 55.0:
        return False, f"t2m_out_of_range({float(np.min(t2m_c)):.1f}..{float(np.max(t2m_c)):.1f})"
    ws = np.hypot(u10, v10)
    if float(np.max(ws)) > 85.0:
        return False, f"wind_out_of_range(max={float(np.max(ws)):.1f})"
    return True, None


def _save_era5_cache_file(
    valid_time_utc: datetime,
    t2m_c: np.ndarray,
    u10: np.ndarray,
    v10: np.ndarray,
    source: str,
    cache_dir: Path = ERA5_CACHE_DIR,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = era5_cache_path(valid_time_utc, cache_dir)
    ws = np.hypot(u10, v10).astype(np.float32)
    tmp = target.with_name(f".{target.stem}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
    np.savez_compressed(
        tmp,
        t2m_c=t2m_c.astype(np.float16),
        u10=u10.astype(np.float16),
        v10=v10.astype(np.float16),
        wind_speed_ms=ws.astype(np.float16),
        source=np.array(source),
    )
    os.replace(tmp, target)
    return target


def load_cached_era5_slice(
    valid_time_utc: datetime,
    cache_dir: Path = ERA5_CACHE_DIR,
) -> dict[str, np.ndarray] | None:
    p = era5_cache_path(valid_time_utc, cache_dir)
    if not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as d:
            t2m = d["t2m_c"].astype(np.float32)
            u10 = d["u10"].astype(np.float32)
            v10 = d["v10"].astype(np.float32)
            ws = d["wind_speed_ms"].astype(np.float32)
            if t2m.shape != (BOX_HEIGHT, BOX_WIDTH):
                return None
            ok, _ = validate_era5_slice(t2m, u10, v10)
            if not ok:
                return None
            return {"t2m_c": t2m, "u10": u10, "v10": v10, "wind_speed_ms": ws}
    except Exception:
        return None


def fetch_era5_slice_from_arco(
    valid_time_utc: datetime,
    cache_dir: Path = ERA5_CACHE_DIR,
) -> tuple[bool, str | None]:
    """Fetches a single valid timestamp from ARCO-ERA5 GCS Zarr (direct HTTP + Blosc) and caches it."""
    if load_cached_era5_slice(valid_time_utc, cache_dir) is not None:
        return True, None

    t_idx = _arco_time_index(valid_time_utc)
    t_glob = _fetch_arco_chunk_2d("2m_temperature", t_idx)
    if t_glob is None:
        return False, "arco_404"
    u_glob = _fetch_arco_chunk_2d("10m_u_component_of_wind", t_idx)
    v_glob = _fetch_arco_chunk_2d("10m_v_component_of_wind", t_idx)
    if u_glob is None or v_glob is None:
        return False, "arco_404_wind"

    t2m_c = _crop_global_0p25_to_box(t_glob) - np.float32(273.15)
    u10 = _crop_global_0p25_to_box(u_glob)
    v10 = _crop_global_0p25_to_box(v_glob)

    ok, reason = validate_era5_slice(t2m_c, u10, v10)
    if not ok:
        return False, f"arco_{reason}"

    _save_era5_cache_file(valid_time_utc, t2m_c, u10, v10, source="arco_era5", cache_dir=cache_dir)
    return True, None


def populate_era5_from_earthmover_year(
    year: int,
    missing_timestamps: Sequence[datetime],
    cache_dir: Path = ERA5_CACHE_DIR,
) -> tuple[int, list[datetime]]:
    """
    Bulk-extracts ONLY the Southeast Asia spatial tiles (0-30N, 90-130E, chunks 8736x12x12)
    for one calendar year (<= 2024) from Earthmover Icechunk ERA5 on AWS S3, avoiding
    whole-globe downloads. Processes in 3 latitude strips to keep peak RAM < 150 MB.
    Returns (saved_count, remaining_missing_timestamps).
    """
    if year > 2024 or not missing_timestamps:
        return 0, list(missing_timestamps)

    import icechunk
    import xarray as xr

    ts_sorted = sorted(set(dt.astimezone(timezone.utc) for dt in missing_timestamps if dt.year == year))
    if not ts_sorted:
        return 0, list(missing_timestamps)

    logger.info(
        "Fetching %d ERA5 timestamps for %d from Earthmover spatially-tiled S3 store (SE Asia tiles only)...",
        len(ts_sorted),
        year,
    )
    storage = icechunk.s3_storage(
        bucket=EARTHMOVER_ERA5_BUCKET,
        prefix=EARTHMOVER_ERA5_PREFIX,
        region=EARTHMOVER_ERA5_REGION,
        anonymous=True,
    )
    repo = icechunk.Repository.open(storage)
    sess = repo.readonly_session("main")
    ds = xr.open_zarr(sess.store, group="temporal", consolidated=False, chunks=None)

    # Compute exact integer time indices for this year's needed timestamps
    t0_np = ds.time.values[0]
    t_indices = [
        int((np.datetime64(dt.strftime("%Y-%m-%dT%H:%M:%S")) - t0_np) // np.timedelta64(1, "h"))
        for dt in ts_sorted
    ]

    # Padded 0.25-deg slice (123 x 163) for exact 3x3 binomial anti-alias -> (61, 81)
    r0, r1 = ERA5_ROW_START - 1, ERA5_ROW_END + 1  # 239..362 (123 rows)
    c0, c1 = ERA5_COL_START - 1, ERA5_COL_END + 1  # 359..522 (163 cols)

    # Allocate compact buffers for the final (N, 61, 81) year slices (~14 MB per var)
    n_ts = len(ts_sorted)
    t2m_buf = np.empty((n_ts, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    u10_buf = np.empty((n_ts, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    v10_buf = np.empty((n_ts, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)

    # Read each variable in 3 overlapping latitude strips so peak RAM stays tiny
    # Strip 0: box rows 0..20 (src rows r0..r0+42 = 239..281)
    # Strip 1: box rows 21..40 (src rows r0+42..r0+82 = 281..321)
    # Strip 2: box rows 41..60 (src rows r0+82..r1 = 321..362)
    strips = [
        (0, 21, r0, r0 + 43),      # 43 src rows -> 41 filtered -> stride 2 -> 21 box rows (0..20)
        (21, 41, r0 + 42, r0 + 83),  # 41 src rows -> 39 filtered -> stride 2 -> 20 box rows (21..40)
        (41, 61, r0 + 82, r1),     # 41 src rows -> 39 filtered -> stride 2 -> 20 box rows (41..60)
    ]

    for var_name, target_buf, subtract_kelvin in (
        ("t2", t2m_buf, True),
        ("u10", u10_buf, False),
        ("v10", v10_buf, False),
    ):
        t_v0 = time.perf_counter()
        da = ds[var_name]
        for s_idx, (b0, b1, sr0, sr1) in enumerate(strips):
            # Read only needed timestamps & strip tiles
            raw = da.isel(time=t_indices, latitude=slice(sr0, sr1), longitude=slice(c0, c1)).values.astype(np.float32)
            # Separable 3x3 binomial filter along lat & lon, then stride 2
            sy = np.float32(0.25) * raw[:, :-2, :] + np.float32(0.5) * raw[:, 1:-1, :] + np.float32(0.25) * raw[:, 2:, :]
            sx = np.float32(0.25) * sy[:, :, :-2] + np.float32(0.5) * sy[:, :, 1:-1] + np.float32(0.25) * sy[:, :, 2:]
            out_strip = sx[:, ::2, ::2]
            if subtract_kelvin:
                out_strip = out_strip - np.float32(273.15)
            target_buf[:, b0:b1, :] = out_strip
            del raw, sy, sx, out_strip
        logger.info("  Earthmover %d %s fetched in %.1fs", year, var_name, time.perf_counter() - t_v0)

    saved = 0
    failed: list[datetime] = []
    for i, dt in enumerate(ts_sorted):
        ok, reason = validate_era5_slice(t2m_buf[i], u10_buf[i], v10_buf[i])
        if ok:
            _save_era5_cache_file(dt, t2m_buf[i], u10_buf[i], v10_buf[i], source="earthmover_era5", cache_dir=cache_dir)
            saved += 1
        else:
            logger.warning("Earthmover ERA5 %s failed validation (%s); will retry via ARCO-ERA5", dt.isoformat(), reason)
            failed.append(dt)

    return saved, failed


def populate_era5_cache(
    valid_times: Iterable[datetime],
    *,
    cache_dir: Path = ERA5_CACHE_DIR,
    max_workers: int = 4,
    prefer_earthmover: bool = True,
) -> dict[str, object]:
    """
    Ensures all requested UTC valid times exist in `cache_dir` (resumable & idempotent).
    Uses spatially-tiled Earthmover S3 for <= 2024 and direct HTTP+Blosc ARCO-ERA5 for >= 2025
    (and as automatic fallback for any missing <= 2024 slices).
    """
    unique_ts = sorted(set(dt.astimezone(timezone.utc) for dt in valid_times))
    missing = [dt for dt in unique_ts if load_cached_era5_slice(dt, cache_dir) is None]
    already_cached = len(unique_ts) - len(missing)

    logger.info("ERA5 cache status: %d/%d already cached, %d to fetch", already_cached, len(unique_ts), len(missing))
    failures: dict[str, str] = {}
    fetched_em = 0
    fetched_arco = 0

    if not missing:
        return {
            "totalRequested": len(unique_ts),
            "alreadyCached": already_cached,
            "fetchedEarthmover": 0,
            "fetchedArco": 0,
            "failedCount": 0,
            "failures": failures,
        }

    arco_queue: list[datetime] = []
    if prefer_earthmover:
        by_year: dict[int, list[datetime]] = {}
        for dt in missing:
            if dt.year <= 2024:
                by_year.setdefault(dt.year, []).append(dt)
            else:
                arco_queue.append(dt)

        for yr in sorted(by_year.keys()):
            try:
                saved, rem = populate_era5_from_earthmover_year(yr, by_year[yr], cache_dir=cache_dir)
                fetched_em += saved
                arco_queue.extend(rem)
            except Exception as exc:
                logger.warning("Earthmover year %d failed (%s); falling back to ARCO-ERA5 for %d timestamps", yr, exc, len(by_year[yr]))
                arco_queue.extend(by_year[yr])
    else:
        arco_queue = list(missing)

    if arco_queue:
        logger.info("Fetching %d ERA5 timestamps from ARCO-ERA5 (workers=%d)...", len(arco_queue), max_workers)
        t0 = time.perf_counter()
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, min(4, max_workers))) as ex:
            futs = {ex.submit(fetch_era5_slice_from_arco, dt, cache_dir): dt for dt in arco_queue}
            for fut in as_completed(futs):
                dt = futs[fut]
                done += 1
                try:
                    ok, reason = fut.result()
                    if ok:
                        fetched_arco += 1
                    else:
                        failures[dt.strftime("%Y-%m-%dT%H:%M:%SZ")] = reason or "unknown"
                except Exception as exc:
                    failures[dt.strftime("%Y-%m-%dT%H:%M:%SZ")] = f"exception:{exc}"
                if done % 50 == 0 or done == len(arco_queue):
                    elapsed = time.perf_counter() - t0
                    logger.info(
                        "  ARCO-ERA5 progress: %d/%d (ok=%d, fail=%d, %.1fs elapsed)",
                        done,
                        len(arco_queue),
                        fetched_arco,
                        len(failures),
                        elapsed,
                    )

    return {
        "totalRequested": len(unique_ts),
        "alreadyCached": already_cached,
        "fetchedEarthmover": fetched_em,
        "fetchedArco": fetched_arco,
        "failedCount": len(failures),
        "failures": failures,
    }
