from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import requests

from .config import (
    BOX_HEIGHT,
    BOX_LAT_MAX,
    BOX_LAT_MIN,
    BOX_LON_MAX,
    BOX_LON_MIN,
    BOX_WIDTH,
    GRID_RES_DEG,
    ML_DATA_DIR,
    ML_MODELS_DIR,
    STATIC_FIELDS_PATH,
)
from .dataset_io import load_static_fields

logger = logging.getLogger("ml.stations_io")

GHCNH_BASE_URL = "https://noaa-ghcnh-pds.s3.amazonaws.com"
ML_STATIONS_DIR = ML_DATA_DIR / "stations"
STATIONS_DOCS_DIR = ML_STATIONS_DIR / "docs"
STATIONS_OBS_DIR = ML_STATIONS_DIR / "obs"
STATION_CATALOG_PATH = ML_STATIONS_DIR / "station_catalog.json"

DEFAULT_YEARS: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026)

# Official NOAA GHCNh v1.1 quality codes:
#   0/4 = passed gross limits, 1/5 = passed all QC checks, 9 or blank = no QC performed yet.
#   2/6 = suspect, 3/7 = erroneous, alpha flags = flagged/special -> rejected.
ACCEPTED_QUALITY_CODES: frozenset[str] = frozenset({"", "0", "1", "4", "5", "9"})
REJECTED_QUALITY_CODES: frozenset[str] = frozenset({"2", "3", "6", "7"})

# Physical plausibility limits for Southeast Asia 0-30N, 90-130E
TEMP_MIN_C = -10.0
TEMP_MAX_C = 50.0
WIND_MIN_MS = 0.0
WIND_MAX_MS = 60.0

# Standard atmospheric lapse rate for elevation adjustment (6.5 K/km = 0.0065 C/m)
STANDARD_LAPSE_RATE_K_PER_KM = 6.5

# Inclusion rule (pre-registered before inspecting forecast errors):
#   >= 70% valid at 00Z & 12Z (+-30 min) during test (2025-07-01..2026-11-15)
#   >= 50% valid at 00Z & 12Z (+-30 min) during train (2022-01-01..2024-12-31)
MIN_TEST_0012_FRAC = 0.70
MIN_TRAIN_0012_FRAC = 0.50

GHCNH_ATTRIBUTION_TEXT = (
    "NOAA National Centers for Environmental Information (NCEI) Global Historical Climatology "
    "Network hourly (GHCNh v1.1, accessed via AWS Open Data noaa-ghcnh-pds). International station "
    "observations are subject to WMO Resolution 40 / WMO Unified Data Policy (research & educational "
    "use; aggregated verification metrics only, no raw observations redistributed)."
)


@dataclass(frozen=True)
class StationMeta:
    station_id: str
    name: str
    country_code: str
    country: str
    iso_code: str
    wmo_id: str
    icao_id: str
    lat: float
    lon: float
    elevation_m: float
    model_elev_m: float
    land_fraction: float
    is_coastal_or_island: bool
    is_vietnam: bool
    region: str  # vietnam_north | vietnam_central | vietnam_south | rest_of_box


def kelvin_to_celsius(val_k: float | np.ndarray) -> float | np.ndarray:
    """Converts Kelvin to degrees Celsius."""
    return val_k - 273.15


def knots_to_ms(val_kt: float | np.ndarray) -> float | np.ndarray:
    """Converts knots to meters per second (1 kt = 0.514444 m/s)."""
    return val_kt * 0.514444


def classify_station_region(lat: float, is_vietnam: bool) -> str:
    if not is_vietnam:
        return "rest_of_box"
    if lat >= 19.5:
        return "vietnam_north"
    if lat >= 12.0:
        return "vietnam_central"
    return "vietnam_south"


def is_valid_quality_code(qc: str | None) -> bool:
    code = (qc or "").strip().upper()
    if code in REJECTED_QUALITY_CODES:
        return False
    return code in ACCEPTED_QUALITY_CODES


def parse_qc_value(
    raw_val: str | None,
    quality_code: str | None,
    *,
    var: str,
) -> tuple[float | None, str]:
    """
    Validates a single GHCNh scalar observation.
    Returns (value_or_None, status) where status in {'ok', 'missing', 'qc_flag', 'bounds', 'parse_err'}.
    """
    s = (raw_val or "").strip()
    if not s:
        return None, "missing"
    if not is_valid_quality_code(quality_code):
        return None, "qc_flag"
    try:
        v = float(s)
    except ValueError:
        return None, "parse_err"
    if not np.isfinite(v):
        return None, "parse_err"
    if var == "t2m":
        if v < TEMP_MIN_C or v > TEMP_MAX_C:
            return None, "bounds"
        return v, "ok"
    if var == "wind":
        if v < WIND_MIN_MS or v > WIND_MAX_MS:
            return None, "bounds"
        return v, "ok"
    raise ValueError(f"Unsupported variable: {var!r}")


def parse_ghcnh_utc_epoch_seconds(dt_str: str) -> int | None:
    """Parses GHCNh ISO timestamp 'YYYY-MM-DDTHH:MM:SS' (UTC) to integer epoch seconds."""
    s = dt_str.strip()
    if len(s) < 16:
        return None
    try:
        yr = int(s[0:4])
        mo = int(s[5:7])
        dy = int(s[8:10])
        hh = int(s[11:13])
        mm = int(s[14:16])
        ss = int(s[17:19]) if len(s) >= 19 else 0
        return int(datetime(yr, mo, dy, hh, mm, ss, tzinfo=timezone.utc).timestamp())
    except ValueError:
        return None


def match_nearest_within_window(
    obs_ts_s: np.ndarray,
    obs_vals: np.ndarray,
    target_ts_s: np.ndarray,
    *,
    window_sec: int = 1800,
) -> np.ndarray:
    """
    Matches each target UTC timestamp (seconds) to the nearest FINITE observation strictly
    within +-window_sec (default +-30 min = 1800 s). Ties choose the earlier observation.
    Returns float32 array of shape (len(target_ts_s),) with NaN where unmatched.
    """
    n_targets = len(target_ts_s)
    out = np.full(n_targets, np.nan, dtype=np.float32)
    if n_targets == 0 or len(obs_ts_s) == 0:
        return out

    valid_mask = np.isfinite(obs_vals)
    if not np.any(valid_mask):
        return out

    ts = np.asarray(obs_ts_s[valid_mask], dtype=np.int64)
    vals = np.asarray(obs_vals[valid_mask], dtype=np.float32)

    # Ensure strictly non-decreasing timestamps
    if len(ts) > 1 and np.any(ts[1:] < ts[:-1]):
        order = np.argsort(ts, kind="mergesort")
        ts = ts[order]
        vals = vals[order]

    targets = np.asarray(target_ts_s, dtype=np.int64)
    idx_right = np.searchsorted(ts, targets, side="left")
    n_obs = len(ts)

    for i in range(n_targets):
        t = targets[i]
        r = int(idx_right[i])
        best_dt = window_sec + 1
        best_val = np.nan

        # Check left neighbor first so exact ties prefer earlier observation
        if r > 0:
            dt_l = abs(int(t - ts[r - 1]))
            if dt_l <= window_sec:
                best_dt = dt_l
                best_val = float(vals[r - 1])
        if r < n_obs:
            dt_r = abs(int(ts[r] - t))
            if dt_r <= window_sec and dt_r < best_dt:
                best_val = float(vals[r])

        out[i] = np.float32(best_val)

    return out


def bilinear_sample_box(
    grid: np.ndarray,
    lats: np.ndarray | Sequence[float],
    lons: np.ndarray | Sequence[float],
) -> np.ndarray:
    """
    Bilinearly samples a 2D (61, 81) or 3D (..., 61, 81) field on the canonical 0.5-deg
    SE Asia box (lat +30.0 down to 0.0, lon +90.0 up to +130.0) at arbitrary station points.
    Points outside [0, 30]N x [90, 130]E return NaN (never silently clamped).
    Handles exact boundary coordinates (lat=0, lat=30, lon=90, lon=130) cleanly.
    """
    arr = np.asarray(grid, dtype=np.float32)
    if arr.shape[-2:] != (BOX_HEIGHT, BOX_WIDTH):
        raise ValueError(f"Expected trailing shape {(BOX_HEIGHT, BOX_WIDTH)}, got {arr.shape}")

    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    n_pts = len(lat_arr)
    leading = arr.shape[:-2]
    out = np.full((*leading, n_pts), np.nan, dtype=np.float32)

    in_bounds = (
        (lat_arr >= BOX_LAT_MIN)
        & (lat_arr <= BOX_LAT_MAX)
        & (lon_arr >= BOX_LON_MIN)
        & (lon_arr <= BOX_LON_MAX)
    )
    if not np.any(in_bounds):
        return out

    lat_ok = lat_arr[in_bounds]
    lon_ok = lon_arr[in_bounds]

    rf = (BOX_LAT_MAX - lat_ok) / GRID_RES_DEG
    cf = (lon_ok - BOX_LON_MIN) / GRID_RES_DEG

    r0 = np.floor(rf).astype(np.int32)
    c0 = np.floor(cf).astype(np.int32)
    r0 = np.clip(r0, 0, BOX_HEIGHT - 1)
    c0 = np.clip(c0, 0, BOX_WIDTH - 1)
    r1 = np.minimum(r0 + 1, BOX_HEIGHT - 1)
    c1 = np.minimum(c0 + 1, BOX_WIDTH - 1)

    dr = (rf - r0).astype(np.float32)
    dc = (cf - c0).astype(np.float32)

    v00 = arr[..., r0, c0]
    v01 = arr[..., r0, c1]
    v10 = arr[..., r1, c0]
    v11 = arr[..., r1, c1]

    w00 = (1.0 - dr) * (1.0 - dc)
    w01 = (1.0 - dr) * dc
    w10 = dr * (1.0 - dc)
    w11 = dr * dc

    sampled = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11
    out[..., in_bounds] = sampled.astype(np.float32)
    return out


def bilinear_sample_global_1deg(
    grid: np.ndarray,
    lats: np.ndarray | Sequence[float],
    lons: np.ndarray | Sequence[float],
) -> np.ndarray:
    """
    Bilinearly samples a 2D (181, 360) or 3D (..., 181, 360) 1.0-deg global verification
    archive field (lat +90..-90, lon -180..+179) with longitude wrap at +179..+180.
    """
    arr = np.asarray(grid, dtype=np.float32)
    if arr.shape[-2:] != (181, 360):
        raise ValueError(f"Expected trailing shape (181, 360), got {arr.shape}")

    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    n_pts = len(lat_arr)
    leading = arr.shape[:-2]
    out = np.full((*leading, n_pts), np.nan, dtype=np.float32)

    in_bounds = (lat_arr >= -90.0) & (lat_arr <= 90.0) & np.isfinite(lon_arr)
    if not np.any(in_bounds):
        return out

    lat_ok = lat_arr[in_bounds]
    lon_ok = ((lon_arr[in_bounds] + 180.0) % 360.0) - 180.0

    rf = 90.0 - lat_ok
    cf = lon_ok + 180.0

    r0 = np.clip(np.floor(rf).astype(np.int32), 0, 180)
    r1 = np.minimum(r0 + 1, 180)
    c0 = np.floor(cf).astype(np.int32) % 360
    c1 = (c0 + 1) % 360

    dr = (rf - r0).astype(np.float32)
    dc = (cf - np.floor(cf)).astype(np.float32)

    v00 = arr[..., r0, c0]
    v01 = arr[..., r0, c1]
    v10 = arr[..., r1, c0]
    v11 = arr[..., r1, c1]

    sampled = (
        (1.0 - dr) * (1.0 - dc) * v00
        + (1.0 - dr) * dc * v01
        + dr * (1.0 - dc) * v10
        + dr * dc * v11
    )
    out[..., in_bounds] = sampled.astype(np.float32)
    return out


def adjust_temperature_for_elevation(
    model_temp_c: float | np.ndarray,
    model_elev_m: float | np.ndarray,
    station_elev_m: float | np.ndarray,
    *,
    lapse_rate_k_per_km: float = STANDARD_LAPSE_RATE_K_PER_KM,
) -> float | np.ndarray:
    """
    Adjusts model 2m temperature to station elevation using a standard lapse rate (default 6.5 K/km):
      T_adj = T_model + (lapse_rate_k_per_km / 1000) * (model_elev_m - station_elev_m)
    Higher station elevation than coarse model terrain -> cooler adjusted forecast.
    """
    gamma = lapse_rate_k_per_km / 1000.0
    return model_temp_c + gamma * (model_elev_m - station_elev_m)


def assess_station_coastal_flag(
    lsm_box: np.ndarray,
    lat: float,
    lon: float,
) -> tuple[float, bool]:
    """
    Inspects the 4 surrounding 0.5-deg land-sea mask cells around a land station.
    Returns (bilinear_land_fraction, is_coastal_or_island) where True flags any station
    whose surrounding 4 bilinear cells disagree with pure land (min_cell_lsm < 0.5).
    """
    rf = (BOX_LAT_MAX - lat) / GRID_RES_DEG
    cf = (lon - BOX_LON_MIN) / GRID_RES_DEG
    r0 = int(np.clip(np.floor(rf), 0, BOX_HEIGHT - 1))
    c0 = int(np.clip(np.floor(cf), 0, BOX_WIDTH - 1))
    r1 = min(r0 + 1, BOX_HEIGHT - 1)
    c1 = min(c0 + 1, BOX_WIDTH - 1)

    corners = [
        float(lsm_box[r0, c0]),
        float(lsm_box[r0, c1]),
        float(lsm_box[r1, c0]),
        float(lsm_box[r1, c1]),
    ]
    land_frac = float(bilinear_sample_box(lsm_box, [lat], [lon])[0])
    is_coastal_or_island = min(corners) < 0.5
    return round(land_frac, 4), is_coastal_or_island


def _http_get_with_backoff(
    session: requests.Session,
    url: str,
    *,
    timeout: float = 30.0,
    max_retries: int = 4,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code in (200, 404):
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                sleep_s = 0.5 * (2**attempt)
                time.sleep(sleep_s)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            time.sleep(0.5 * (2**attempt))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts")


def ensure_ghcnh_docs(docs_dir: Path = STATIONS_DOCS_DIR) -> tuple[Path, Path, Path]:
    """Downloads GHCNh station list, country names, and inventory idempotently."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("hourly/doc/ghcnh-station-list.csv", docs_dir / "ghcnh-station-list.csv"),
        ("hourly/doc/ghcn-countries.txt", docs_dir / "ghcn-countries.txt"),
        ("hourly/doc/ghcnh-inventory.txt", docs_dir / "ghcnh-inventory.txt"),
    ]
    with requests.Session() as sess:
        for key, dst in targets:
            if dst.is_file() and dst.stat().st_size > 0:
                continue
            logger.info("Downloading %s ...", key)
            resp = _http_get_with_backoff(sess, f"{GHCNH_BASE_URL}/{key}", timeout=90.0)
            resp.raise_for_status()
            tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
            tmp.write_bytes(resp.content)
            os.replace(tmp, dst)
    return targets[0][1], targets[1][1], targets[2][1]


def list_candidate_box_stations(
    *,
    docs_dir: Path = STATIONS_DOCS_DIR,
    include_live_vn_s3: bool = True,
) -> list[dict[str, Any]]:
    """
    Lists active candidate GHCNh stations inside 0-30N, 90-130E with valid coordinates
    and elevation, active across 2022-2026 in the GHCNh inventory (plus all live 2026
    Vietnam stations listed on S3).
    """
    st_csv, ct_txt, inv_txt = ensure_ghcnh_docs(docs_dir)

    countries: dict[str, str] = {}
    for line in ct_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if len(line) >= 4:
            countries[line[:2].strip()] = line[3:].strip()

    box_meta: dict[str, dict[str, str]] = {}
    with st_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        for row in csv.DictReader(f):
            try:
                lat = float(row["LATITUDE"])
                lon = float(row["LONGITUDE"])
            except (ValueError, KeyError):
                continue
            if BOX_LAT_MIN <= lat <= BOX_LAT_MAX and BOX_LON_MIN <= lon <= BOX_LON_MAX:
                sid = row["GHCN_ID"].strip()
                box_meta[sid] = row

    inv_counts: dict[str, dict[int, list[int]]] = defaultdict(dict)
    with inv_txt.open("r", encoding="utf-8", errors="ignore") as f:
        f.readline()
        for line in f:
            parts = line.split()
            if len(parts) < 14:
                continue
            sid = parts[0]
            if sid not in box_meta:
                continue
            yr = int(parts[1])
            if yr < 2022:
                continue
            inv_counts[sid][yr] = [int(x) for x in parts[2:14]]

    selected_ids: set[str] = set()
    for sid, yrs in inv_counts.items():
        tr_m = sum(1 for y in (2022, 2023, 2024) for c in yrs.get(y, [0] * 12) if c >= 25)
        y25_m = sum(1 for c in yrs.get(2025, [0] * 12) if c >= 25)
        y26_m = sum(1 for c in yrs.get(2026, [0] * 12)[:2] if c >= 25)
        if tr_m >= 18 and y25_m >= 8 and y26_m >= 1:
            selected_ids.add(sid)

    if include_live_vn_s3:
        try:
            ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
            with requests.Session() as sess:
                resp = _http_get_with_backoff(
                    sess,
                    f"{GHCNH_BASE_URL}/?list-type=2&prefix=hourly/access/by-year/2026/psv/GHCNh_VM&max-keys=1000",
                    timeout=30.0,
                )
                if resp.status_code == 200:
                    root = ET.fromstring(resp.text)
                    for key_el in root.findall(".//s3:Contents/s3:Key", ns):
                        if key_el.text:
                            sid = key_el.text.split("/")[-1].replace("GHCNh_", "").replace("_2026.psv", "")
                            if sid in box_meta:
                                selected_ids.add(sid)
        except Exception as exc:
            logger.warning("Could not refresh live VM* S3 list: %s", exc)

    static_path = STATIC_FIELDS_PATH if STATIC_FIELDS_PATH.is_file() else (ML_MODELS_DIR / "static_fields.npz")
    elev_box, lsm_box = load_static_fields(static_path)

    out: list[dict[str, Any]] = []
    for sid in sorted(selected_ids):
        row = box_meta[sid]
        elev_raw = (row.get("ELEVATION") or "").strip()
        try:
            elev_m = float(elev_raw)
        except ValueError:
            continue
        if elev_m <= -500.0 or elev_m > 6000.0:
            continue
        lat = float(row["LATITUDE"])
        lon = float(row["LONGITUDE"])
        iso = (row.get("ISO_CODE") or "").strip()
        cc = sid[:2]
        country = countries.get(cc, iso or cc)
        is_vn = cc == "VM" or iso == "VN"
        model_elev = float(bilinear_sample_box(elev_box, [lat], [lon])[0])
        land_frac, is_coastal = assess_station_coastal_flag(lsm_box, lat, lon)
        out.append(
            {
                "id": sid,
                "name": (row.get("NAME") or "").strip(),
                "countryCode": cc,
                "country": country,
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
    return out


def parse_ghcnh_psv_text(
    psv_text: str,
) -> tuple[list[int], list[float], list[float], dict[str, int]]:
    """
    Parses a single GHCNh PSV file into aligned (timestamps_s, temp_c, wind_ms) lists
    plus per-file QC counters.
    """
    lines = psv_text.splitlines()
    if len(lines) < 2:
        return [], [], [], {"rows": 0, "t_ok": 0, "w_ok": 0, "t_qc": 0, "w_qc": 0, "t_bounds": 0, "w_bounds": 0}

    hdr = lines[0].split("|")
    idx = {col: i for i, col in enumerate(hdr)}
    i_dt = idx.get("DATE")
    i_t = idx.get("temperature")
    i_tq = idx.get("temperature_Quality_Code")
    i_w = idx.get("wind_speed")
    i_wq = idx.get("wind_speed_Quality_Code")
    if i_dt is None:
        return [], [], [], {"rows": 0, "t_ok": 0, "w_ok": 0, "t_qc": 0, "w_qc": 0, "t_bounds": 0, "w_bounds": 0}

    ts_list: list[int] = []
    t_list: list[float] = []
    w_list: list[float] = []
    stats = {"rows": 0, "t_ok": 0, "w_ok": 0, "t_qc": 0, "w_qc": 0, "t_bounds": 0, "w_bounds": 0}
    max_needed = max(x for x in (i_dt, i_t, i_tq, i_w, i_wq) if x is not None)

    for ln in lines[1:]:
        parts = ln.split("|")
        if len(parts) <= max_needed:
            continue
        epoch = parse_ghcnh_utc_epoch_seconds(parts[i_dt])
        if epoch is None:
            continue
        stats["rows"] += 1

        tv, t_st = parse_qc_value(
            parts[i_t] if i_t is not None else "",
            parts[i_tq] if i_tq is not None else "",
            var="t2m",
        )
        wv, w_st = parse_qc_value(
            parts[i_w] if i_w is not None else "",
            parts[i_wq] if i_wq is not None else "",
            var="wind",
        )
        if t_st == "ok":
            stats["t_ok"] += 1
        elif t_st == "qc_flag":
            stats["t_qc"] += 1
        elif t_st == "bounds":
            stats["t_bounds"] += 1

        if w_st == "ok":
            stats["w_ok"] += 1
        elif w_st == "qc_flag":
            stats["w_qc"] += 1
        elif w_st == "bounds":
            stats["w_bounds"] += 1

        if tv is not None or wv is not None:
            ts_list.append(epoch)
            t_list.append(tv if tv is not None else float("nan"))
            w_list.append(wv if wv is not None else float("nan"))

    return ts_list, t_list, w_list, stats


def _build_0012_targets(start_ymd: str, end_ymd: str) -> np.ndarray:
    t0 = int(datetime.fromisoformat(f"{start_ymd}T00:00:00+00:00").timestamp())
    t1 = int(datetime.fromisoformat(f"{end_ymd}T12:00:00+00:00").timestamp())
    return np.arange(t0, t1 + 1, 12 * 3600, dtype=np.int64)


TRAIN_0012_TARGETS = _build_0012_targets("2022-01-01", "2024-12-31")
TEST_0012_TARGETS = _build_0012_targets("2025-07-01", "2026-11-15")


def compute_station_quality_summary(
    ts_s: np.ndarray,
    temp_c: np.ndarray,
    wind_ms: np.ndarray,
    qc_stats: dict[str, int],
) -> dict[str, Any]:
    """Computes valid observation fractions (overall + 00Z/12Z in train and test) and inclusion flags."""
    tr_t = match_nearest_within_window(ts_s, temp_c, TRAIN_0012_TARGETS)
    tr_w = match_nearest_within_window(ts_s, wind_ms, TRAIN_0012_TARGETS)
    te_t = match_nearest_within_window(ts_s, temp_c, TEST_0012_TARGETS)
    te_w = match_nearest_within_window(ts_s, wind_ms, TEST_0012_TARGETS)

    tr_t_frac = float(np.mean(np.isfinite(tr_t)))
    tr_w_frac = float(np.mean(np.isfinite(tr_w)))
    te_t_frac = float(np.mean(np.isfinite(te_t)))
    te_w_frac = float(np.mean(np.isfinite(te_w)))

    raw_rows = max(1, int(qc_stats.get("rows", len(ts_s))))
    t_valid_frac = float(qc_stats.get("t_ok", int(np.sum(np.isfinite(temp_c))))) / raw_rows
    w_valid_frac = float(qc_stats.get("w_ok", int(np.sum(np.isfinite(wind_ms))))) / raw_rows

    latest_iso = (
        datetime.fromtimestamp(int(ts_s[-1]), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if len(ts_s) > 0
        else None
    )

    return {
        "rawRows": int(qc_stats.get("rows", len(ts_s))),
        "validTempRows": int(qc_stats.get("t_ok", int(np.sum(np.isfinite(temp_c))))),
        "validWindRows": int(qc_stats.get("w_ok", int(np.sum(np.isfinite(wind_ms))))),
        "rejectedTempQc": int(qc_stats.get("t_qc", 0)),
        "rejectedWindQc": int(qc_stats.get("w_qc", 0)),
        "rejectedTempBounds": int(qc_stats.get("t_bounds", 0)),
        "rejectedWindBounds": int(qc_stats.get("w_bounds", 0)),
        "tempValidFrac": round(t_valid_frac, 4),
        "windValidFrac": round(w_valid_frac, 4),
        "train0012TempFrac": round(tr_t_frac, 4),
        "train0012WindFrac": round(tr_w_frac, 4),
        "test0012TempFrac": round(te_t_frac, 4),
        "test0012WindFrac": round(te_w_frac, 4),
        "includeT2m": bool(te_t_frac >= MIN_TEST_0012_FRAC and tr_t_frac >= MIN_TRAIN_0012_FRAC),
        "includeWind": bool(te_w_frac >= MIN_TEST_0012_FRAC and tr_w_frac >= MIN_TRAIN_0012_FRAC),
        "latestObsUtc": latest_iso,
    }


def download_station_obs(
    station_meta: dict[str, Any],
    *,
    obs_dir: Path = STATIONS_OBS_DIR,
    years: Sequence[int] = DEFAULT_YEARS,
    force: bool = False,
) -> dict[str, Any]:
    """
    Downloads 2022..2026 GHCNh PSV files for one station politely and stores a compact
    QC'd .npz under ml/data/stations/obs/<STATION_ID>.npz. Idempotent & resumable.
    """
    sid = str(station_meta["id"])
    out_path = obs_dir / f"{sid}.npz"
    if not force and out_path.is_file():
        with np.load(out_path, allow_pickle=False) as d:
            ts_s = d["ts_s"]
            temp_c = d["temp_c"]
            wind_ms = d["wind_ms"]
            qc_stats = {
                "rows": int(d["raw_rows"]),
                "t_ok": int(d["valid_t_rows"]),
                "w_ok": int(d["valid_w_rows"]),
                "t_qc": int(d["rej_t_qc"]),
                "w_qc": int(d["rej_w_qc"]),
                "t_bounds": int(d["rej_t_bounds"]),
                "w_bounds": int(d["rej_w_bounds"]),
            }
        quality = compute_station_quality_summary(ts_s, temp_c, wind_ms, qc_stats)
        return {**station_meta, "quality": quality, "cached": True}

    all_ts: list[int] = []
    all_t: list[float] = []
    all_w: list[float] = []
    tot_stats: dict[str, int] = {
        "rows": 0,
        "t_ok": 0,
        "w_ok": 0,
        "t_qc": 0,
        "w_qc": 0,
        "t_bounds": 0,
        "w_bounds": 0,
    }
    years_loaded: list[int] = []

    with requests.Session() as sess:
        for yr in years:
            url = f"{GHCNH_BASE_URL}/hourly/access/by-year/{yr}/psv/GHCNh_{sid}_{yr}.psv"
            try:
                resp = _http_get_with_backoff(sess, url, timeout=30.0)
            except Exception as exc:
                logger.warning("Failed fetching %s %d: %s", sid, yr, exc)
                continue
            if resp.status_code != 200:
                continue
            years_loaded.append(int(yr))
            ts_y, t_y, w_y, st_y = parse_ghcnh_psv_text(resp.text)
            all_ts.extend(ts_y)
            all_t.extend(t_y)
            all_w.extend(w_y)
            for k in tot_stats:
                tot_stats[k] += st_y[k]

    if all_ts:
        ts_arr = np.asarray(all_ts, dtype=np.int64)
        t_arr = np.asarray(all_t, dtype=np.float32)
        w_arr = np.asarray(all_w, dtype=np.float32)
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr = ts_arr[order]
        t_arr = t_arr[order]
        w_arr = w_arr[order]
    else:
        ts_arr = np.zeros(0, dtype=np.int64)
        t_arr = np.zeros(0, dtype=np.float32)
        w_arr = np.zeros(0, dtype=np.float32)

    obs_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = obs_dir / f".{sid}.tmp.{os.getpid()}.npz"
    try:
        np.savez_compressed(
            tmp_path,
            ts_s=ts_arr,
            temp_c=t_arr,
            wind_ms=w_arr,
            years_loaded=np.asarray(years_loaded, dtype=np.int16),
            raw_rows=np.int32(tot_stats["rows"]),
            valid_t_rows=np.int32(tot_stats["t_ok"]),
            valid_w_rows=np.int32(tot_stats["w_ok"]),
            rej_t_qc=np.int32(tot_stats["t_qc"]),
            rej_w_qc=np.int32(tot_stats["w_qc"]),
            rej_t_bounds=np.int32(tot_stats["t_bounds"]),
            rej_w_bounds=np.int32(tot_stats["w_bounds"]),
        )
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    quality = compute_station_quality_summary(ts_arr, t_arr, w_arr, tot_stats)
    return {**station_meta, "quality": quality, "cached": False}


def load_station_obs_arrays(
    station_id: str,
    obs_dir: Path = STATIONS_OBS_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = obs_dir / f"{station_id}.npz"
    with np.load(p, allow_pickle=False) as d:
        return d["ts_s"].astype(np.int64), d["temp_c"].astype(np.float32), d["wind_ms"].astype(np.float32)


def build_station_dataset(
    *,
    max_workers: int = 6,
    force: bool = False,
) -> dict[str, Any]:
    """Downloads and QC's all candidate GHCNh stations in 0-30N, 90-130E and writes station_catalog.json."""
    started = time.perf_counter()
    candidates = list_candidate_box_stations()
    logger.info("Building GHCNh station dataset for %d active box candidates (workers=%d)...", len(candidates), max_workers)

    results: list[dict[str, Any]] = []
    cached_n = 0
    downloaded_n = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(download_station_obs, meta, force=force): meta["id"] for meta in candidates}
        done_n = 0
        for fut in as_completed(futs):
            done_n += 1
            rec = fut.result()
            if rec.pop("cached", False):
                cached_n += 1
            else:
                downloaded_n += 1
            results.append(rec)
            if done_n % 50 == 0 or done_n == len(candidates):
                logger.info("Stations processed: %d/%d (downloaded=%d, cached=%d)", done_n, len(candidates), downloaded_n, cached_n)

    results.sort(key=lambda r: r["id"])

    inc_t2m = [r for r in results if r["quality"]["includeT2m"]]
    inc_wind = [r for r in results if r["quality"]["includeWind"]]
    vn_t2m = [r for r in inc_t2m if r["isVietnam"]]
    vn_wind = [r for r in inc_wind if r["isVietnam"]]

    total_obs_bytes = sum(p.stat().st_size for p in STATIONS_OBS_DIR.glob("*.npz")) if STATIONS_OBS_DIR.is_dir() else 0

    catalog = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "NOAA NCEI GHCNh v1.1 (AWS noaa-ghcnh-pds)",
        "attribution": GHCNH_ATTRIBUTION_TEXT,
        "inclusionRule": {
            "minTest0012Frac": MIN_TEST_0012_FRAC,
            "minTrain0012Frac": MIN_TRAIN_0012_FRAC,
            "matchWindowMinutes": 30,
            "tempBoundsC": [TEMP_MIN_C, TEMP_MAX_C],
            "windBoundsMs": [WIND_MIN_MS, WIND_MAX_MS],
            "rejectedQualityCodes": sorted(REJECTED_QUALITY_CODES),
        },
        "counts": {
            "candidatesEvaluated": len(results),
            "includedT2mBox": len(inc_t2m),
            "includedWindBox": len(inc_wind),
            "includedT2mVietnam": len(vn_t2m),
            "includedWindVietnam": len(vn_wind),
            "includedT2mByCountry": dict(Counter(r["country"] for r in inc_t2m).most_common()),
            "includedWindByCountry": dict(Counter(r["country"] for r in inc_wind).most_common()),
            "includedT2mVietnamByRegion": dict(Counter(r["region"] for r in vn_t2m)),
            "includedWindVietnamByRegion": dict(Counter(r["region"] for r in vn_wind)),
            "coastalOrIslandT2mBox": sum(1 for r in inc_t2m if r["isCoastalOrIsland"]),
            "coastalOrIslandWindBox": sum(1 for r in inc_wind if r["isCoastalOrIsland"]),
        },
        "diskObsMB": round(total_obs_bytes / (1024 * 1024), 2),
        "elapsedSec": round(time.perf_counter() - started, 1),
        "stations": results,
    }

    ML_STATIONS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_json = STATION_CATALOG_PATH.with_name(f".catalog.tmp.{os.getpid()}.json")
    tmp_json.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    os.replace(tmp_json, STATION_CATALOG_PATH)

    logger.info(
        "Station dataset complete in %.1fs (%.2f MB): T2m=%d (VN=%d), Wind=%d (VN=%d)",
        catalog["elapsedSec"],
        catalog["diskObsMB"],
        len(inc_t2m),
        len(vn_t2m),
        len(inc_wind),
        len(vn_wind),
    )
    return catalog


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    parser = argparse.ArgumentParser(prog="python -m ml.stations_io", description="Download & QC NOAA GHCNh stations over SE Asia.")
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    cat = build_station_dataset(max_workers=args.max_workers, force=args.force)
    print(json.dumps(cat["counts"], indent=2))
    print(f"Disk obs size: {cat['diskObsMB']} MB | Elapsed: {cat['elapsedSec']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
