from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Mapping

import numpy as np

from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    FEATHER_WIDTH_DEG,
    GLOBAL_COL_END,
    GLOBAL_COL_START,
    GLOBAL_ROW_END,
    GLOBAL_ROW_START,
    GRID_RES_DEG,
    WIND_STORM_GUARD_HIGH_MS,
    WIND_STORM_GUARD_LOW_MS,
    box_lats_deg,
    box_lons_deg,
)

# Exact ordered list of 18 forecast-side-only features (zero truth inputs!)
FEATURE_NAMES: tuple[str, ...] = (
    "gfs_t2m_c",
    "gfs_u10",
    "gfs_v10",
    "gfs_wind_speed",
    "gfs_mslp_hpa",
    "lead_hour",
    "sin_doy",
    "cos_doy",
    "sin_hour",
    "cos_hour",
    "lat",
    "lon",
    "elevation_m",
    "land_sea_mask",
    "t2m_nb3_mean",
    "t2m_nb3_std",
    "wind_nb3_mean",
    "wind_nb3_std",
)

NUM_FEATURES = len(FEATURE_NAMES)


def neighborhood_3x3_mean_std(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes exact 3x3 local neighborhood mean and standard deviation over a 2D
    regional field using edge padding (zero external deps, fully vectorized float32).
    """
    arr = np.asarray(field, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")

    padded = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    # Accumulate sum and sum-of-squares over all 9 offsets
    s1 = np.zeros_like(arr, dtype=np.float32)
    s2 = np.zeros_like(arr, dtype=np.float32)
    h, w = arr.shape
    for dy in range(3):
        for dx in range(3):
            patch = padded[dy : dy + h, dx : dx + w]
            s1 += patch
            s2 += patch * patch
    mean = s1 / np.float32(9.0)
    var = np.maximum(s2 / np.float32(9.0) - mean * mean, np.float32(0.0))
    return mean, np.sqrt(var).astype(np.float32)


def build_feature_cube(
    *,
    gfs_t2m_c: np.ndarray,
    gfs_u10: np.ndarray,
    gfs_v10: np.ndarray,
    gfs_mslp_hpa: np.ndarray,
    lead_hour: int,
    valid_time_utc: datetime,
    elevation_m: np.ndarray,
    land_sea_mask: np.ndarray,
    lat2d: np.ndarray | None = None,
    lon2d: np.ndarray | None = None,
) -> np.ndarray:
    """
    Constructs the (NUM_FEATURES, H, W) float32 feature cube for a single forecast lead.

    Strictly forecast-side only: accepts ONLY raw GFS forecast fields, forecast timing,
    coordinates, and static topography/land-sea mask. Never accepts any ERA5/truth fields.
    """
    t2m = np.asarray(gfs_t2m_c, dtype=np.float32)
    u10 = np.asarray(gfs_u10, dtype=np.float32)
    v10 = np.asarray(gfs_v10, dtype=np.float32)
    mslp = np.asarray(gfs_mslp_hpa, dtype=np.float32)
    elev = np.asarray(elevation_m, dtype=np.float32)
    lsm = np.asarray(land_sea_mask, dtype=np.float32)

    h, w = t2m.shape
    for name, arr in (
        ("gfs_u10", u10),
        ("gfs_v10", v10),
        ("gfs_mslp_hpa", mslp),
        ("elevation_m", elev),
        ("land_sea_mask", lsm),
    ):
        if arr.shape != (h, w):
            raise ValueError(f"Shape mismatch for {name}: expected {(h, w)}, got {arr.shape}")

    ws = np.hypot(u10, v10).astype(np.float32)
    t2m_mean, t2m_std = neighborhood_3x3_mean_std(t2m)
    ws_mean, ws_std = neighborhood_3x3_mean_std(ws)

    vt = valid_time_utc.astimezone(timezone.utc) if valid_time_utc.tzinfo else valid_time_utc.replace(tzinfo=timezone.utc)
    doy = vt.timetuple().tm_yday
    doy_angle = 2.0 * math.pi * (doy - 1) / 365.25
    hour_angle = 2.0 * math.pi * (vt.hour + vt.minute / 60.0) / 24.0

    if lat2d is None:
        lat2d = np.broadcast_to(box_lats_deg()[:, None], (h, w))
    if lon2d is None:
        lon2d = np.broadcast_to(box_lons_deg()[None, :], (h, w))

    cube = np.empty((NUM_FEATURES, h, w), dtype=np.float32)
    cube[0] = t2m
    cube[1] = u10
    cube[2] = v10
    cube[3] = ws
    cube[4] = mslp
    cube[5].fill(float(lead_hour))
    cube[6].fill(math.sin(doy_angle))
    cube[7].fill(math.cos(doy_angle))
    cube[8].fill(math.sin(hour_angle))
    cube[9].fill(math.cos(hour_angle))
    cube[10] = lat2d
    cube[11] = lon2d
    cube[12] = elev
    cube[13] = lsm
    cube[14] = t2m_mean
    cube[15] = t2m_std
    cube[16] = ws_mean
    cube[17] = ws_std
    return cube


def build_feature_matrix_from_cube(
    cube: np.ndarray,
    flat_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Flattens a (C, H, W) feature cube to (N, C) float32, optionally selecting grid indices."""
    c, h, w = cube.shape
    mat = cube.reshape(c, h * w).T  # (H*W, C)
    if flat_indices is not None:
        return np.ascontiguousarray(mat[flat_indices], dtype=np.float32)
    return np.ascontiguousarray(mat, dtype=np.float32)


def compute_error_targets(
    *,
    era5_t2m_c: np.ndarray,
    era5_wind_ms: np.ndarray,
    gfs_t2m_c: np.ndarray,
    gfs_wind_ms: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Computes supervised learning targets = ERA5 - GFS (additive correction to add to raw GFS).
    Adding predicted target back to raw GFS yields the bias-corrected forecast:
      corrected = gfs + pred_error
    """
    return {
        "t2m": (np.asarray(era5_t2m_c, dtype=np.float32) - np.asarray(gfs_t2m_c, dtype=np.float32)),
        "wind": (np.asarray(era5_wind_ms, dtype=np.float32) - np.asarray(gfs_wind_ms, dtype=np.float32)),
    }


def compute_feather_mask(
    height: int = BOX_HEIGHT,
    width: int = BOX_WIDTH,
    *,
    feather_deg: float = FEATHER_WIDTH_DEG,
    res_deg: float = GRID_RES_DEG,
) -> np.ndarray:
    """
    Builds a smooth 2D [0, 1] raised-cosine blending mask for the regional ML box:
      - 0.0 strictly along all 4 outer box edges so there is zero step discontinuity
        against unmodified global GFS outside the box.
      - Smoothly ramps from 0.0 -> 1.0 over `feather_deg` (default 5.0° = 10 grid steps).
      - 1.0 strictly across the entire interior core (5-25N, 95-125E — covering 100% of
        se_asia [5-25N, 100-115E] and Vietnam [8-24N, 102-110E] at full weight!).
    """
    n_pix = max(1.0, float(feather_deg) / float(res_deg))

    def _axis_weights(n: int) -> np.ndarray:
        idx = np.arange(n, dtype=np.float32)
        dist = np.minimum(idx, (n - 1) - idx)  # 0 at both outer edges
        t = np.clip(dist / np.float32(n_pix), np.float32(0.0), np.float32(1.0))
        # Raised-cosine (C1-smooth) ramp: 0 at edge, 1 at interior
        return (np.float32(0.5) - np.float32(0.5) * np.cos(t * np.float32(math.pi))).astype(np.float32)

    wy = _axis_weights(height)
    wx = _axis_weights(width)
    return (wy[:, None] * wx[None, :]).astype(np.float32)


def blend_regional_correction_into_global(
    global_gfs: np.ndarray,
    delta_box: np.ndarray,
    *,
    feather_deg: float = FEATHER_WIDTH_DEG,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
    """
    Smoothly applies a regional additive correction `delta_box` (shape 61x81) onto a
    global 0.5-deg GFS grid (shape 361x720) using the raised-cosine feather mask.
    Pixels outside the box are bit-for-bit identical to `global_gfs`.
    """
    base = np.asarray(global_gfs, dtype=np.float32)
    delta = np.asarray(delta_box, dtype=np.float32)
    if base.shape != (361, 720):
        raise ValueError(f"Expected global 0.5-deg shape (361, 720), got {base.shape}")
    if delta.shape != (BOX_HEIGHT, BOX_WIDTH):
        raise ValueError(f"Expected box shape {(BOX_HEIGHT, BOX_WIDTH)}, got {delta.shape}")

    mask = compute_feather_mask(BOX_HEIGHT, BOX_WIDTH, feather_deg=feather_deg, res_deg=GRID_RES_DEG)
    out = base.copy()
    blended_box = base[GLOBAL_ROW_START:GLOBAL_ROW_END, GLOBAL_COL_START:GLOBAL_COL_END] + mask * delta
    if clip_min is not None:
        blended_box = np.maximum(blended_box, np.float32(clip_min))
    if clip_max is not None:
        blended_box = np.minimum(blended_box, np.float32(clip_max))
    out[GLOBAL_ROW_START:GLOBAL_ROW_END, GLOBAL_COL_START:GLOBAL_COL_END] = blended_box
    return out


def wind_storm_guard_weight(
    gfs_wind_speed: np.ndarray,
    *,
    low_ms: float = WIND_STORM_GUARD_LOW_MS,
    high_ms: float = WIND_STORM_GUARD_HIGH_MS,
) -> np.ndarray:
    """
    Smooth raised-cosine weight w(GFS wind speed) in [0, 1] that protects extreme storm winds
    from MSE regression-to-the-mean damping:
      - w = 1.0 when gfs_wind_speed <= low_ms  (full ML bias correction on normal/monsoon winds)
      - smooth raised-cosine ramp 1 -> 0 across (low_ms, high_ms)
      - w = 0.0 when gfs_wind_speed >= high_ms (unmodified GFS peak winds inside storm cores)
    """
    ws = np.asarray(gfs_wind_speed, dtype=np.float32)
    span = max(float(high_ms) - float(low_ms), 1e-5)
    t = np.clip((ws - np.float32(low_ms)) / np.float32(span), np.float32(0.0), np.float32(1.0))
    return (np.float32(0.5) * (np.float32(1.0) + np.cos(t * np.float32(math.pi)))).astype(np.float32)


def diurnal_validity_weight(valid_time_utc: datetime) -> float:
    """
    Smooth 12-hour raised-cosine diurnal validity weight w(valid_time_utc) in [0, 1].
    GFS-ML was trained and station-verified exclusively at 00Z and 12Z valid hours
    (07:00 and 19:00 ICT), where sin_hour == 0. Real-station verification at unseen
    06Z/18Z hours (13:00/01:00 ICT) revealed significant Vietnam afternoon wind
    degradation and an overnight warm bias shift.
      - 00Z / 12Z: w = 1.0 (full validated correction; identical on all M5/M6 test frames)
      - 03Z / 09Z / 15Z / 21Z: w = 0.5 (smooth transition during 3-hourly playback)
      - 06Z / 18Z: w = 0.0 (unmodified raw GFS at unvalidated diurnal hours)
    """
    vt = valid_time_utc.astimezone(timezone.utc) if valid_time_utc.tzinfo else valid_time_utc.replace(tzinfo=timezone.utc)
    hours = vt.hour + vt.minute / 60.0 + vt.second / 3600.0
    w = 0.5 * (1.0 + math.cos(2.0 * math.pi * hours / 12.0))
    # Snap tiny floating-point residuals at exact 06Z/18Z (e.g. 1e-16) cleanly to 0.0
    if w < 1e-6:
        return 0.0
    if w > 1.0 - 1e-6:
        return 1.0
    return float(w)


def lead_coverage_weight(lead_hour: int) -> float:
    """
    Smooth lead-time coverage weight in [0, 1]:
      - lead <= 0h: 0.0 (unmodified analysis)
      - 0h < lead < 12h: linear ramp lead / 12.0
      - 12h <= lead <= 120h: 1.0 (validated training range)
      - lead > 120h: smooth ramp down to 0.0 over 24h
    """
    lh = float(lead_hour)
    if lh <= 0.0:
        return 0.0
    if lh < 12.0:
        return lh / 12.0
    if lh <= 120.0:
        return 1.0
    if lh >= 144.0:
        return 0.0
    t = (lh - 120.0) / 24.0
    return float(0.5 * (1.0 + math.cos(t * math.pi)))


def scale_wind_uv_to_corrected_speed(
    global_u: np.ndarray,
    global_v: np.ndarray,
    delta_speed_box: np.ndarray,
    *,
    feather_deg: float = FEATHER_WIDTH_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Applies a feathered regional wind-speed correction while preserving wind direction
    (scales u10 and v10 smoothly by corrected_speed / raw_speed; avoids division by zero
    in calm winds < 0.25 m/s).
    """
    u = np.asarray(global_u, dtype=np.float32)
    v = np.asarray(global_v, dtype=np.float32)
    raw_speed = np.hypot(u, v).astype(np.float32)
    corr_speed = blend_regional_correction_into_global(
        raw_speed,
        delta_speed_box,
        feather_deg=feather_deg,
        clip_min=0.0,
        clip_max=100.0,
    )
    scale = np.where(raw_speed > np.float32(0.25), corr_speed / np.maximum(raw_speed, np.float32(0.25)), np.float32(1.0))
    return (u * scale).astype(np.float32), (v * scale).astype(np.float32)


def forecast_valid_time(init_date_str: str, lead_hour: int, init_cycle_utc: int = 0) -> datetime:
    """Computes UTC valid time for YYYY-MM-DD + init_cycle_utc + lead_hour."""
    base = datetime.strptime(init_date_str, "%Y-%m-%d").replace(
        hour=init_cycle_utc, minute=0, second=0, microsecond=0, tzinfo=timezone.utc
    )
    return base + timedelta(hours=int(lead_hour))


def check_no_truth_keys(feature_inputs: Mapping[str, object]) -> None:
    """Guardrail helper verifying no ERA5/truth keys are passed into feature construction."""
    forbidden = ("era5", "truth", "target", "label", "error", "obs")
    for k in feature_inputs.keys():
        low = k.lower()
        if any(tok in low for tok in forbidden):
            raise ValueError(f"Truth/target leakage detected in feature input key: {k!r}")
