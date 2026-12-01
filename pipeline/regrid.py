from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image

# Standard 0.5-degree global regular lat/lon grid aligned with equirectangular globe UVs:
#   lon: -180.0 .. +179.5 (720 columns, step 0.5°)
#   lat: +90.0  .. -90.0  (361 rows,    step 0.5°, row 0 = North Pole)
TARGET_WIDTH = 720
TARGET_HEIGHT = 361
TARGET_RESOLUTION_DEG = 0.5

# Standard 1.0-degree global verification archive grid:
#   lon: -180.0 .. +179.0 (360 columns, step 1.0°)
#   lat: +90.0  .. -90.0  (181 rows,    step 1.0°, row 0 = North Pole)
ARCHIVE_WIDTH = 360
ARCHIVE_HEIGHT = 181
ARCHIVE_RESOLUTION_DEG = 1.0

GRID_METADATA = {
    "width": TARGET_WIDTH,
    "height": TARGET_HEIGHT,
    "resolutionDeg": TARGET_RESOLUTION_DEG,
    "lonMin": -180.0,
    "lonMax": 179.5,
    "latMin": -90.0,
    "latMax": 90.0,
}


def detect_needs_lon_roll(lons: np.ndarray | None, fallback_lon_0_360: bool = True) -> bool:
    """
    Determines whether a global regular longitude axis starts near 0° (0..360, needs
    half-width roll to map column 0 -> -180°) or already starts near ±180° (-180..+180).
    """
    if lons is None or len(lons) == 0:
        return fallback_lon_0_360
    first_lon = float(lons[0]) % 360.0
    # Starts near 180° (180..359.75, 0..179.75) -> already aligned with -180..+180
    if abs(first_lon - 180.0) < 2.0:
        return False
    # Starts near 0° (0..359.5) -> must roll half-width so col 0 becomes -180°
    if first_lon < 2.0 or first_lon > 358.0:
        return True
    return fallback_lon_0_360


def normalize_lat_lon_grid(
    arr: np.ndarray,
    *,
    lats: np.ndarray | None = None,
    lons: np.ndarray | None = None,
    source_lon_0_360: bool | None = None,
) -> np.ndarray:
    """
    Normalizes any 2D global (lat, lon) grid to:
      - float32 with finite values (NaN/inf replaced with finite median or 0)
      - Latitude ordered North -> South (+90 .. -90)
      - Longitude ordered West -> East (-180 .. +180)
    """
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (lat, lon), got shape {arr.shape}")

    data = np.asarray(arr, dtype=np.float32)

    if not np.all(np.isfinite(data)):
        finite_mask = np.isfinite(data)
        fill_val = float(np.median(data[finite_mask])) if np.any(finite_mask) else 0.0
        data = np.where(finite_mask, data, np.float32(fill_val))

    # Ensure North -> South (+90 .. -90)
    if lats is not None and len(lats) >= 2 and float(lats[0]) < float(lats[-1]):
        data = data[::-1, :]

    if source_lon_0_360 is not None:
        needs_roll = source_lon_0_360
    else:
        needs_roll = detect_needs_lon_roll(lons, fallback_lon_0_360=True)

    if needs_roll:
        data = np.roll(data, shift=data.shape[1] // 2, axis=1)

    return np.ascontiguousarray(data, dtype=np.float32)


def _binomial_antialias_3x3(data: np.ndarray) -> np.ndarray:
    """
    Separable 3x3 binomial low-pass filter ([0.25, 0.5, 0.25]) with periodic
    longitude wrapping and edge clamping at the poles. Removes 0.25° terrain/coastal
    aliasing speckles when downscaling 2x to 0.5° or 1.0° without introducing any shift.
    """
    padded_y = np.pad(data, ((1, 1), (0, 0)), mode="edge")
    smooth_y = (
        np.float32(0.25) * padded_y[:-2, :]
        + np.float32(0.5) * padded_y[1:-1, :]
        + np.float32(0.25) * padded_y[2:, :]
    )
    padded_x = np.concatenate([smooth_y[:, -1:], smooth_y, smooth_y[:, :1]], axis=1)
    return (
        np.float32(0.25) * padded_x[:, :-2]
        + np.float32(0.5) * padded_x[:, 1:-1]
        + np.float32(0.25) * padded_x[:, 2:]
    ).astype(np.float32, copy=False)


def _bilinear_resample_global(data: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Bilinearly resamples a global (-180..+180, +90..-90) grid to (target_h, target_w)."""
    if data.shape == (target_h, target_w):
        return np.ascontiguousarray(data, dtype=np.float32)

    src_h, src_w = data.shape
    # Exact integer-factor downscaling (e.g., 0.25° 721x1440 -> 0.5° 361x720 or 1.0° 181x360)
    # Apply separable 3x3 binomial pre-filter before striding to prevent terrain/coastal aliasing
    if (src_h - 1) % (target_h - 1) == 0 and src_w % target_w == 0:
        sy = (src_h - 1) // (target_h - 1)
        sx = src_w // target_w
        filtered = data
        if sy >= 2 and sx >= 2:
            filtered = _binomial_antialias_3x3(filtered)
        return np.ascontiguousarray(filtered[::sy, ::sx], dtype=np.float32)

    y_coords = np.linspace(0.0, src_h - 1, target_h, dtype=np.float32)
    x_coords = (np.arange(target_w, dtype=np.float32) * (src_w / target_w)) % src_w

    y0 = np.floor(y_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    wy = (y_coords - y0)[:, None]

    x0 = np.floor(x_coords).astype(np.int32) % src_w
    x1 = (x0 + 1) % src_w
    wx = (x_coords - np.floor(x_coords))[None, :]

    top = data[y0[:, None], x0[None, :]] * (1.0 - wx) + data[y0[:, None], x1[None, :]] * wx
    bot = data[y1[:, None], x0[None, :]] * (1.0 - wx) + data[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.ascontiguousarray(out, dtype=np.float32)


def regrid_to_half_degree(
    arr: np.ndarray,
    *,
    source_lon_0_360: bool = True,
    lats: np.ndarray | None = None,
    lons: np.ndarray | None = None,
) -> np.ndarray:
    """
    Regrids a 2D global (lat, lon) field onto a regular 0.5-degree global grid
    of shape (361, 720) with latitude North->South (+90..-90) and longitude
    West->East (-180..+179.5) matching equirectangular Three.js/globe.gl UVs.
    """
    # If lons explicitly provided, auto-detect roll unless caller forced source_lon_0_360=False
    explicit_roll = None if lons is not None else source_lon_0_360
    normalized = normalize_lat_lon_grid(arr, lats=lats, lons=lons, source_lon_0_360=explicit_roll)
    return _bilinear_resample_global(normalized, TARGET_HEIGHT, TARGET_WIDTH)


def regrid_to_one_degree(arr: np.ndarray) -> np.ndarray:
    """
    Regrids an already-normalized (-180..+180, +90..-90) 2D global field onto
    the standard 1.0-degree verification grid of shape (181, 360).
    """
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D array (lat, lon), got shape {data.shape}")
    return _bilinear_resample_global(data, ARCHIVE_HEIGHT, ARCHIVE_WIDTH)


def normalize_cloud_cover_percent(
    arr: np.ndarray,
    *,
    is_fraction: bool | None = None,
) -> np.ndarray:
    """
    Unifies total cloud cover to percentage [0, 100]:
      - GFS TCDC & ECMWF AIFS tcc are already in % [0, 100]
      - ECMWF IFS tcc is a fraction [0, 1] -> multiply by 100
    When is_fraction is None, auto-detects from max value <= 1.05.
    """
    data = np.asarray(arr, dtype=np.float32)
    if is_fraction is None:
        finite = data[np.isfinite(data)]
        max_v = float(np.max(finite)) if finite.size > 0 else 0.0
        is_fraction = 0.0 < max_v <= 1.05
    if is_fraction:
        data = data * np.float32(100.0)
    return np.clip(data, np.float32(0.0), np.float32(100.0))


def derive_precip_rate_mm_h(
    curr_accum: np.ndarray,
    prev_accum: np.ndarray | None,
    *,
    step_hours: float,
    unit: Literal["m", "mm"] = "m",
) -> np.ndarray:
    """
    Derives precipitation rate in mm/h from consecutive accumulated precipitation
    steps (accumulated since forecast start).
      - At first step (prev_accum is None or step_hours <= 0), returns zeros.
      - Clamps negative numerical differences to 0.0 (never negative).
      - Converts metres ('m', ECMWF IFS) via * 1000.0 / step_hours,
        or kg/m^2 == mm ('mm', ECMWF AIFS) via / step_hours.
    """
    curr = np.asarray(curr_accum, dtype=np.float32)
    if prev_accum is None or step_hours <= 0:
        return np.zeros_like(curr, dtype=np.float32)

    prev = np.asarray(prev_accum, dtype=np.float32)
    if curr.shape != prev.shape:
        raise ValueError(f"Accumulated precip shape mismatch: {curr.shape} vs {prev.shape}")

    scale = np.float32(1000.0 if unit == "m" else 1.0)
    delta_mm = np.maximum(curr - prev, np.float32(0.0)) * scale
    return (delta_mm / np.float32(step_hours)).astype(np.float32, copy=False)


def convert_gfs_prate_to_mm_h(prate_kg_m2_s: np.ndarray) -> np.ndarray:
    """Converts GFS instantaneous precipitation rate (kg m^-2 s^-1) to mm/h."""
    arr = np.asarray(prate_kg_m2_s, dtype=np.float32)
    return np.maximum(arr, np.float32(0.0)) * np.float32(3600.0)


@dataclass(frozen=True)
class ScalarQuantization:
    min_val: float
    max_val: float


@dataclass(frozen=True)
class WindQuantization:
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    speed_max: float


def encode_scalar_u8(
    grid: np.ndarray,
    *,
    fixed_min: float | None = None,
    fixed_max: float | None = None,
) -> tuple[np.ndarray, ScalarQuantization]:
    """Quantizes a 2D float grid into an 8-bit uint8 image array and min/max bounds."""
    arr = np.asarray(grid, dtype=np.float32)
    min_val = float(fixed_min) if fixed_min is not None else float(np.min(arr))
    max_val = float(fixed_max) if fixed_max is not None else float(np.max(arr))

    if max_val <= min_val:
        max_val = min_val + 1.0

    norm = np.clip((arr - min_val) / (max_val - min_val), 0.0, 1.0)
    quantized = np.rint(norm * 255.0).astype(np.uint8)
    return quantized, ScalarQuantization(min_val=round(min_val, 4), max_val=round(max_val, 4))


def decode_scalar_u8(quantized: np.ndarray, quant: ScalarQuantization) -> np.ndarray:
    """Reconstructs float32 physical values from an 8-bit quantized array and min/max bounds."""
    norm = np.asarray(quantized, dtype=np.float32) / np.float32(255.0)
    return np.float32(quant.min_val) + norm * np.float32(quant.max_val - quant.min_val)


def encode_wind_rgb_u8(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    *,
    fixed_u_bounds: tuple[float, float] | None = None,
    fixed_v_bounds: tuple[float, float] | None = None,
    fixed_speed_max: float | None = None,
) -> tuple[np.ndarray, WindQuantization]:
    """
    Packs 10m wind (u, v) into an 8-bit RGB image:
      - R channel: quantized U component (eastward m/s)
      - G channel: quantized V component (northward m/s)
      - B channel: quantized wind speed magnitude (0..speed_max m/s)
    """
    u_arr = np.asarray(u_grid, dtype=np.float32)
    v_arr = np.asarray(v_grid, dtype=np.float32)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"U/V grid shape mismatch: {u_arr.shape} vs {v_arr.shape}")

    u_u8, u_q = encode_scalar_u8(
        u_arr,
        fixed_min=fixed_u_bounds[0] if fixed_u_bounds else None,
        fixed_max=fixed_u_bounds[1] if fixed_u_bounds else None,
    )
    v_u8, v_q = encode_scalar_u8(
        v_arr,
        fixed_min=fixed_v_bounds[0] if fixed_v_bounds else None,
        fixed_max=fixed_v_bounds[1] if fixed_v_bounds else None,
    )
    speed = np.hypot(u_arr, v_arr)
    speed_max = max(float(fixed_speed_max) if fixed_speed_max is not None else float(np.max(speed)), 1.0)
    s_u8, s_q = encode_scalar_u8(speed, fixed_min=0.0, fixed_max=speed_max)

    rgb = np.stack([u_u8, v_u8, s_u8], axis=-1)
    return rgb, WindQuantization(
        u_min=u_q.min_val,
        u_max=u_q.max_val,
        v_min=v_q.min_val,
        v_max=v_q.max_val,
        speed_max=s_q.max_val,
    )


def decode_wind_rgb_u8(
    rgb: np.ndarray,
    quant: WindQuantization,
) -> tuple[np.ndarray, np.ndarray]:
    """Decodes an 8-bit RGB packed wind image back into (u, v) float32 grids."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 2:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")

    u = decode_scalar_u8(arr[:, :, 0], ScalarQuantization(quant.u_min, quant.u_max))
    v = decode_scalar_u8(arr[:, :, 1], ScalarQuantization(quant.v_min, quant.v_max))
    return u, v


def scalar_u8_to_png_image(quantized: np.ndarray) -> Image.Image:
    return Image.fromarray(quantized, mode="L")


def wind_rgb_u8_to_png_image(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(rgb, mode="RGB")


def build_sidecar_metadata(
    *,
    model: str = "gfs",
    variable: str,
    unit: str,
    run_iso: str,
    valid_iso: str,
    forecast_hour: int,
    quant: ScalarQuantization | WindQuantization,
) -> dict[str, Any]:
    quant_dict: dict[str, float]
    if isinstance(quant, WindQuantization):
        quant_dict = {
            "uMin": quant.u_min,
            "uMax": quant.u_max,
            "vMin": quant.v_min,
            "vMax": quant.v_max,
            "speedMax": quant.speed_max,
        }
    else:
        quant_dict = {
            "min": quant.min_val,
            "max": quant.max_val,
        }

    return {
        "model": model,
        "variable": variable,
        "unit": unit,
        "runTime": run_iso,
        "validTime": valid_iso,
        "forecastHour": forecast_hour,
        "grid": dict(GRID_METADATA),
        "quantization": quant_dict,
    }
