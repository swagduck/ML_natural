from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

# Workspace paths (data & artifacts are gitignored; committed release weights live in ml/models)
ML_ROOT = Path(__file__).resolve().parent
ML_DATA_DIR = ML_ROOT / "data"
ML_ARTIFACTS_DIR = ML_ROOT / "artifacts"
ML_MODELS_DIR = ML_ROOT / "models"
GFS_ERA5_DIR = ML_DATA_DIR / "gfs_era5"
ERA5_CACHE_DIR = ML_DATA_DIR / "era5_cache"
ECMWF_TEST_DIR = ML_DATA_DIR / "ecmwf_test"
STATIC_FIELDS_PATH = ML_DATA_DIR / "static_fields.npz"
QUALITY_REPORT_PATH = ML_DATA_DIR / "data_quality_report.json"

# Regional ML box: 0-30N, 90-130E on the canonical 0.5-deg global grid
# Global 0.5-deg grid (361 x 720):
#   lat: +90.0 .. -90.0 (row = int((90 - lat) * 2))
#   lon: -180.0 .. +179.5 (col = int((lon + 180) * 2))
BOX_LAT_MIN = 0.0
BOX_LAT_MAX = 30.0
BOX_LON_MIN = 90.0
BOX_LON_MAX = 130.0
GRID_RES_DEG = 0.5

GLOBAL_ROW_START = int(round((90.0 - BOX_LAT_MAX) / GRID_RES_DEG))  # 120 (+30.0 N)
GLOBAL_ROW_END = int(round((90.0 - BOX_LAT_MIN) / GRID_RES_DEG)) + 1  # 181 (0.0 N inclusive)
GLOBAL_COL_START = int(round((BOX_LON_MIN + 180.0) / GRID_RES_DEG))  # 540 (+90.0 E)
GLOBAL_COL_END = int(round((BOX_LON_MAX + 180.0) / GRID_RES_DEG)) + 1  # 621 (+130.0 E inclusive)

BOX_HEIGHT = GLOBAL_ROW_END - GLOBAL_ROW_START  # 61
BOX_WIDTH = GLOBAL_COL_END - GLOBAL_COL_START  # 81

# 0.25-deg ERA5 grid (721 x 1440, lat +90..-90, lon 0..359.75) exact indices
ERA5_ROW_START = int(round((90.0 - BOX_LAT_MAX) / 0.25))  # 240 (+30.0 N)
ERA5_ROW_END = int(round((90.0 - BOX_LAT_MIN) / 0.25)) + 1  # 361 (0.0 N inclusive)
ERA5_COL_START = int(round(BOX_LON_MIN / 0.25))  # 360 (+90.0 E)
ERA5_COL_END = int(round(BOX_LON_MAX / 0.25)) + 1  # 521 (+130.0 E inclusive)

# Forecast configuration
INIT_CYCLE_UTC = 0  # 00Z only
LEAD_HOURS: tuple[int, ...] = (12, 24, 48, 72, 96, 120)
TARGET_VARIABLES: tuple[str, ...] = ("t2m", "wind")
VARIABLE_UNITS: dict[str, str] = {
    "t2m": "°C",
    "wind": "m/s",
}

# Default period & split boundaries (strict 5-day gap between splits so 120h valid times never overlap)
DEFAULT_START_DATE = date(2022, 1, 1)
DEFAULT_END_DATE = date(2026, 11, 10)  # +120h valid time = 2026-11-15 (verified live in ARCO-ERA5)
DEFAULT_INIT_STRIDE_DAYS = 4  # Near-independent synoptic regimes (~4-day decorrelation)
SPLIT_GAP_DAYS = 5

# GFS operational upgrade / model-drift notes verified against official NWS/NCEP notices (weather.gov)
GFS_DRIFT_NOTES: tuple[str, ...] = (
    "2022-11-29 (NWS SCN 22-104 Updated): NOAA GFS upgraded from v16.2.2 to v16.3.0 (1200 UTC run).",
    "2024-07-02 (NWS SCN 24-65): Minor operational GFS v16.3.16 update.",
    "GFS v17 (coupled atmosphere-ocean-ice-wave, C1152): planned, date unconfirmed (NWS PNS 26-29 Updated on 2026-10-28 revised the target to late 2027; no formal SCN has been issued).",
)

GFS_V16_UPGRADE_NOTE = "Trained on GFS v16-era data; accuracy may change after a GFS upgrade."

# Wind storm guard thresholds (m/s), tuned strictly on the 44-date validation split (2025-01..2025-06):
# raised-cosine weight w(GFS wind) = 1.0 below 14.0 m/s, ramping smoothly to 0.0 at 20.0 m/s.
# Keeps validation overall wind RMSE cost below 1% (+0.91%) while preserving storm-core peak winds.
WIND_STORM_GUARD_LOW_MS = 14.0
WIND_STORM_GUARD_HIGH_MS = 20.0

ERA5_CONSISTENCY_NOTE = (
    "Earthmover ERA5 (train, 2022–2024) and Google ARCO-ERA5 (val/test, 2025–2026) use the identical "
    "separable 3×3 binomial anti-aliasing 0.25°→0.5° regridding (verified max_abs ≤ 0.016 °C / 0.007 m/s "
    "on overlap dates). Recent ARCO-ERA5 months (within the ~2–3 month Copernicus consolidation lag) may "
    "be ERA5T (preliminary)."
)

ERA5_REANALYSIS_NOTE = (
    "ERA5 is a gridded atmospheric reanalysis, not station observations. All comparisons against ERA5 "
    "measure closeness to ERA5; ERA5 also smooths tropical cyclone peak winds relative to higher-resolution "
    "NWP and best-track observations."
)

# Public cloud endpoints
ARCO_ERA5_BASE_URL = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/"
    "ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
)
EARTHMOVER_ERA5_BUCKET = "earthmover-icechunk-era5"
EARTHMOVER_ERA5_PREFIX = "era5_surface_aws"
EARTHMOVER_ERA5_REGION = "us-east-1"

GFS_S3_BASE_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"

# Feather width in degrees for seamless blending of ML correction back into global GFS
FEATHER_WIDTH_DEG = 5.0

# Exact Copernicus ERA5 licence attribution wording (verified in official Licence to use Copernicus Products)
ERA5_ATTRIBUTION_TEXT = (
    "Contains modified Copernicus Climate Change Service information 2026 (ERA5 reanalysis via Google ARCO-ERA5 "
    "and Earthmover AWS Open Data). Neither the European Commission nor ECMWF is responsible for any use "
    "that may be made of the Copernicus information or data it contains."
)


def box_lats_deg() -> np.ndarray:
    """Latitude coordinate vector (+30.0 down to 0.0, step 0.5°, length 61)."""
    return np.linspace(BOX_LAT_MAX, BOX_LAT_MIN, BOX_HEIGHT, dtype=np.float32)


def box_lons_deg() -> np.ndarray:
    """Longitude coordinate vector (+90.0 up to +130.0, step 0.5°, length 81)."""
    return np.linspace(BOX_LON_MIN, BOX_LON_MAX, BOX_WIDTH, dtype=np.float32)


def box_area_weights() -> np.ndarray:
    """2D cosine-latitude area weights for the (61, 81) regional box."""
    lats = box_lats_deg().astype(np.float64)
    w_lat = np.maximum(np.cos(np.deg2rad(lats)), 0.0)
    return np.broadcast_to(w_lat[:, None], (BOX_HEIGHT, BOX_WIDTH)).copy()


@dataclass(frozen=True)
class EvaluationMasks:
    """Boolean (61, 81) masks for every required evaluation domain."""

    box: np.ndarray
    se_asia: np.ndarray
    vietnam_land: np.ndarray
    land: np.ndarray
    sea: np.ndarray


def build_evaluation_masks(land_sea_mask: np.ndarray) -> EvaluationMasks:
    """
    Constructs boolean (61, 81) evaluation masks:
      - box:          full 0-30N, 90-130E
      - se_asia:      5-25N, 100-115E (matches existing Model Lab se_asia box)
      - vietnam_land: 8-24N, 102-110E intersected with land_sea_mask >= 0.5
      - land:         land_sea_mask >= 0.5 inside box
      - sea:          land_sea_mask < 0.5 inside box
    """
    lsm = np.asarray(land_sea_mask, dtype=np.float32)
    if lsm.shape != (BOX_HEIGHT, BOX_WIDTH):
        raise ValueError(f"Expected land_sea_mask shape {(BOX_HEIGHT, BOX_WIDTH)}, got {lsm.shape}")

    lat2d = box_lats_deg()[:, None]
    lon2d = box_lons_deg()[None, :]

    box_mask = np.ones((BOX_HEIGHT, BOX_WIDTH), dtype=bool)
    se_asia_mask = (lat2d >= 5.0) & (lat2d <= 25.0) & (lon2d >= 100.0) & (lon2d <= 115.0)
    land_mask = lsm >= 0.5
    sea_mask = ~land_mask
    vietnam_box = (lat2d >= 8.0) & (lat2d <= 24.0) & (lon2d >= 102.0) & (lon2d <= 110.0)
    vietnam_land_mask = vietnam_box & land_mask

    return EvaluationMasks(
        box=box_mask,
        se_asia=se_asia_mask,
        vietnam_land=vietnam_land_mask,
        land=land_mask,
        sea=sea_mask,
    )


def month_to_season(month: int) -> str:
    """Maps calendar month (1..12) to standard meteorological season code."""
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"
