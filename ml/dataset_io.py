from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterator

import numpy as np

from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    ECMWF_TEST_DIR,
    GFS_ERA5_DIR,
    LEAD_HOURS,
    STATIC_FIELDS_PATH,
)
from .splits import DEFAULT_SPLIT_SPEC, SplitName, TimeSplitSpec, partition_dates_by_split, verify_no_split_leakage


@dataclass(frozen=True)
class DateSample:
    init_date: date
    lead_hours: tuple[int, ...]
    # All shapes: (len(lead_hours), 61, 81) float32
    gfs_t2m_c: np.ndarray
    gfs_u10: np.ndarray
    gfs_v10: np.ndarray
    gfs_wind_ms: np.ndarray
    gfs_mslp_hpa: np.ndarray
    era5_t2m_c: np.ndarray
    era5_wind_ms: np.ndarray


def load_static_fields(static_path: Path = STATIC_FIELDS_PATH) -> tuple[np.ndarray, np.ndarray]:
    with np.load(static_path, allow_pickle=False) as d:
        elev = d["elevation_m"].astype(np.float32)
        lsm = d["land_sea_mask"].astype(np.float32)
    if elev.shape != (BOX_HEIGHT, BOX_WIDTH) or lsm.shape != (BOX_HEIGHT, BOX_WIDTH):
        raise ValueError(f"Unexpected static field shape: elev={elev.shape}, lsm={lsm.shape}")
    return elev, lsm


def list_available_dates(
    data_dir: Path = GFS_ERA5_DIR,
    spec: TimeSplitSpec = DEFAULT_SPLIT_SPEC,
) -> dict[SplitName, list[date]]:
    """Lists all built YYYY-MM-DD.npz samples partitioned strictly by TimeSplitSpec."""
    dates: list[date] = []
    if data_dir.is_dir():
        for p in sorted(data_dir.glob("*.npz")):
            if p.name.startswith("."):
                continue
            try:
                d = date.fromisoformat(p.stem)
            except ValueError:
                continue
            dates.append(d)

    splits = partition_dates_by_split(dates, spec=spec)
    verify_no_split_leakage(
        splits["train"],
        splits["val"],
        splits["test"],
        min_gap_days=spec.gap_days,
        max_lead_hours=max(LEAD_HOURS),
    )
    return splits


def load_date_sample(init_date: date, data_dir: Path = GFS_ERA5_DIR) -> DateSample:
    p = data_dir / f"{init_date.strftime('%Y-%m-%d')}.npz"
    with np.load(p, allow_pickle=False) as d:
        leads = tuple(int(x) for x in d["lead_hours"].tolist())
        gt = d["gfs_t2m_c"].astype(np.float32)
        gu = d["gfs_u10"].astype(np.float32)
        gv = d["gfs_v10"].astype(np.float32)
        gm = d["gfs_mslp_hpa"].astype(np.float32)
        et = d["era5_t2m_c"].astype(np.float32)
        ew = d["era5_wind_ms"].astype(np.float32)
    gw = np.hypot(gu, gv).astype(np.float32)
    return DateSample(
        init_date=init_date,
        lead_hours=leads,
        gfs_t2m_c=gt,
        gfs_u10=gu,
        gfs_v10=gv,
        gfs_wind_ms=gw,
        gfs_mslp_hpa=gm,
        era5_t2m_c=et,
        era5_wind_ms=ew,
    )


def iter_split_samples(
    dates: list[date],
    data_dir: Path = GFS_ERA5_DIR,
) -> Iterator[DateSample]:
    for d in dates:
        yield load_date_sample(d, data_dir=data_dir)


def load_ecmwf_baseline_sample(
    model_id: str,
    init_date: date,
    ecmwf_dir: Path = ECMWF_TEST_DIR,
) -> dict[str, np.ndarray] | None:
    p = ecmwf_dir / model_id / f"{init_date.strftime('%Y-%m-%d')}.npz"
    if not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as d:
            return {
                "lead_hours": d["lead_hours"].astype(np.int32),
                "t2m_c": d["t2m_c"].astype(np.float32),
                "wind_speed_ms": d["wind_speed_ms"].astype(np.float32),
            }
    except Exception:
        return None
