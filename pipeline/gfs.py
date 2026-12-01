from __future__ import annotations

"""Backward-compatible facade re-exporting NOAA GFS helpers from pipeline.models.gfs."""

from datetime import datetime
from typing import Callable, Iterable, Sequence

import numpy as np
import requests

from .models.base import generate_candidate_cycles as _generate_candidate_cycles
from .models.base import request_with_retry
from .models.gfs import (
    GFS_CYCLES_UTC,
    GFS_TARGET_FIELDS,
    GfsCycle,
    GfsModelAdapter,
    IdxEntry,
    parse_gfs_idx,
)
from .models.gfs import select_target_entries as _select_target_entries


def generate_candidate_cycles(now_utc: datetime, max_lookback_cycles: int = 8) -> list[GfsCycle]:
    return [
        GfsCycle(run_time=c.run_time, model_id="gfs")
        for c in _generate_candidate_cycles(now_utc, max_lookback_cycles=max_lookback_cycles, model_id="gfs")
    ]


def select_target_entries(entries: Iterable[IdxEntry]) -> dict[str, IdxEntry]:
    return _select_target_entries(entries, legacy_keys=True)


def pick_latest_available_cycle(
    *,
    base_url: str,
    forecast_hours: Sequence[int],
    now_utc: datetime | None = None,
    max_lookback_cycles: int = 8,
    check_url_fn: Callable[[str], bool] | None = None,
    session: requests.Session | None = None,
) -> GfsCycle:
    adapter = GfsModelAdapter(base_url=base_url)
    return adapter.pick_latest_available_cycle(
        forecast_hours=forecast_hours,
        now_utc=now_utc,
        max_lookback_cycles=max_lookback_cycles,
        check_url_fn=check_url_fn,
        session=session,
    )


def fetch_and_decode_gfs_fields(
    session: requests.Session,
    base_url: str,
    cycle: GfsCycle,
    forecast_hour: int,
    required_keys: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    adapter = GfsModelAdapter(base_url=base_url)
    norm = adapter.fetch_normalized_fields(
        session,
        cycle,
        forecast_hour,
        required_keys=required_keys,
    )
    out: dict[str, np.ndarray] = {}
    if "u10" in norm:
        out["u10"] = norm["u10"]
    if "v10" in norm:
        out["v10"] = norm["v10"]
    if "temp_k" in norm:
        out["temp"] = norm["temp_k"] - np.float32(273.15)
    if "clouds_pct" in norm:
        out["clouds"] = norm["clouds_pct"]
    if "precip_mm_h" in norm:
        out["precip"] = norm["precip_mm_h"]
    if "pressure_pa" in norm:
        out["pressure"] = norm["pressure_pa"] / np.float32(100.0)
    return out


__all__ = [
    "GFS_CYCLES_UTC",
    "GFS_TARGET_FIELDS",
    "GfsCycle",
    "IdxEntry",
    "generate_candidate_cycles",
    "request_with_retry",
    "pick_latest_available_cycle",
    "parse_gfs_idx",
    "select_target_entries",
    "fetch_and_decode_gfs_fields",
]
