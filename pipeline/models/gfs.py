from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable, Sequence

import numpy as np
import requests

from ..config import DEFAULT_GFS_BUCKET_BASE_URL
from ..regrid import (
    convert_gfs_prate_to_mm_h,
    normalize_cloud_cover_percent,
    normalize_lat_lon_grid,
    regrid_to_half_degree,
)
from .base import (
    ModelAdapter,
    ModelCycle,
    RunFetchContext,
    decode_grib2_with_coords,
    default_url_exists,
    generate_candidate_cycles,
    request_with_retry,
)

logger = logging.getLogger(__name__)

# Official NOAA Open Data Dissemination (NODD) GFS AWS S3 bucket
# Docs: https://registry.opendata.aws/noaa-gfs-bdp-pds/
# Path layout: gfs.YYYYMMDD/CC/atmos/gfs.tCCz.pgrb2.0p50.fFFF (+ .idx sidecar)
#              gfs.YYYYMMDD/CC/atmos/gfs.tCCz.pgrb2.0p25.fFFF (+ .idx sidecar)
GFS_CYCLES_UTC = (0, 6, 12, 18)


@dataclass(frozen=True)
class GfsCycle(ModelCycle):
    model_id: str = "gfs"

    def grib_url(self, base_url: str, forecast_hour: int, resolution: str = "0p50") -> str:
        return (
            f"{base_url}/gfs.{self.date_str}/{self.cycle_str}/atmos/"
            f"gfs.t{self.cycle_str}z.pgrb2.{resolution}.f{forecast_hour:03d}"
        )

    def idx_url(self, base_url: str, forecast_hour: int, resolution: str = "0p50") -> str:
        return f"{self.grib_url(base_url, forecast_hour, resolution=resolution)}.idx"


@dataclass(frozen=True)
class IdxEntry:
    message_num: int
    start_byte: int
    end_byte: int | None
    var: str
    level: str
    forecast_desc: str


# Target GFS GRIB2 messages mapped to canonical field keys
GFS_TARGET_FIELDS: dict[str, tuple[str, str]] = {
    "u10": ("UGRD", "10 m above ground"),
    "v10": ("VGRD", "10 m above ground"),
    "temp_k": ("TMP", "2 m above ground"),
    "clouds_pct": ("TCDC", "entire atmosphere"),
    "precip_mm_h": ("PRATE", "surface"),
    "pressure_pa": ("PRMSL", "mean sea level"),
}

# Legacy key aliases so callers using ("temp", "clouds", "precip", "pressure") continue working
LEGACY_KEY_MAP: dict[str, str] = {
    "u10": "u10",
    "v10": "v10",
    "temp": "temp_k",
    "temp_k": "temp_k",
    "clouds": "clouds_pct",
    "clouds_pct": "clouds_pct",
    "precip": "precip_mm_h",
    "precip_mm_h": "precip_mm_h",
    "pressure": "pressure_pa",
    "pressure_pa": "pressure_pa",
}


def parse_gfs_idx(idx_text: str) -> list[IdxEntry]:
    """Parses a NOAA GFS .idx inventory file into ordered byte-range entries."""
    raw_rows: list[tuple[int, int, str, str, str]] = []
    for line in idx_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 6:
            continue
        try:
            msg_num = int(parts[0])
            start_byte = int(parts[1])
        except ValueError:
            continue
        raw_rows.append((msg_num, start_byte, parts[3].strip(), parts[4].strip(), parts[5].strip()))

    entries: list[IdxEntry] = []
    for i, (msg_num, start_byte, var, level, fdesc) in enumerate(raw_rows):
        end_byte = raw_rows[i + 1][1] - 1 if i + 1 < len(raw_rows) else None
        entries.append(
            IdxEntry(
                message_num=msg_num,
                start_byte=start_byte,
                end_byte=end_byte,
                var=var,
                level=level,
                forecast_desc=fdesc,
            )
        )
    return entries


def select_target_entries(entries: Iterable[IdxEntry], *, legacy_keys: bool = False) -> dict[str, IdxEntry]:
    """
    Finds the instantaneous GRIB2 .idx entries for all 6 required GFS fields.
    Prefers non-averaged (instantaneous) fields when both instantaneous and
    time-averaged entries exist (e.g., TCDC and PRATE at f003+).
    """
    entry_list = list(entries)
    selected: dict[str, IdxEntry] = {}

    legacy_names = {
        "u10": "u10",
        "v10": "v10",
        "temp_k": "temp",
        "clouds_pct": "clouds",
        "precip_mm_h": "precip",
        "pressure_pa": "pressure",
    }

    for key, (target_var, target_level) in GFS_TARGET_FIELDS.items():
        matches = [e for e in entry_list if e.var == target_var and e.level == target_level]
        if not matches:
            raise KeyError(f"Missing required GFS field {target_var}:{target_level} in .idx file")

        instantaneous = [e for e in matches if "ave" not in e.forecast_desc.lower()]
        out_key = legacy_names[key] if legacy_keys else key
        selected[out_key] = instantaneous[0] if instantaneous else matches[0]

    return selected


class GfsModelAdapter(ModelAdapter):
    model_id = "gfs"
    display_name = "NOAA GFS"
    short_label = "GFS"
    provider = "NOAA"
    model_kind = "physics"
    default_step_hours = 3

    def __init__(self, base_url: str = DEFAULT_GFS_BUCKET_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")

    def pick_latest_available_cycle(
        self,
        *,
        forecast_hours: Sequence[int],
        now_utc: datetime | None = None,
        max_lookback_cycles: int = 8,
        check_url_fn: Callable[[str], bool] | None = None,
        session: requests.Session | None = None,
    ) -> GfsCycle:
        if not forecast_hours:
            raise ValueError("forecast_hours must not be empty")

        hours_sorted = sorted(set(forecast_hours))
        probe_hours = sorted({hours_sorted[0], hours_sorted[len(hours_sorted) // 2], hours_sorted[-1]})

        own_session = session is None and check_url_fn is None
        sess = session or requests.Session()
        checker = check_url_fn or (lambda url: default_url_exists(sess, url))

        try:
            candidates = [
                GfsCycle(run_time=c.run_time, model_id="gfs", source_base_url=self.base_url)
                for c in generate_candidate_cycles(
                    now_utc or datetime.now(timezone.utc),
                    max_lookback_cycles=max_lookback_cycles,
                    model_id="gfs",
                )
            ]

            for cycle in candidates:
                all_present = True
                for fh in probe_hours:
                    if not checker(cycle.idx_url(self.base_url, fh)):
                        all_present = False
                        break
                    if not checker(cycle.grib_url(self.base_url, fh)):
                        all_present = False
                        break

                if all_present:
                    for fh in hours_sorted:
                        if fh in probe_hours:
                            continue
                        if not checker(cycle.idx_url(self.base_url, fh)):
                            all_present = False
                            break

                if all_present:
                    logger.info("Selected complete NOAA GFS cycle: %s (%sZ)", cycle.date_str, cycle.cycle_str)
                    return cycle

                logger.info(
                    "GFS cycle %s %sZ incomplete or unavailable; checking previous cycle",
                    cycle.date_str,
                    cycle.cycle_str,
                )

            raise RuntimeError(
                f"No complete GFS cycle found across the last {max_lookback_cycles} cycles "
                f"for hours {hours_sorted[0]}..{hours_sorted[-1]}"
            )
        finally:
            if own_session:
                sess.close()

    def _get_idx_entries(
        self,
        session: requests.Session,
        cycle: GfsCycle,
        forecast_hour: int,
        resolution: str,
        context: RunFetchContext | None,
    ) -> list[IdxEntry]:
        cache_key = f"gfs:{resolution}:{cycle.run_id}:{forecast_hour}"
        if context is not None:
            cached = context.get_index(cache_key)
            if cached is not None:
                return cached

        base_url = cycle.source_base_url or self.base_url
        idx_url = cycle.idx_url(base_url, forecast_hour, resolution=resolution)
        idx_resp = request_with_retry(session, "GET", idx_url, timeout=20.0)
        idx_resp.raise_for_status()
        entries = parse_gfs_idx(idx_resp.text)
        if context is not None:
            context.set_index(cache_key, entries)
        return entries

    def _fetch_entry_bytes(
        self,
        session: requests.Session,
        grib_url: str,
        entry: IdxEntry,
    ) -> bytes:
        range_header = (
            f"bytes={entry.start_byte}-{entry.end_byte}"
            if entry.end_byte is not None
            else f"bytes={entry.start_byte}-"
        )
        msg_resp = request_with_retry(
            session,
            "GET",
            grib_url,
            headers={"Range": range_header},
            timeout=30.0,
        )
        if msg_resp.status_code not in (200, 206):
            msg_resp.raise_for_status()
        return msg_resp.content

    def fetch_normalized_fields(
        self,
        session: requests.Session,
        cycle: ModelCycle,
        forecast_hour: int,
        *,
        required_keys: Sequence[str] | None = None,
        step_hours: int = 3,
        context: RunFetchContext | None = None,
    ) -> dict[str, np.ndarray]:
        gfs_cycle = (
            cycle
            if isinstance(cycle, GfsCycle)
            else GfsCycle(run_time=cycle.run_time, model_id="gfs", source_base_url=cycle.source_base_url or self.base_url)
        )
        base_url = gfs_cycle.source_base_url or self.base_url
        grib_url = gfs_cycle.grib_url(base_url, forecast_hour, resolution="0p50")

        entries = self._get_idx_entries(session, gfs_cycle, forecast_hour, "0p50", context)
        selected = select_target_entries(entries, legacy_keys=False)

        raw_keys = list(required_keys) if required_keys is not None else list(GFS_TARGET_FIELDS.keys())
        canonical_keys = [LEGACY_KEY_MAP.get(k, k) for k in raw_keys]

        decoded: dict[str, np.ndarray] = {}
        for key in canonical_keys:
            raw_bytes = self._fetch_entry_bytes(session, grib_url, selected[key])
            arr, lats, lons = decode_grib2_with_coords(raw_bytes)
            grid = regrid_to_half_degree(arr, lats=lats, lons=lons)

            if key == "clouds_pct":
                grid = normalize_cloud_cover_percent(grid, is_fraction=False)
            elif key == "precip_mm_h":
                grid = convert_gfs_prate_to_mm_h(grid)

            decoded[key] = grid

        return decoded

    def fetch_mslp_0p25_pa(
        self,
        session: requests.Session,
        cycle: ModelCycle,
        forecast_hour: int,
        *,
        context: RunFetchContext | None = None,
    ) -> np.ndarray:
        if context is not None:
            cached = context.get_mslp_0p25(cycle.run_id, forecast_hour)
            if cached is not None:
                return cached

        gfs_cycle = (
            cycle
            if isinstance(cycle, GfsCycle)
            else GfsCycle(run_time=cycle.run_time, model_id="gfs", source_base_url=cycle.source_base_url or self.base_url)
        )
        base_url = gfs_cycle.source_base_url or self.base_url
        entries = self._get_idx_entries(session, gfs_cycle, forecast_hour, "0p25", context)
        matches = [e for e in entries if e.var == "PRMSL" and e.level == "mean sea level"]
        if not matches:
            raise KeyError(f"Missing PRMSL:mean sea level in GFS 0p25 .idx for f{forecast_hour:03d}")

        grib_url = gfs_cycle.grib_url(base_url, forecast_hour, resolution="0p25")
        raw_bytes = self._fetch_entry_bytes(session, grib_url, matches[0])
        arr, lats, lons = decode_grib2_with_coords(raw_bytes)
        norm_0p25 = normalize_lat_lon_grid(arr, lats=lats, lons=lons)

        if context is not None:
            context.set_mslp_0p25(cycle.run_id, forecast_hour, norm_0p25)
        return norm_0p25
