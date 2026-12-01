from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Sequence

import numpy as np
import requests

from ..config import (
    DEFAULT_ECMWF_AWS_BASE_URL,
    DEFAULT_ECMWF_GCS_BASE_URL,
    DEFAULT_ECMWF_PORTAL_BASE_URL,
)
from ..regrid import (
    derive_precip_rate_mm_h,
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

# Official ECMWF Open Data (CC BY 4.0) AWS S3 mirror & primary portal layout:
#   <base>/<YYYYMMDD>/<HH>z/<ecmwf_model>/0p25/oper/<YYYYMMDD><HH>0000-<step>h-oper-fc.{grib2,index}
ECMWF_PARAM_BY_KEY: dict[str, str] = {
    "u10": "10u",
    "v10": "10v",
    "temp_k": "2t",
    "pressure_pa": "msl",
    "clouds_pct": "tcc",
    "precip_mm_h": "tp",
}


@dataclass(frozen=True)
class EcmwfIndexEntry:
    param: str
    levtype: str
    offset: int
    length: int
    step: int | None = None
    stream: str | None = None


def parse_ecmwf_index(index_text: str) -> list[EcmwfIndexEntry]:
    """Parses ECMWF Open Data JSON-lines .index sidecar into byte-range entries."""
    entries: list[EcmwfIndexEntry] = []
    for raw_line in index_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj: dict[str, Any] = json.loads(line)
        except json.JSONDecodeError:
            continue
        param = str(obj.get("param", "")).strip()
        levtype = str(obj.get("levtype", "")).strip()
        if not param or "_offset" not in obj or "_length" not in obj:
            continue
        try:
            offset = int(obj["_offset"])
            length = int(obj["_length"])
        except (TypeError, ValueError):
            continue
        step_raw = obj.get("step")
        try:
            step_int = int(step_raw) if step_raw is not None else None
        except (TypeError, ValueError):
            step_int = None
        entries.append(
            EcmwfIndexEntry(
                param=param,
                levtype=levtype,
                offset=offset,
                length=length,
                step=step_int,
                stream=str(obj.get("stream", "")).strip() or None,
            )
        )
    return entries


def select_ecmwf_sfc_entry(entries: Sequence[EcmwfIndexEntry], param: str) -> EcmwfIndexEntry:
    for entry in entries:
        if entry.param == param and entry.levtype == "sfc":
            return entry
    for entry in entries:
        if entry.param == param:
            return entry
    raise KeyError(f"Missing ECMWF parameter {param!r} (levtype=sfc) in .index file")


class EcmwfBaseAdapter(ModelAdapter):
    """Shared byte-range GRIB2 fetcher for ECMWF IFS and ECMWF AIFS Single open data."""

    ecmwf_model_slug: str  # "ifs" or "aifs-single"
    ecmwf_stream: str = "oper"
    ecmwf_resol: str = "0p25"
    tcc_is_fraction: bool = True
    tp_unit: Literal["m", "mm"] = "m"
    provider = "ECMWF"
    default_step_hours = 6

    def __init__(
        self,
        aws_base_url: str = DEFAULT_ECMWF_AWS_BASE_URL,
        portal_base_url: str = DEFAULT_ECMWF_PORTAL_BASE_URL,
        gcs_base_url: str = DEFAULT_ECMWF_GCS_BASE_URL,
    ) -> None:
        self.aws_base_url = aws_base_url.rstrip("/")
        self.portal_base_url = portal_base_url.rstrip("/")
        self.gcs_base_url = gcs_base_url.rstrip("/")

    def _ordered_mirrors(self, preferred_base: str | None = None) -> list[str]:
        """Returns deduplicated official ECMWF mirrors with preferred mirror first."""
        raw: list[str] = []
        if preferred_base:
            raw.append(preferred_base.rstrip("/"))
        # Prefer GCS / Portal / AWS order when using default public mirrors so S3 503 SlowDown
        # throttling never stalls downloads; if caller overrode aws_base_url (e.g. unit test mock), keep it first.
        if self.aws_base_url != DEFAULT_ECMWF_AWS_BASE_URL:
            raw.extend([self.aws_base_url, self.portal_base_url])
        else:
            raw.extend([self.gcs_base_url, self.portal_base_url, self.aws_base_url])
        out: list[str] = []
        for url in raw:
            if url and url not in out:
                out.append(url)
        return out

    def _get_with_mirror_failover(
        self,
        session: requests.Session,
        cycle: ModelCycle,
        path_builder: Callable[[str], str],
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 25.0,
    ) -> requests.Response:
        mirrors = self._ordered_mirrors(cycle.source_base_url)
        last_err: Exception | None = None
        for idx, base in enumerate(mirrors):
            url = path_builder(base)
            # Use fewer retries on non-final mirrors so 503 SlowDown fails over quickly
            retries = 1 if idx < len(mirrors) - 1 else 4
            try:
                resp = request_with_retry(
                    session,
                    "GET",
                    url,
                    headers=headers,
                    timeout=timeout,
                    max_retries=retries,
                    initial_delay=0.8,
                )
                if resp.status_code in (200, 206):
                    return resp
                if resp.status_code in (404, 429, 503) and idx < len(mirrors) - 1:
                    logger.info("ECMWF mirror %s returned HTTP %s; failing over to next mirror", base, resp.status_code)
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                last_err = exc
                if idx < len(mirrors) - 1:
                    logger.info("ECMWF mirror %s failed (%s); failing over to next mirror", base, exc)
                    continue
                raise
        assert last_err is not None
        raise last_err

    def build_stem_url(self, base_url: str, cycle: ModelCycle, forecast_hour: int) -> str:
        return (
            f"{base_url}/{cycle.date_str}/{cycle.cycle_str}z/"
            f"{self.ecmwf_model_slug}/{self.ecmwf_resol}/{self.ecmwf_stream}/"
            f"{cycle.date_str}{cycle.cycle_str}0000-{forecast_hour}h-{self.ecmwf_stream}-fc"
        )

    def grib_url(self, base_url: str, cycle: ModelCycle, forecast_hour: int) -> str:
        return f"{self.build_stem_url(base_url, cycle, forecast_hour)}.grib2"

    def idx_url(self, base_url: str, cycle: ModelCycle, forecast_hour: int) -> str:
        return f"{self.build_stem_url(base_url, cycle, forecast_hour)}.index"

    def pick_latest_available_cycle(
        self,
        *,
        forecast_hours: Sequence[int],
        now_utc: datetime | None = None,
        max_lookback_cycles: int = 8,
        check_url_fn: Callable[[str], bool] | None = None,
        session: requests.Session | None = None,
    ) -> ModelCycle:
        if not forecast_hours:
            raise ValueError("forecast_hours must not be empty")

        hours_sorted = sorted(set(forecast_hours))
        probe_hours = sorted({hours_sorted[0], hours_sorted[len(hours_sorted) // 2], hours_sorted[-1]})

        own_session = session is None and check_url_fn is None
        sess = session or requests.Session()
        checker = check_url_fn or (lambda url: default_url_exists(sess, url))

        mirrors = self._ordered_mirrors()

        try:
            candidates = generate_candidate_cycles(
                now_utc or datetime.now(timezone.utc),
                max_lookback_cycles=max_lookback_cycles,
                model_id=self.model_id,
            )

            for base_url in mirrors:
                for cycle in candidates:
                    all_present = True
                    for fh in probe_hours:
                        if not checker(self.idx_url(base_url, cycle, fh)):
                            all_present = False
                            break
                        if not checker(self.grib_url(base_url, cycle, fh)):
                            all_present = False
                            break

                    if all_present:
                        for fh in hours_sorted:
                            if fh in probe_hours:
                                continue
                            if not checker(self.idx_url(base_url, cycle, fh)):
                                all_present = False
                                break

                    if all_present:
                        logger.info(
                            "Selected complete %s cycle: %s (%sZ) via %s",
                            self.display_name,
                            cycle.date_str,
                            cycle.cycle_str,
                            base_url,
                        )
                        return ModelCycle(
                            run_time=cycle.run_time,
                            model_id=self.model_id,
                            source_base_url=base_url,
                        )

                    logger.info(
                        "%s cycle %s %sZ incomplete on %s; checking previous cycle",
                        self.display_name,
                        cycle.date_str,
                        cycle.cycle_str,
                        base_url,
                    )

            raise RuntimeError(
                f"No complete {self.display_name} cycle found across the last {max_lookback_cycles} cycles "
                f"for hours {hours_sorted[0]}..{hours_sorted[-1]}"
            )
        finally:
            if own_session:
                sess.close()

    def _get_index_entries(
        self,
        session: requests.Session,
        cycle: ModelCycle,
        forecast_hour: int,
        context: RunFetchContext | None,
    ) -> list[EcmwfIndexEntry]:
        cache_key = f"{self.model_id}:{cycle.run_id}:{forecast_hour}"
        if context is not None:
            cached = context.get_index(cache_key)
            if cached is not None:
                return cached

        idx_resp = self._get_with_mirror_failover(
            session,
            cycle,
            lambda base: self.idx_url(base, cycle, forecast_hour),
            timeout=20.0,
        )
        entries = parse_ecmwf_index(idx_resp.text)
        if context is not None:
            context.set_index(cache_key, entries)
        return entries

    def _fetch_param_raw_0p25(
        self,
        session: requests.Session,
        cycle: ModelCycle,
        forecast_hour: int,
        param: str,
        context: RunFetchContext | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        entries = self._get_index_entries(session, cycle, forecast_hour, context)
        entry = select_ecmwf_sfc_entry(entries, param)

        end_byte = entry.offset + entry.length - 1
        resp = self._get_with_mirror_failover(
            session,
            cycle,
            lambda base: self.grib_url(base, cycle, forecast_hour),
            headers={"Range": f"bytes={entry.offset}-{end_byte}"},
            timeout=30.0,
        )
        return decode_grib2_with_coords(resp.content)

    def _fetch_tp_accum_half_deg(
        self,
        session: requests.Session,
        cycle: ModelCycle,
        forecast_hour: int,
        context: RunFetchContext | None,
    ) -> np.ndarray:
        if context is not None:
            cached = context.get_tp(cycle.run_id, forecast_hour)
            if cached is not None:
                return cached

        arr, lats, lons = self._fetch_param_raw_0p25(session, cycle, forecast_hour, "tp", context)
        half_deg = regrid_to_half_degree(arr, lats=lats, lons=lons)
        if context is not None:
            context.set_tp(cycle.run_id, forecast_hour, half_deg)
        return half_deg

    def fetch_normalized_fields(
        self,
        session: requests.Session,
        cycle: ModelCycle,
        forecast_hour: int,
        *,
        required_keys: Sequence[str] | None = None,
        step_hours: int = 6,
        context: RunFetchContext | None = None,
    ) -> dict[str, np.ndarray]:
        keys_to_fetch = list(required_keys) if required_keys is not None else list(ECMWF_PARAM_BY_KEY.keys())
        decoded: dict[str, np.ndarray] = {}

        for key in keys_to_fetch:
            if key == "precip_mm_h":
                if forecast_hour <= 0:
                    decoded[key] = np.zeros((361, 720), dtype=np.float32)
                else:
                    prev_fh = max(0, forecast_hour - step_hours)
                    curr_tp = self._fetch_tp_accum_half_deg(session, cycle, forecast_hour, context)
                    prev_tp = (
                        np.zeros_like(curr_tp)
                        if prev_fh == 0
                        else self._fetch_tp_accum_half_deg(session, cycle, prev_fh, context)
                    )
                    decoded[key] = derive_precip_rate_mm_h(
                        curr_tp,
                        prev_tp,
                        step_hours=float(forecast_hour - prev_fh),
                        unit=self.tp_unit,
                    )
                continue

            param = ECMWF_PARAM_BY_KEY[key]
            arr, lats, lons = self._fetch_param_raw_0p25(session, cycle, forecast_hour, param, context)

            # Reuse native 0.25° MSLP in context so cyclone vortex tracking avoids a second download
            if key == "pressure_pa" and context is not None:
                norm_0p25 = normalize_lat_lon_grid(arr, lats=lats, lons=lons)
                context.set_mslp_0p25(cycle.run_id, forecast_hour, norm_0p25)
                grid = regrid_to_half_degree(norm_0p25, source_lon_0_360=False)
            else:
                grid = regrid_to_half_degree(arr, lats=lats, lons=lons)

            if key == "clouds_pct":
                # Auto-safeguard: use model default unless raw values clearly indicate the opposite scale
                finite = grid[np.isfinite(grid)]
                max_val = float(np.max(finite)) if finite.size > 0 else 0.0
                if self.tcc_is_fraction and max_val > 1.5:
                    grid = normalize_cloud_cover_percent(grid, is_fraction=False)
                elif (not self.tcc_is_fraction) and 0.0 < max_val <= 1.05:
                    grid = normalize_cloud_cover_percent(grid, is_fraction=True)
                else:
                    grid = normalize_cloud_cover_percent(grid, is_fraction=self.tcc_is_fraction)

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

        arr, lats, lons = self._fetch_param_raw_0p25(session, cycle, forecast_hour, "msl", context)
        norm_0p25 = normalize_lat_lon_grid(arr, lats=lats, lons=lons)
        if context is not None:
            context.set_mslp_0p25(cycle.run_id, forecast_hour, norm_0p25)
        return norm_0p25
