from __future__ import annotations

import logging
import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Literal, Sequence

import gribberish
import numpy as np
import requests

logger = logging.getLogger(__name__)

SYNOPTIC_CYCLES_UTC = (0, 6, 12, 18)

# Canonical physical field keys returned by all ModelAdapter implementations:
#   - u10:        10 m eastward wind (m/s)
#   - v10:        10 m northward wind (m/s)
#   - temp_k:     2 m air temperature (K)
#   - pressure_pa: mean sea level pressure (Pa)
#   - clouds_pct: total cloud cover (% 0..100)
#   - precip_mm_h: precipitation rate (mm/h >= 0)
CANONICAL_FIELD_KEYS = ("u10", "v10", "temp_k", "pressure_pa", "clouds_pct", "precip_mm_h")


@dataclass(frozen=True)
class ModelCycle:
    """Identifies a forecast initialization cycle for any NWP or ML model."""

    run_time: datetime  # UTC datetime aligned to 00/06/12/18Z
    model_id: str = "gfs"
    source_base_url: str | None = None

    @property
    def date_str(self) -> str:
        return self.run_time.strftime("%Y%m%d")

    @property
    def cycle_str(self) -> str:
        return f"{self.run_time.hour:02d}"

    @property
    def run_id(self) -> str:
        # Windows/URL-safe ISO-8601 UTC folder name (no colons)
        return self.run_time.strftime("%Y-%m-%dT%H-%M-%SZ")

    @property
    def run_iso(self) -> str:
        return self.run_time.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class RunFetchContext:
    """Thread-safe per-run cache shared across concurrent forecast-hour workers."""

    _lock: threading.Lock = field(default_factory=threading.Lock)
    index_cache: dict[str, Any] = field(default_factory=dict)
    tp_accum_cache: dict[tuple[str, int], np.ndarray] = field(default_factory=dict)
    mslp_0p25_cache: dict[tuple[str, int], np.ndarray] = field(default_factory=dict)

    def get_index(self, key: str) -> Any | None:
        with self._lock:
            return self.index_cache.get(key)

    def set_index(self, key: str, value: Any) -> None:
        with self._lock:
            self.index_cache[key] = value

    def get_tp(self, run_id: str, forecast_hour: int) -> np.ndarray | None:
        with self._lock:
            return self.tp_accum_cache.get((run_id, forecast_hour))

    def set_tp(self, run_id: str, forecast_hour: int, value: np.ndarray) -> None:
        with self._lock:
            self.tp_accum_cache[(run_id, forecast_hour)] = value

    def get_mslp_0p25(self, run_id: str, forecast_hour: int) -> np.ndarray | None:
        with self._lock:
            return self.mslp_0p25_cache.get((run_id, forecast_hour))

    def set_mslp_0p25(self, run_id: str, forecast_hour: int, value: np.ndarray) -> None:
        with self._lock:
            self.mslp_0p25_cache[(run_id, forecast_hour)] = value


def generate_candidate_cycles(
    now_utc: datetime,
    max_lookback_cycles: int = 8,
    *,
    model_id: str = "gfs",
) -> list[ModelCycle]:
    """Generates candidate 00/06/12/18 UTC cycles in reverse chronological order."""
    utc_now = now_utc.astimezone(timezone.utc)
    floored_hour = (utc_now.hour // 6) * 6
    latest = utc_now.replace(hour=floored_hour, minute=0, second=0, microsecond=0)
    return [
        ModelCycle(run_time=latest - timedelta(hours=6 * i), model_id=model_id)
        for i in range(max_lookback_cycles)
    ]


def request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 25.0,
    max_retries: int = 4,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """Performs an HTTP request with exponential backoff on transient failures."""
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            resp = session.request(method, url, headers=headers, timeout=timeout)
            if resp.status_code in (408, 429) or resp.status_code >= 500:
                if attempt == max_retries:
                    resp.raise_for_status()
                delay = min(initial_delay * (backoff_factor**attempt), 20.0)
                delay *= 0.9 + 0.2 * random.random()
                logger.warning(
                    "Transient HTTP %s for %s (attempt %d/%d); retrying in %.1fs",
                    resp.status_code,
                    url,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                sleep_fn(delay)
                continue
            return resp
        except requests.RequestException as exc:
            last_err = exc
            if attempt == max_retries:
                raise
            delay = min(initial_delay * (backoff_factor**attempt), 20.0)
            delay *= 0.9 + 0.2 * random.random()
            logger.warning(
                "Network error fetching %s (attempt %d/%d): %s; retrying in %.1fs",
                url,
                attempt + 1,
                max_retries,
                exc,
                delay,
            )
            sleep_fn(delay)

    assert last_err is not None
    raise last_err


def default_url_exists(session: requests.Session, url: str) -> bool:
    resp = request_with_retry(session, "HEAD", url, timeout=12.0, max_retries=2, initial_delay=0.5)
    return resp.status_code == 200


def decode_grib2_with_coords(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decodes a single GRIB2 message via gribberish into:
      (data_2d_float32, lats_1d, lons_1d)
    """
    meta = gribberish.parse_grib_message_metadata(raw_bytes, 0)
    grid_shape = tuple(meta.grid_shape)
    arr = np.asarray(gribberish.parse_grib_array(raw_bytes, 0), dtype=np.float32)
    arr = arr.reshape(grid_shape)
    lats, lons = meta.latlng()
    return arr, np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64)


class ModelAdapter(ABC):
    """Unified interface for all forecast model adapters (GFS, ECMWF IFS, ECMWF AIFS)."""

    model_id: str
    display_name: str
    short_label: str
    provider: str
    model_kind: Literal["physics", "ml"]
    default_step_hours: int

    def resolve_step_hours(self, requested_step_hours: int | None = None) -> int:
        if self.model_id in ("ifs", "aifs"):
            # ECMWF models run every 6h for uniform cadence across IFS & AIFS
            return 6
        return requested_step_hours if requested_step_hours in (3, 6) else self.default_step_hours

    def forecast_hours(self, max_hour: int = 120, step_hours: int | None = None) -> list[int]:
        step = self.resolve_step_hours(step_hours)
        return list(range(0, max_hour + 1, step))

    @abstractmethod
    def pick_latest_available_cycle(
        self,
        *,
        forecast_hours: Sequence[int],
        now_utc: datetime | None = None,
        max_lookback_cycles: int = 8,
        check_url_fn: Callable[[str], bool] | None = None,
        session: requests.Session | None = None,
    ) -> ModelCycle:
        """Selects the latest complete 00/06/12/18 UTC cycle with fallback to previous cycles."""

    @abstractmethod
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
        """
        Fetches and normalizes requested fields onto the canonical 0.5-degree grid
        (shape 361x720, lat +90..-90, lon -180..+179.5) in canonical physical units:
          - u10, v10:    m/s
          - temp_k:      K
          - pressure_pa: Pa
          - clouds_pct:  % (0..100)
          - precip_mm_h: mm/h (>= 0)
        """

    @abstractmethod
    def fetch_mslp_0p25_pa(
        self,
        session: requests.Session,
        cycle: ModelCycle,
        forecast_hour: int,
        *,
        context: RunFetchContext | None = None,
    ) -> np.ndarray:
        """
        Fetches native 0.25-degree Mean Sea Level Pressure (Pa) normalized to
        North->South (+90..-90) and West->East (-180..+179.75), shape (721, 1440),
        for high-precision tropical cyclone vortex tracking.
        """
