from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass(frozen=True)
class TruthFieldBundle:
    """1.0-degree (-180..+179, +90..-90) observed/analysis truth fields for a valid time."""

    valid_time: datetime
    truth_source: str  # e.g. "era5", "consensus_gfs_ifs", "gfs_analysis", "ifs_analysis"
    truth_label: str
    t2m_k: np.ndarray        # shape (181, 360) float32, Kelvin
    wind_speed_ms: np.ndarray  # shape (181, 360) float32, m/s
    mslp_pa: np.ndarray      # shape (181, 360) float32, Pascals
    contributing_centers: tuple[str, ...] = ()

    def field_for_variable(self, variable: str) -> np.ndarray:
        if variable == "temp":
            return self.t2m_k
        if variable == "wind":
            return self.wind_speed_ms
        if variable == "pressure":
            return self.mslp_pa / np.float32(100.0)  # hPa
        raise ValueError(f"Unsupported truth variable: {variable!r}")


class TruthProvider(ABC):
    """Pluggable truth provider interface for forecast verification."""

    source_id: str
    label: str

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if this truth provider is configured and usable."""

    @abstractmethod
    def get_truth(self, valid_time: datetime) -> TruthFieldBundle | None:
        """Returns 1-degree truth fields for valid_time UTC, or None if unavailable."""
