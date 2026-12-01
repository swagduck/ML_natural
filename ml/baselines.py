from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    GFS_DRIFT_NOTES,
    GFS_ERA5_DIR,
    LEAD_HOURS,
    ML_ARTIFACTS_DIR,
)
from .dataset_io import DateSample, iter_split_samples


@dataclass(frozen=True)
class ClimatologicalBiasModel:
    """
    Climatological bias-correction baseline fit STRICTLY on training dates:
      mean_err[month_idx (0..11), lead_idx, lat, lon] = mean(ERA5 - GFS)
    At inference, adding mean_err (equivalently subtracting GFS - ERA5 bias) yields:
      corrected = raw_gfs + mean_err[valid_month - 1, lead_idx]
    """

    lead_hours: tuple[int, ...]
    # Shapes: (12, num_leads, 61, 81) float32; fallback overall_mean: (num_leads, 61, 81)
    t2m_err_monthly: np.ndarray
    wind_err_monthly: np.ndarray
    t2m_err_overall: np.ndarray
    wind_err_overall: np.ndarray
    month_lead_counts: np.ndarray  # (12, num_leads) int32
    train_start: str
    train_end: str
    n_train_dates: int

    def _lead_index(self, lead_hour: int) -> int:
        if lead_hour in self.lead_hours:
            return self.lead_hours.index(lead_hour)
        # Nearest lead fallback for non-standard lead hours (e.g. +3h/+6h)
        return int(np.argmin([abs(lh - lead_hour) for lh in self.lead_hours]))

    def predict_delta(self, variable: str, valid_month: int, lead_hour: int) -> np.ndarray:
        """Returns additive correction delta (ERA5 - GFS) of shape (61, 81) float32."""
        m_idx = (int(valid_month) - 1) % 12
        l_idx = self._lead_index(int(lead_hour))
        if variable == "t2m":
            if self.month_lead_counts[m_idx, l_idx] > 0:
                return self.t2m_err_monthly[m_idx, l_idx]
            return self.t2m_err_overall[l_idx]
        if variable == "wind":
            if self.month_lead_counts[m_idx, l_idx] > 0:
                return self.wind_err_monthly[m_idx, l_idx]
            return self.wind_err_overall[l_idx]
        raise ValueError(f"Unsupported variable: {variable!r}")

    def save(self, artifacts_dir: Path = ML_ARTIFACTS_DIR) -> tuple[Path, Path]:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        npz_path = artifacts_dir / "clim_bias.npz"
        card_path = artifacts_dir / "clim_bias_card.json"

        tmp_npz = npz_path.with_name(f".{npz_path.stem}.tmp.{os.getpid()}.npz")
        np.savez_compressed(
            tmp_npz,
            lead_hours=np.array(self.lead_hours, dtype=np.int16),
            t2m_err_monthly=self.t2m_err_monthly.astype(np.float32),
            wind_err_monthly=self.wind_err_monthly.astype(np.float32),
            t2m_err_overall=self.t2m_err_overall.astype(np.float32),
            wind_err_overall=self.wind_err_overall.astype(np.float32),
            month_lead_counts=self.month_lead_counts.astype(np.int32),
            train_start=np.array(self.train_start),
            train_end=np.array(self.train_end),
            n_train_dates=np.int32(self.n_train_dates),
        )
        os.replace(tmp_npz, npz_path)

        card = {
            "model": "climatological_bias",
            "description": "Per-grid-point, per-month, per-lead mean error (ERA5 - GFS) fit strictly on training set.",
            "createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "trainingPeriod": [self.train_start, self.train_end],
            "nTrainDates": self.n_train_dates,
            "leadHours": list(self.lead_hours),
            "dataSources": ["NOAA GFS 0.5° (00Z)", "ERA5 Reanalysis (Earthmover AWS / Google ARCO-ERA5)"],
            "gfsDriftNotes": list(GFS_DRIFT_NOTES),
            "meanGfsBiasT2mC": round(float(-np.mean(self.t2m_err_overall)), 4),
            "meanGfsBiasWindMs": round(float(-np.mean(self.wind_err_overall)), 4),
        }
        tmp_card = card_path.with_name(f".{card_path.stem}.tmp.{os.getpid()}.json")
        tmp_card.write_text(json.dumps(card, indent=2), encoding="utf-8")
        os.replace(tmp_card, card_path)
        return npz_path, card_path

    @classmethod
    def load(cls, npz_path: Path = ML_ARTIFACTS_DIR / "clim_bias.npz") -> "ClimatologicalBiasModel":
        with np.load(npz_path, allow_pickle=False) as d:
            return cls(
                lead_hours=tuple(int(x) for x in d["lead_hours"].tolist()),
                t2m_err_monthly=d["t2m_err_monthly"].astype(np.float32),
                wind_err_monthly=d["wind_err_monthly"].astype(np.float32),
                t2m_err_overall=d["t2m_err_overall"].astype(np.float32),
                wind_err_overall=d["wind_err_overall"].astype(np.float32),
                month_lead_counts=d["month_lead_counts"].astype(np.int32),
                train_start=str(d["train_start"].item()),
                train_end=str(d["train_end"].item()),
                n_train_dates=int(d["n_train_dates"].item()),
            )


def fit_climatological_bias_from_samples(
    samples: Iterable[DateSample],
    *,
    lead_hours: Sequence[int] = LEAD_HOURS,
) -> ClimatologicalBiasModel:
    """
    Fits the per-grid-point, per-month, per-lead mean error (ERA5 - GFS) strictly from
    the provided training samples (streaming accumulation, < 40 MB RAM).
    """
    leads = tuple(int(h) for h in lead_hours)
    n_leads = len(leads)
    lead_to_idx = {h: i for i, h in enumerate(leads)}

    t2m_sum = np.zeros((12, n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float64)
    wind_sum = np.zeros((12, n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float64)
    counts = np.zeros((12, n_leads), dtype=np.int32)

    all_t2m_sum = np.zeros((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float64)
    all_wind_sum = np.zeros((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float64)
    all_counts = np.zeros((n_leads,), dtype=np.int32)

    seen_dates: list[date] = []

    for sample in samples:
        seen_dates.append(sample.init_date)
        for s_idx, lh in enumerate(sample.lead_hours):
            if lh not in lead_to_idx:
                continue
            l_idx = lead_to_idx[lh]
            # Month of valid time (init_date 00Z + lh)
            from datetime import timedelta

            valid_date = sample.init_date + timedelta(hours=lh)
            m_idx = valid_date.month - 1

            err_t = (sample.era5_t2m_c[s_idx] - sample.gfs_t2m_c[s_idx]).astype(np.float64)
            err_w = (sample.era5_wind_ms[s_idx] - sample.gfs_wind_ms[s_idx]).astype(np.float64)

            t2m_sum[m_idx, l_idx] += err_t
            wind_sum[m_idx, l_idx] += err_w
            counts[m_idx, l_idx] += 1

            all_t2m_sum[l_idx] += err_t
            all_wind_sum[l_idx] += err_w
            all_counts[l_idx] += 1

    if not seen_dates:
        raise ValueError("No training samples provided to fit climatological bias baseline")

    t2m_overall = np.zeros((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    wind_overall = np.zeros((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    for l_idx in range(n_leads):
        if all_counts[l_idx] > 0:
            t2m_overall[l_idx] = (all_t2m_sum[l_idx] / all_counts[l_idx]).astype(np.float32)
            wind_overall[l_idx] = (all_wind_sum[l_idx] / all_counts[l_idx]).astype(np.float32)

    t2m_monthly = np.zeros((12, n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    wind_monthly = np.zeros((12, n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    for m_idx in range(12):
        for l_idx in range(n_leads):
            c = int(counts[m_idx, l_idx])
            if c > 0:
                t2m_monthly[m_idx, l_idx] = (t2m_sum[m_idx, l_idx] / c).astype(np.float32)
                wind_monthly[m_idx, l_idx] = (wind_sum[m_idx, l_idx] / c).astype(np.float32)
            else:
                t2m_monthly[m_idx, l_idx] = t2m_overall[l_idx]
                wind_monthly[m_idx, l_idx] = wind_overall[l_idx]

    seen_dates.sort()
    return ClimatologicalBiasModel(
        lead_hours=leads,
        t2m_err_monthly=t2m_monthly,
        wind_err_monthly=wind_monthly,
        t2m_err_overall=t2m_overall,
        wind_err_overall=wind_overall,
        month_lead_counts=counts,
        train_start=seen_dates[0].isoformat(),
        train_end=seen_dates[-1].isoformat(),
        n_train_dates=len(seen_dates),
    )


def fit_and_save_climatological_bias(
    train_dates: list[date],
    *,
    data_dir: Path = GFS_ERA5_DIR,
    artifacts_dir: Path = ML_ARTIFACTS_DIR,
) -> ClimatologicalBiasModel:
    model = fit_climatological_bias_from_samples(iter_split_samples(train_dates, data_dir=data_dir))
    model.save(artifacts_dir)
    return model
