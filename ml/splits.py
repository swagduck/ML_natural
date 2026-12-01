from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Literal

from .config import (
    DEFAULT_END_DATE,
    DEFAULT_INIT_STRIDE_DAYS,
    DEFAULT_START_DATE,
    SPLIT_GAP_DAYS,
)

SplitName = Literal["train", "val", "test"]


@dataclass(frozen=True)
class TimeSplitSpec:
    """
    Time-ordered train / validation / test split with mandatory gap days between splits
    to prevent autocorrelation and 120-hour forecast-window leakage.
    """

    train_start: date = DEFAULT_START_DATE
    train_end: date = date(2024, 12, 26)  # 5-day gap (Dec 27..31) before 2025-01-01
    val_start: date = date(2025, 1, 1)
    val_end: date = date(2025, 6, 25)  # 5-day gap (Jun 26..30) before 2025-07-01
    test_start: date = date(2025, 7, 1)
    test_end: date = DEFAULT_END_DATE
    gap_days: int = SPLIT_GAP_DAYS

    def validate(self) -> None:
        if self.train_start > self.train_end:
            raise ValueError("train_start must be <= train_end")
        if self.val_start > self.val_end:
            raise ValueError("val_start must be <= val_end")
        if self.test_start > self.test_end:
            raise ValueError("test_start must be <= test_end")

        gap_tv = (self.val_start - self.train_end).days - 1
        gap_vt = (self.test_start - self.val_end).days - 1
        if gap_tv < self.gap_days:
            raise ValueError(
                f"Gap between train_end ({self.train_end}) and val_start ({self.val_start}) "
                f"is {gap_tv} days, required >= {self.gap_days} days"
            )
        if gap_vt < self.gap_days:
            raise ValueError(
                f"Gap between val_end ({self.val_end}) and test_start ({self.test_start}) "
                f"is {gap_vt} days, required >= {self.gap_days} days"
            )

    def classify_date(self, init_date: date) -> SplitName | None:
        """Returns 'train', 'val', 'test', or None if the date lies in a gap or outside range."""
        if self.train_start <= init_date <= self.train_end:
            return "train"
        if self.val_start <= init_date <= self.val_end:
            return "val"
        if self.test_start <= init_date <= self.test_end:
            return "test"
        return None


DEFAULT_SPLIT_SPEC = TimeSplitSpec()
DEFAULT_SPLIT_SPEC.validate()


def generate_split_dates(
    spec: TimeSplitSpec = DEFAULT_SPLIT_SPEC,
    *,
    stride_days: int = DEFAULT_INIT_STRIDE_DAYS,
) -> dict[SplitName, list[date]]:
    """Generates sorted init dates for train, val, and test respecting gaps and stride."""
    spec.validate()
    if stride_days < 1:
        raise ValueError("stride_days must be >= 1")

    def _range(d0: date, d1: date) -> list[date]:
        out: list[date] = []
        cur = d0
        while cur <= d1:
            out.append(cur)
            cur += timedelta(days=stride_days)
        return out

    return {
        "train": _range(spec.train_start, spec.train_end),
        "val": _range(spec.val_start, spec.val_end),
        "test": _range(spec.test_start, spec.test_end),
    }


def partition_dates_by_split(
    dates: Iterable[date],
    spec: TimeSplitSpec = DEFAULT_SPLIT_SPEC,
) -> dict[SplitName, list[date]]:
    """Partitions arbitrary available dates into strictly disjoint time splits, dropping gap dates."""
    spec.validate()
    out: dict[SplitName, list[date]] = {"train": [], "val": [], "test": []}
    for d in sorted(set(dates)):
        s = spec.classify_date(d)
        if s is not None:
            out[s].append(d)
    return out


def verify_no_split_leakage(
    train_dates: Iterable[date],
    val_dates: Iterable[date],
    test_dates: Iterable[date],
    *,
    min_gap_days: int = SPLIT_GAP_DAYS,
    max_lead_hours: int = 120,
) -> None:
    """
    Asserts strict temporal separation:
      - max(train) + min_gap_days < min(val)
      - max(val) + min_gap_days < min(test)
      - No valid time (init + lead) from an earlier split reaches into the next split's init dates.
    """
    tr = sorted(set(train_dates))
    va = sorted(set(val_dates))
    te = sorted(set(test_dates))

    if tr and va:
        gap = (va[0] - tr[-1]).days - 1
        if gap < min_gap_days:
            raise AssertionError(f"Train->Val gap violation: {gap} < {min_gap_days} days")
        max_lead_days = max_lead_hours // 24
        if tr[-1] + timedelta(days=max_lead_days) >= va[0]:
            raise AssertionError("Train max valid date reaches into Val init dates")

    if va and te:
        gap = (te[0] - va[-1]).days - 1
        if gap < min_gap_days:
            raise AssertionError(f"Val->Test gap violation: {gap} < {min_gap_days} days")
        max_lead_days = max_lead_hours // 24
        if va[-1] + timedelta(days=max_lead_days) >= te[0]:
            raise AssertionError("Val max valid date reaches into Test init dates")
