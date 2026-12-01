from __future__ import annotations

from datetime import datetime, timezone

import pytest

from pipeline.gfs import (
    generate_candidate_cycles,
    parse_gfs_idx,
    pick_latest_available_cycle,
    select_target_entries,
)


def test_generate_candidate_cycles_aligns_to_6h_utc() -> None:
    now = datetime(2026, 11, 30, 14, 42, 0, tzinfo=timezone.utc)
    cycles = generate_candidate_cycles(now, max_lookback_cycles=4)

    assert [c.run_iso for c in cycles] == [
        "2026-11-30T12:00:00Z",
        "2026-11-30T06:00:00Z",
        "2026-11-30T00:00:00Z",
        "2026-11-29T18:00:00Z",
    ]


def test_pick_latest_available_cycle_falls_back_when_newest_incomplete() -> None:
    now = datetime(2026, 11, 30, 13, 15, 0, tzinfo=timezone.utc)
    forecast_hours = [0, 3, 6, 12, 120]

    # 12Z has f000..f012 published, but f120 is not uploaded yet -> must fall back to 06Z!
    def mock_check(url: str) -> bool:
        if "/gfs.20261130/12/" in url:
            return not url.endswith(("f120", "f120.idx"))
        if "/gfs.20261130/06/" in url:
            return True
        return False

    chosen = pick_latest_available_cycle(
        base_url="https://noaa-gfs-bdp-pds.s3.amazonaws.com",
        forecast_hours=forecast_hours,
        now_utc=now,
        check_url_fn=mock_check,
    )

    assert chosen.run_iso == "2026-11-30T06:00:00Z"


def test_pick_latest_available_cycle_falls_back_across_day_boundary() -> None:
    now = datetime(2026, 11, 30, 2, 10, 0, tzinfo=timezone.utc)

    # 2026-11-30 00Z unavailable -> falls back to 2026-11-29 18Z
    def mock_check(url: str) -> bool:
        return "/gfs.20261129/18/" in url

    chosen = pick_latest_available_cycle(
        base_url="https://noaa-gfs-bdp-pds.s3.amazonaws.com",
        forecast_hours=[0, 6, 120],
        now_utc=now,
        check_url_fn=mock_check,
    )

    assert chosen.run_iso == "2026-11-29T18:00:00Z"


def test_pick_latest_available_cycle_raises_when_none_complete() -> None:
    now = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(RuntimeError, match="No complete GFS cycle"):
        pick_latest_available_cycle(
            base_url="https://noaa-gfs-bdp-pds.s3.amazonaws.com",
            forecast_hours=[0, 120],
            now_utc=now,
            max_lookback_cycles=3,
            check_url_fn=lambda _url: False,
        )


def test_parse_idx_prefers_instantaneous_over_averaged_fields() -> None:
    sample_idx = """\
1:0:d=2026113000:PRMSL:mean sea level:6 hour fcst:
581:123633964:d=2026113000:TMP:2 m above ground:6 hour fcst:
588:125530049:d=2026113000:UGRD:10 m above ground:6 hour fcst:
589:125810584:d=2026113000:VGRD:10 m above ground:6 hour fcst:
593:126458606:d=2026113000:PRATE:surface:6 hour fcst:
595:126832557:d=2026113000:PRATE:surface:0-6 hour ave fcst:
636:132567983:d=2026113000:TCDC:entire atmosphere:6 hour fcst:
637:132817183:d=2026113000:TCDC:entire atmosphere:0-6 hour ave fcst:
638:133000000:d=2026113000:HGT:surface:6 hour fcst:
"""
    entries = parse_gfs_idx(sample_idx)
    selected = select_target_entries(entries)

    assert selected["pressure"].start_byte == 0
    assert selected["pressure"].end_byte == 123633963
    assert selected["precip"].forecast_desc == "6 hour fcst"
    assert selected["precip"].start_byte == 126458606
    assert selected["precip"].end_byte == 126832556
    assert selected["clouds"].forecast_desc == "6 hour fcst"
    assert selected["clouds"].start_byte == 132567983
    assert selected["clouds"].end_byte == 132817182
