from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from pipeline.cyclone_tracker import (
    GRID_0P25_H,
    GRID_0P25_W,
    find_closed_mslp_minimum,
    haversine_km,
    track_vortex_sequence,
)
from pipeline.cyclone_verify import (
    ObservedTrackFix,
    compute_track_errors,
    parse_ibtracs_csv,
)


def _synthetic_mslp_0p25(
    center_lat: float | None,
    center_lon: float | None,
    depth_hpa: float = 38.0,
    radius_deg: float = 1.8,
) -> np.ndarray:
    """Creates a clean 0.25° global MSLP grid (hPa) with a Gaussian tropical cyclone vortex."""
    lats = np.linspace(90.0, -90.0, GRID_0P25_H, dtype=np.float32)[:, None]
    lons = np.arange(-180.0, 180.0, 0.25, dtype=np.float32)[None, :]
    field = np.full((GRID_0P25_H, GRID_0P25_W), 1013.0, dtype=np.float32)

    if center_lat is not None and center_lon is not None and depth_hpa > 0.0:
        dlat = lats - np.float32(center_lat)
        dlon = ((lons - np.float32(center_lon) + 180.0) % 360.0) - 180.0
        dist_sq = dlat * dlat + (dlon * np.cos(np.deg2rad(center_lat))) ** 2
        field -= np.float32(depth_hpa) * np.exp(-dist_sq / np.float32(2.0 * radius_deg * radius_deg))

    return field


def test_find_closed_mslp_minimum_accuracy_and_antimeridian() -> None:
    # Standard West Pacific typhoon at 16.35N, 128.60E
    mslp = _synthetic_mslp_0p25(16.35, 128.60, depth_hpa=42.0)
    fix = find_closed_mslp_minimum(mslp, seed_lat=15.8, seed_lon=129.2)
    assert fix is not None
    assert haversine_km(fix.lat, fix.lon, 16.35, 128.60) < 15.0
    assert abs(fix.mslp_hpa - (1013.0 - 42.0)) < 1.0

    # Antimeridian crossing at -179.65 (179.65W) seeded from +179.5E
    mslp_am = _synthetic_mslp_0p25(14.0, -179.65, depth_hpa=35.0)
    fix_am = find_closed_mslp_minimum(mslp_am, seed_lat=14.2, seed_lon=179.5)
    assert fix_am is not None
    assert haversine_km(fix_am.lat, fix_am.lon, 14.0, -179.65) < 15.0

    # Flat / weak pressure field must be rejected
    flat = _synthetic_mslp_0p25(None, None)
    assert find_closed_mslp_minimum(flat, seed_lat=15.0, seed_lon=125.0) is None


def test_track_vortex_sequence_moves_and_records_lost_lead() -> None:
    # Cyclone moves northwest from (14N, 130E) for leads 0..24h, then dissipates at 30h
    true_positions = {
        0: (14.0, 130.0, 40.0),
        6: (14.8, 128.8, 42.0),
        12: (15.6, 127.6, 44.0),
        18: (16.5, 126.4, 36.0),
        24: (17.4, 125.2, 24.0),
        30: (None, None, 0.0),
        36: (None, None, 0.0),
    }
    fields = {lh: _synthetic_mslp_0p25(lat, lon, depth) for lh, (lat, lon, depth) in true_positions.items()}

    result = track_vortex_sequence(fields, seed_lat=13.8, seed_lon=130.3, lead_hours=sorted(fields.keys()))
    assert len(result.points) == 5
    assert result.lost_at_lead_h == 30
    for pt in result.points:
        tlat, tlon, _ = true_positions[pt.lead_h]
        assert tlat is not None and tlon is not None
        assert haversine_km(pt.lat, pt.lon, tlat, tlon) < 20.0


def test_ibtracs_csv_parse_and_track_error_verification() -> None:
    sample_csv = (
        "SID,SEASON,NUMBER,BASIN,SUBBASIN,NAME,ISO_TIME,NATURE,LAT,LON,WMO_WIND,WMO_PRES\n"
        " ,Year, , , , , , ,degrees_north,degrees_east,kts,mb\n"
        "2026330N14130,2026,99,WP,MM,TESTSTORM,2026-11-29 00:00:00,TS,14.0,130.0,65,980\n"
        "2026330N14130,2026,99,WP,MM,TESTSTORM,2026-11-29 06:00:00,TS,15.0,129.0,70,975\n"
    )
    parsed = parse_ibtracs_csv(sample_csv)
    assert "2026330N14130" in parsed
    assert len(parsed["2026330N14130"]) == 2
    assert parsed["2026330N14130"][0].truth_level == "final"

    init_dt = datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc)
    forecasts = [
        {
            "eventId": "gdacs:TC-99",
            "model": "ifs",
            "runId": "2026-11-29T00-00-00Z",
            "initTime": init_dt,
            "points": [
                {"leadH": 0, "lat": 14.0, "lon": 130.0, "mslpHpa": 980.0},
                {"leadH": 6, "lat": 16.0, "lon": 129.0, "mslpHpa": 976.0},  # 1 degree north = ~111.2 km
            ],
        }
    ]
    observed = {
        "gdacs:TC-99": [
            ObservedTrackFix(init_dt, 14.0, 130.0, "gdacs", "provisional"),
            ObservedTrackFix(init_dt + timedelta(hours=6), 15.0, 129.0, "gdacs", "provisional"),
        ]
    }
    agg, per_fc = compute_track_errors(
        forecasts,
        observed,
        truth_level="provisional",
        truth_source="GDACS observed track (provisional)",
    )
    by_lead = {d["leadHour"]: d for d in agg}
    assert by_lead[0]["meanErrorKm"] == 0.0
    assert 108.0 <= by_lead[6]["meanErrorKm"] <= 114.0
    assert by_lead[6]["truthLevel"] == "provisional"
    assert by_lead[6]["nStorms"] == 1
    assert abs(per_fc[("gdacs:TC-99", "ifs", "2026-11-29T00-00-00Z")][6] - by_lead[6]["meanErrorKm"]) < 0.2
