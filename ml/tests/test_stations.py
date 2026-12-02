from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from ml.config import BOX_HEIGHT, BOX_WIDTH
from ml.evaluate_stations import (
    StationCalibratedGfsBaseline,
    StationClimatologyBaseline,
    compute_basic_metrics,
    evaluate_decision_rule,
    paired_day_block_bootstrap_rmse,
)
from ml.stations_io import (
    adjust_temperature_for_elevation,
    assess_station_coastal_flag,
    bilinear_sample_box,
    bilinear_sample_global_1deg,
    classify_station_region,
    is_valid_quality_code,
    kelvin_to_celsius,
    knots_to_ms,
    match_nearest_within_window,
    parse_ghcnh_psv_text,
    parse_qc_value,
)


def test_qc_filters_and_unit_conversions():
    # Accepted quality codes: blank, 0, 1, 4, 5, 9
    for code in ("", "0", "1", "4", "5", "9"):
        assert is_valid_quality_code(code) is True
    # Rejected quality codes: 2 (suspect), 3 (erroneous), 6, 7, arbitrary alpha flags
    for code in ("2", "3", "6", "7", "A", "C", "X"):
        assert is_valid_quality_code(code) is False

    # Temperature plausibility (-10..50 C)
    assert parse_qc_value("24.5", "1", var="t2m") == (24.5, "ok")
    assert parse_qc_value("-10.0", "5", var="t2m") == (-10.0, "ok")
    assert parse_qc_value("50.0", "", var="t2m") == (50.0, "ok")
    assert parse_qc_value("-10.1", "1", var="t2m") == (None, "bounds")
    assert parse_qc_value("55.0", "1", var="t2m") == (None, "bounds")
    assert parse_qc_value("25.0", "2", var="t2m") == (None, "qc_flag")
    assert parse_qc_value("25.0", "3", var="t2m") == (None, "qc_flag")
    assert parse_qc_value("", "1", var="t2m") == (None, "missing")

    # Wind plausibility (0..60 m/s)
    assert parse_qc_value("0.0", "1", var="wind") == (0.0, "ok")
    assert parse_qc_value("12.4", "4", var="wind") == (12.4, "ok")
    assert parse_qc_value("-0.1", "1", var="wind") == (None, "bounds")
    assert parse_qc_value("65.0", "1", var="wind") == (None, "bounds")
    assert parse_qc_value("5.0", "6", var="wind") == (None, "qc_flag")

    # Unit conversion helpers
    assert kelvin_to_celsius(273.15) == pytest.approx(0.0, abs=1e-6)
    assert kelvin_to_celsius(300.15) == pytest.approx(27.0, abs=1e-6)
    assert knots_to_ms(10.0) == pytest.approx(5.14444, abs=1e-5)

    # PSV parser filters flagged/out-of-bounds values cleanly
    psv = (
        "STATION|Station_name|DATE|temperature|temperature_Quality_Code|wind_speed|wind_speed_Quality_Code\n"
        "VMI0000VVNB|NOIBAI|2025-07-01T00:00:00|28.0|1|3.1|1\n"
        "VMI0000VVNB|NOIBAI|2025-07-01T01:00:00|29.0|2|80.0|1\n"
        "VMI0000VVNB|NOIBAI|2025-07-01T02:00:00|60.0|1|4.0|3\n"
    )
    ts, t_vals, w_vals, stats = parse_ghcnh_psv_text(psv)
    assert stats["rows"] == 3
    assert stats["t_ok"] == 1 and stats["t_qc"] == 1 and stats["t_bounds"] == 1
    assert stats["w_ok"] == 1 and stats["w_qc"] == 1 and stats["w_bounds"] == 1
    assert len(ts) == 1
    assert t_vals[0] == pytest.approx(28.0)
    assert w_vals[0] == pytest.approx(3.1)


def test_nearest_time_matching_within_30_min_window():
    base = int(datetime(2025, 7, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
    # Obs at -25m, +10m, +31m (outside), +11h45m, +12h15m (tie at 12h -> earlier wins), +24h00m (NaN ignored)
    obs_ts = np.array(
        [
            base - 25 * 60,
            base + 10 * 60,
            base + 31 * 60,
            base + 12 * 3600 - 15 * 60,
            base + 12 * 3600 + 15 * 60,
            base + 24 * 3600,
        ],
        dtype=np.int64,
    )
    obs_vals = np.array([20.0, 21.5, 22.0, 30.0, 32.0, np.nan], dtype=np.float32)

    targets = np.array(
        [
            base,                 # nearest is +10m -> 21.5
            base + 3600,          # +31m is 29m away (within 30m!) -> 22.0
            base + 6 * 3600,      # nothing within 30m -> NaN
            base + 12 * 3600,     # exact tie (-15m vs +15m) -> earlier 30.0
            base + 24 * 3600,     # obs at 24h is NaN -> NaN
        ],
        dtype=np.int64,
    )
    matched = match_nearest_within_window(obs_ts, obs_vals, targets, window_sec=1800)
    assert matched[0] == pytest.approx(21.5)
    assert matched[1] == pytest.approx(22.0)
    assert np.isnan(matched[2])
    assert matched[3] == pytest.approx(30.0)
    assert np.isnan(matched[4])


def test_elevation_adjustment_and_coastal_classification():
    # Station higher than model terrain (e.g. Sa Pa 1581m vs model 1000m) -> cooler forecast
    t_adj = adjust_temperature_for_elevation(20.0, model_elev_m=1000.0, station_elev_m=1581.0, lapse_rate_k_per_km=6.5)
    assert t_adj == pytest.approx(20.0 - 0.0065 * 581.0, abs=1e-5)

    # Station lower than model terrain -> warmer forecast
    t_adj_valley = adjust_temperature_for_elevation(18.0, model_elev_m=500.0, station_elev_m=100.0)
    assert t_adj_valley == pytest.approx(18.0 + 0.0065 * 400.0, abs=1e-5)

    # Coastal / island flag: pure land cell block vs mixed ocean corner
    lsm = np.ones((BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    lsm[20, 30] = 0.0  # one sea cell
    frac_inland, coastal_inland = assess_station_coastal_flag(lsm, lat=21.25, lon=106.25)
    assert frac_inland == pytest.approx(1.0)
    assert coastal_inland is False

    # Point touching cell (20, 30) -> lat = 30 - 20*0.5 = 20.0, lon = 90 + 30*0.5 = 105.0
    frac_coast, coastal_coast = assess_station_coastal_flag(lsm, lat=19.8, lon=105.2)
    assert frac_coast < 1.0
    assert coastal_coast is True

    assert classify_station_region(21.2, True) == "vietnam_north"
    assert classify_station_region(16.0, True) == "vietnam_central"
    assert classify_station_region(10.8, True) == "vietnam_south"
    assert classify_station_region(13.7, False) == "rest_of_box"


def test_bilinear_sampling_box_and_global_edge_handling():
    # Linear plane f(lat, lon) = 2*lat + 0.5*lon -> bilinear interpolation must be EXACT!
    lats_g = np.linspace(30.0, 0.0, BOX_HEIGHT, dtype=np.float32)[:, None]
    lons_g = np.linspace(90.0, 130.0, BOX_WIDTH, dtype=np.float32)[None, :]
    plane = (2.0 * lats_g + 0.5 * lons_g).astype(np.float32)

    q_lats = [21.221, 0.0, 30.0, 15.0, -0.1, 30.1]
    q_lons = [105.807, 90.0, 130.0, 130.0, 105.0, 105.0]
    res = bilinear_sample_box(plane, q_lats, q_lons)

    # Interior and exact all-4-corner/edge points match linear plane exactly
    for i in range(4):
        expected = 2.0 * q_lats[i] + 0.5 * q_lons[i]
        assert res[i] == pytest.approx(expected, abs=1e-4)
    # Out-of-box coordinates must return NaN (never silently clamped)
    assert np.isnan(res[4])
    assert np.isnan(res[5])

    # 1-degree global bilinear interpolation including antimeridian wrap lon=179.5
    glats = np.linspace(90.0, -90.0, 181, dtype=np.float32)[:, None]
    glons = np.linspace(-180.0, 179.0, 360, dtype=np.float32)[None, :]
    gplane = (glats + 0.0 * glons).astype(np.float32)
    gres = bilinear_sample_global_1deg(gplane, [21.25, -15.75], [105.8, 179.5])
    assert gres[0] == pytest.approx(21.25, abs=1e-4)
    assert gres[1] == pytest.approx(-15.75, abs=1e-4)


def test_paired_day_block_bootstrap_and_decision_rule():
    rng = np.random.default_rng(7)
    n_days, n_st = 60, 15
    obs = rng.normal(25.0, 3.0, size=(n_days, n_st))
    # Ref has error std ~2.0, model has error std ~1.0 -> model clearly closer
    pred_ref = obs + rng.normal(0.0, 2.0, size=(n_days, n_st))
    pred_mod = obs + rng.normal(0.0, 1.0, size=(n_days, n_st))
    days = np.broadcast_to(np.arange(n_days)[:, None], (n_days, n_st))

    boot = paired_day_block_bootstrap_rmse(pred_mod, pred_ref, obs, days, n_resamples=1000, seed=42)
    assert boot["nDays"] == n_days
    assert boot["nSamples"] == n_days * n_st
    assert boot["diff"] < -0.5
    assert boot["ciHigh"] < 0.0
    assert boot["significant"] is True
    assert boot["significantlyBetter"] is True

    # Identical predictions -> diff == 0, not significant
    boot_same = paired_day_block_bootstrap_rmse(pred_ref, pred_ref, obs, days, n_resamples=500, seed=42)
    assert boot_same["diff"] == 0.0
    assert boot_same["significant"] is False
    assert boot_same["significantlyBetter"] is False

    # Decision rule requires BOTH box AND Vietnam to have ciHigh < 0
    assert evaluate_decision_rule(boot, boot)["passed"] is True
    assert evaluate_decision_rule(boot, boot_same)["passed"] is False
    assert evaluate_decision_rule(boot_same, boot)["passed"] is False

    m = compute_basic_metrics(pred_mod, obs)
    assert m["n"] == n_days * n_st
    assert m["corr"] is not None and m["corr"] > 0.9


def test_baselines_strictly_use_2022_to_2024_only_zero_test_leakage():
    """Mutating 2025-2026 observations must produce ZERO change in either 2022-2024 baseline."""
    # Construct daily 00Z obs across 2022..2026
    ts_list = []
    val_clean = []
    val_poisoned = []
    for yr in (2022, 2023, 2024, 2025, 2026):
        for dy in range(1, 20):
            dt = datetime(yr, 7, dy, 0, 0, 0, tzinfo=timezone.utc)
            ts_list.append(int(dt.timestamp()))
            val_clean.append(28.0)
            # Poison all 2025-2026 test observations by +100 C!
            val_poisoned.append(28.0 if yr <= 2024 else 128.0)

    ts_arr = np.asarray(ts_list, dtype=np.int64)
    v_clean = np.asarray(val_clean, dtype=np.float32)
    v_poison = np.asarray(val_poisoned, dtype=np.float32)

    c1 = StationClimatologyBaseline()
    c1.fit_station("TEST01", ts_arr, v_clean)
    c2 = StationClimatologyBaseline()
    c2.fit_station("TEST01", ts_arr, v_poison)

    assert c1.predict_one("TEST01", 7, 0) == pytest.approx(28.0)
    assert c2.predict_one("TEST01", 7, 0) == pytest.approx(28.0)

    # Station-calibrated GFS baseline trained strictly on 2022-2024 arrays
    months_tr = np.full(30, 7, dtype=np.int32)
    gfs_tr = np.full((30, 1), 30.0, dtype=np.float32)
    obs_tr = np.full((30, 1), 28.0, dtype=np.float32)  # GFS warm bias = +2.0 C
    cal = StationCalibratedGfsBaseline(non_negative=False)
    cal.fit(["TEST01"], months_tr, gfs_tr, obs_tr)
    assert cal.predict("TEST01", 7, 31.5) == pytest.approx(29.5)

    # Wind calibration clips negative output to 0.0
    cal_w = StationCalibratedGfsBaseline(non_negative=True)
    cal_w.fit(["TEST01"], months_tr, np.full((30, 1), 5.0, dtype=np.float32), np.full((30, 1), 1.0, dtype=np.float32))
    assert cal_w.predict("TEST01", 7, 2.0) == pytest.approx(0.0)


def test_diurnal_validity_and_lead_coverage_weights():
    from ml.features import diurnal_validity_weight, lead_coverage_weight

    # Validated 00Z / 12Z valid hours keep full 1.0 weight (zero change on M5/M6 test set)
    assert diurnal_validity_weight(datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc)) == pytest.approx(1.0)
    assert diurnal_validity_weight(datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)) == pytest.approx(1.0)
    # Unvalidated 06Z / 18Z diurnal hours revert cleanly to 0.0 (unmodified raw GFS)
    assert diurnal_validity_weight(datetime(2026, 11, 15, 6, 0, tzinfo=timezone.utc)) == 0.0
    assert diurnal_validity_weight(datetime(2026, 11, 15, 18, 0, tzinfo=timezone.utc)) == 0.0
    # Intermediate 3-hourly playback frames transition smoothly at 0.5
    for h in (3, 9, 15, 21):
        assert diurnal_validity_weight(datetime(2026, 11, 15, h, 0, tzinfo=timezone.utc)) == pytest.approx(0.5, abs=1e-6)

    # Lead coverage: 0 at analysis, linear ramp 0..12h, 1.0 on [12, 120], decays to 0 by 144h
    assert lead_coverage_weight(0) == 0.0
    assert lead_coverage_weight(6) == pytest.approx(0.5)
    for lh in (12, 24, 48, 72, 96, 120):
        assert lead_coverage_weight(lh) == 1.0
    assert 0.0 < lead_coverage_weight(132) < 1.0
    assert lead_coverage_weight(144) == 0.0


def test_bundled_station_report_includes_paired_ifs_and_aifs_cis():
    import json
    from ml.evaluate_stations import DEFAULT_BUNDLED_STATION_REPORT_PATH

    if not DEFAULT_BUNDLED_STATION_REPORT_PATH.is_file():
        pytest.skip("Bundled station_evaluation.json not present")

    doc = json.loads(DEFAULT_BUNDLED_STATION_REPORT_PATH.read_text(encoding="utf-8"))
    assert "not independent of surface observations" in doc["representativenessNote"].lower()
    assert "not be used for storm hazard communication" in doc.get("windHazardNote", "").lower()
    assert "per-station bias subtraction" in doc.get("stationBiasNote", "").lower()

    for var in ("t2m", "wind"):
        for dom in ("vietnam", "box"):
            b = doc["variables"][var]["bootstrapByDomain"][dom]
            for ref_key in ("vsRawGfs", "vsStationCalGfs", "vsIfs", "vsAifs"):
                ci = b[ref_key]["gfs_ml"]
                assert ci["nDays"] == 125
                assert ci["diff"] is not None
                assert ci["ciLow"] <= ci["diff"] <= ci["ciHigh"]
