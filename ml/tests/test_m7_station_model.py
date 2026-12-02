from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pytest

from ml.config import BOX_HEIGHT, BOX_WIDTH, box_lats_deg, box_lons_deg
from ml.station_v2_features import (
    M7_CORE_FEATURE_NAMES,
    IdwSpatialTransferBaseline,
    StationMonthHourBaseline,
    assert_no_station_specific_features,
    assign_spatial_blocks,
    build_m7_grid_feature_cube,
    build_spatial_fold_split,
    combine_dual_bootstrap_ci,
    compute_distance_to_coast_km,
    compute_land_mask_weight,
    compute_station_t2m_target,
    compute_station_wind_target,
    compute_support_radius_weight,
    haversine_km_matrix,
    local_solar_hour,
    local_solar_hour_bucket,
    paired_block_bootstrap_rmse_diff,
)
from ml.stations_io import adjust_temperature_for_elevation, match_nearest_within_window


def test_local_solar_time_and_buckets_across_seasia_longitudes():
    # 00:00 UTC at 105E (Vietnam) -> 07:00 LST (bucket 1: 06-12)
    vt0 = datetime(2025, 7, 1, 0, 0, tzinfo=timezone.utc)
    assert local_solar_hour(vt0, 105.0) == pytest.approx(7.0, abs=1e-5)
    # 06:00 UTC at 105E -> 13:00 LST (afternoon heat, bucket 2: 12-18)
    vt6 = datetime(2025, 7, 1, 6, 0, tzinfo=timezone.utc)
    assert local_solar_hour(vt6, 105.0) == pytest.approx(13.0, abs=1e-5)
    # 18:00 UTC at 120E (Philippines) -> (18 + 8) mod 24 = 02:00 LST (bucket 0: 00-06)
    vt18 = datetime(2025, 7, 1, 18, 0, tzinfo=timezone.utc)
    assert local_solar_hour(vt18, 120.0) == pytest.approx(2.0, abs=1e-5)

    # Vectorized epoch seconds check
    ts = np.asarray([int(vt0.timestamp()), int(vt6.timestamp()), int(vt18.timestamp())], dtype=np.int64)
    lons = np.asarray([105.0, 105.0, 120.0], dtype=np.float32)
    lst = local_solar_hour(ts, lons)
    np.testing.assert_allclose(lst, [7.0, 13.0, 2.0], atol=1e-4)
    np.testing.assert_array_equal(local_solar_hour_bucket(lst), [1, 2, 0])


def test_target_elevation_adjustment_and_train_serve_consistency():
    # Station is 1000 m higher than the 0.5-deg grid cell (e.g., Dalat / Sapa):
    # Hydrostatic lapse rate 6.5 K/km expects station to be 6.5 C colder than cell.
    # Suppose true grid-cell bias is +1.5 C (true cell T = 26.5 C, GFS cell T = 25.0 C),
    # so at station elevation true T = 26.5 - 6.5 = 20.0 C.
    gfs_cell = 25.0
    cell_elev = 200.0
    station_elev = 1200.0
    obs_station = 20.0

    # Training target removes deterministic lapse rate and recovers exact +1.5 C cell bias
    target = float(compute_station_t2m_target(obs_station, gfs_cell, station_elev, cell_elev))
    assert target == pytest.approx(1.5, abs=1e-5)

    # At map-serving time: add predicted correction directly to plain grid-cell GFS (NO elev adjustment)
    served_cell_t = gfs_cell + target
    assert served_cell_t == pytest.approx(26.5, abs=1e-5)

    # When that served map cell is later elevation-adjusted to the station elevation,
    # it matches the observed station temperature identically!
    re_evaluated_at_station = float(adjust_temperature_for_elevation(served_cell_t, cell_elev, station_elev))
    assert re_evaluated_at_station == pytest.approx(obs_station, abs=1e-5)

    # Wind target has zero elevation adjustment: obs - gfs
    assert float(compute_station_wind_target(3.2, 5.0)) == pytest.approx(-1.8, abs=1e-5)


def test_grid_feature_cube_exists_everywhere_and_rejects_station_specific_features():
    assert_no_station_specific_features(M7_CORE_FEATURE_NAMES)
    for bad in ("station_id", "station_elev_m", "elev_diff_m", "station_climatology", "era5_t2m"):
        with pytest.raises(ValueError, match="Forbidden"):
            assert_no_station_specific_features(list(M7_CORE_FEATURE_NAMES) + [bad])

    lsm = np.zeros((BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    lsm[10:40, 20:60] = 1.0
    dcoast = compute_distance_to_coast_km(lsm)
    assert dcoast.shape == (BOX_HEIGHT, BOX_WIDTH)
    assert float(np.max(dcoast[lsm < 0.5])) == 0.0
    # Interior of the land block must be strictly farther from coast than its edge
    assert float(dcoast[25, 40]) > float(dcoast[10, 20]) > 0.0

    rng = np.random.default_rng(7)
    cube, names = build_m7_grid_feature_cube(
        gfs_t2m_c=rng.normal(26.0, 2.0, (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32),
        gfs_u10=rng.normal(1.0, 2.0, (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32),
        gfs_v10=rng.normal(-1.0, 2.0, (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32),
        gfs_mslp_hpa=rng.normal(1010.0, 3.0, (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32),
        lead_hour=24,
        valid_time_utc=datetime(2025, 7, 15, 6, 0, tzinfo=timezone.utc),
        elevation_m=np.full((BOX_HEIGHT, BOX_WIDTH), 150.0, dtype=np.float32),
        land_sea_mask=lsm,
        dist_to_coast_km=dcoast,
    )
    assert names == M7_CORE_FEATURE_NAMES
    assert cube.shape == (len(M7_CORE_FEATURE_NAMES), BOX_HEIGHT, BOX_WIDTH)
    assert np.all(np.isfinite(cube))
    # Verify sin_lst / cos_lst vary horizontally across longitude!
    sin_lst_idx = names.index("sin_lst")
    assert not np.allclose(cube[sin_lst_idx, 0, 0], cube[sin_lst_idx, 0, -1])


def test_spatial_block_clustering_and_100km_buffer_enforcement():
    rng = np.random.default_rng(123)
    # 100 synthetic stations across SE Asia box
    lats = rng.uniform(2.0, 28.0, size=100)
    lons = rng.uniform(92.0, 128.0, size=100)
    blocks = assign_spatial_blocks(lats, lons, n_blocks=5, seed=42)
    assert blocks.shape == (100,)
    assert set(blocks.tolist()) == {0, 1, 2, 3, 4}

    # Determinism check
    blocks2 = assign_spatial_blocks(lats, lons, n_blocks=5, seed=42)
    np.testing.assert_array_equal(blocks, blocks2)

    # Every fold must strictly exclude ALL training stations within 100 km of ANY held-out station
    dmat = haversine_km_matrix(lats, lons, lats, lons)
    for b in range(5):
        split = build_spatial_fold_split(lats, lons, blocks, b, buffer_km=100.0)
        assert not np.any(split.train_mask & split.test_mask)
        assert not np.any(split.train_mask & split.buffered_out_mask)
        assert not np.any(split.test_mask & split.buffered_out_mask)
        assert np.all(split.train_mask | split.test_mask | split.buffered_out_mask)

        tr_idx = np.where(split.train_mask)[0]
        te_idx = np.where(split.test_mask)[0]
        if len(tr_idx) > 0 and len(te_idx) > 0:
            min_d = float(np.min(dmat[np.ix_(tr_idx, te_idx)]))
            assert min_d >= 100.0 - 1e-3
            assert split.min_train_to_test_km == pytest.approx(min_d, abs=1e-2)

        buf_idx = np.where(split.buffered_out_mask)[0]
        for bi in buf_idx:
            assert float(np.min(dmat[bi, te_idx])) < 100.0


def test_station_month_hour_and_idw_spatial_transfer_baselines():
    # Two training stations at (10, 100) with bias +2.0 and (20, 100) with bias -2.0
    train_sids = np.asarray([0, 1], dtype=np.int32)
    train_lats = np.asarray([10.0, 20.0])
    train_lons = np.asarray([100.0, 100.0])

    # 10 samples each in month 7, bucket 2
    s_st = np.asarray([0] * 10 + [1] * 10, dtype=np.int32)
    s_mo = np.full(20, 7, dtype=np.int16)
    s_bk = np.full(20, 2, dtype=np.int8)
    s_y = np.asarray([2.0] * 10 + [-2.0] * 10, dtype=np.float32)

    s1 = StationMonthHourBaseline(min_bucket_count=5).fit(s_st, s_mo, s_bk, s_y)
    preds_s1 = s1.predict(np.asarray([0, 1]), np.asarray([7, 7]), np.asarray([2, 2]))
    np.testing.assert_allclose(preds_s1, [2.0, -2.0], atol=1e-5)

    # Unseen midpoint station (15, 100) should get ~0.0; station at (11, 100) should be strongly positive
    idw = IdwSpatialTransferBaseline(k_nearest=5, power=1.0, min_bucket_count=5).fit(
        train_station_ids=train_sids,
        train_station_lats=train_lats,
        train_station_lons=train_lons,
        sample_station_idx=s_st,
        sample_month=s_mo,
        sample_lh_bucket=s_bk,
        sample_target=s_y,
    )
    preds_s2 = idw.predict_for_stations(
        eval_station_ids=np.asarray([10, 11], dtype=np.int32),
        eval_station_lats=np.asarray([15.0, 11.0]),
        eval_station_lons=np.asarray([100.0, 100.0]),
        sample_station_idx=np.asarray([10, 11], dtype=np.int32),
        sample_month=np.asarray([7, 7], dtype=np.int16),
        sample_lh_bucket=np.asarray([2, 2], dtype=np.int8),
    )
    assert abs(float(preds_s2[0])) < 0.05
    # Distance to (10,100) is 1 deg, to (20,100) is 9 deg -> weight 0.9*(+2) + 0.1*(-2) = +1.6
    assert float(preds_s2[1]) == pytest.approx(1.6, abs=0.05)


def test_land_mask_support_radius_and_dual_bootstrap():
    lsm = np.asarray([0.0, 0.2, 0.35, 0.5, 1.0], dtype=np.float32)
    lw = compute_land_mask_weight(lsm, low=0.2, high=0.5)
    assert float(lw[0]) == 0.0
    assert float(lw[1]) == 0.0
    assert 0.45 < float(lw[2]) < 0.55
    assert float(lw[3]) == 1.0
    assert float(lw[4]) == 1.0

    # Support radius weight around a single station at (15N, 105E)
    sw = compute_support_radius_weight(
        box_lats_deg(),
        box_lons_deg(),
        train_lats=[15.0],
        train_lons=[105.0],
        inner_km=150.0,
        outer_km=350.0,
    )
    assert sw.shape == (BOX_HEIGHT, BOX_WIDTH)
    # Center cell (15N -> row 30, 105E -> col 30) must have weight 1.0; far corner (0N, 130E) must be 0.0
    assert float(sw[30, 30]) == 1.0
    assert float(sw[60, 80]) == 0.0

    # Dual bootstrap takes wider CI
    rng = np.random.default_rng(99)
    n = 400
    days = np.repeat(np.arange(40), 10)
    sp_blocks = np.tile(np.arange(5), 80)
    err_ref = rng.normal(0.0, 2.0, size=n)
    err_mod = err_ref * 0.75  # clearly lower RMSE
    day_ci = paired_block_bootstrap_rmse_diff(err_mod, err_ref, days, n_boot=500, seed=1)
    sp_ci = paired_block_bootstrap_rmse_diff(err_mod, err_ref, sp_blocks, n_boot=500, seed=2)
    comb = combine_dual_bootstrap_ci(day_ci, sp_ci)
    assert comb["ci95Low"] <= min(day_ci["ci95Low"], sp_ci["ci95Low"]) + 1e-9
    assert comb["ci95High"] >= max(day_ci["ci95High"], sp_ci["ci95High"]) - 1e-9
    assert comb["excludesZeroBelow"] is True


def test_nearest_time_matching_within_30min_reused():
    t0 = 1_750_000_000
    obs_ts = np.asarray([t0 - 1801, t0 - 1200, t0 + 1800, t0 + 1801], dtype=np.int64)
    obs_val = np.asarray([10.0, 22.5, 24.0, 30.0], dtype=np.float32)
    targets = np.asarray([t0, t0 + 3600, t0 + 10000], dtype=np.int64)
    matched = match_nearest_within_window(obs_ts, obs_val, targets, window_sec=1800)
    # Nearest to t0 within +-1800s is t0 - 1200 (22.5); nearest to t0+3600 is t0+1801 (1799s away -> 30.0)
    assert float(matched[0]) == pytest.approx(22.5, abs=1e-5)
    assert float(matched[1]) == pytest.approx(30.0, abs=1e-5)
    assert np.isnan(matched[2])


def test_gfs_ml2_graceful_degradation_when_weights_missing(tmp_path):
    from pipeline.config import load_pipeline_config
    from pipeline.models.gfs_ml2 import run_gfs_ml2_pipeline

    cfg = load_pipeline_config(
        output_dir=tmp_path / "weather",
        archive_dir=tmp_path / "archive",
        models=["gfs", "gfs_ml2"],
        require_db=False,
    )
    res = run_gfs_ml2_pipeline(
        cfg,
        skip_db=True,
        models_dir=tmp_path / "missing_models",
        static_path=tmp_path / "missing_static.npz",
    )
    assert res["model"] == "gfs_ml2"
    assert res["status"] == "disabled"
    assert "reason" in res and len(res["reason"]) > 0


def test_bundled_m7_evaluation_report_and_model_card_integrity():
    import json
    from pathlib import Path

    models_dir = Path(__file__).resolve().parents[1] / "models"
    eval_p = models_dir / "station_m7_evaluation.json"
    card_p = models_dir / "m7_model_card.json"
    assert eval_p.is_file(), "Missing ml/models/station_m7_evaluation.json"
    assert card_p.is_file(), "Missing ml/models/m7_model_card.json"

    ev = json.loads(eval_p.read_text(encoding="utf-8"))
    card = json.loads(card_p.read_text(encoding="utf-8"))

    assert ev["gateSummary"]["t2mDecision"] == "INTEGRATE"
    assert ev["gateSummary"]["windDecision"] == "DO_NOT_INTEGRATE"
    assert card["passedVariables"] == ["t2m"]

    t2m_model = models_dir / "lgbm_m7_t2m.txt"
    assert t2m_model.is_file()
    assert t2m_model.stat().st_size <= 5 * 1024 * 1024  # <= 5 MB repo limit
    assert not (models_dir / "lgbm_m7_wind.txt").exists()

    # Verify S1/S2 CIs, common-sample IFS/AIFS, diagnostics, and 30d op check exist
    for var in ("t2m", "wind"):
        v = ev["variables"][var]
        assert "m7_minus_raw_gfs" in v["s2"]["box"]["pairedBootstrapCIs"]
        assert "m7_minus_gfs_ml_v1" in v["s2"]["box"]["pairedBootstrapCIs"]
        assert "m7_minus_idw_spatial" in v["s2"]["box"]["pairedBootstrapCIs"]
        assert "ifs" in v["s2"]["box"]["commonSample00Z"]
        assert "aifs" in v["s2"]["box"]["commonSample00Z"]
        assert len(v["diagnostics"]["byLocalSolarHour3h"]) == 8
        assert len(v["diagnostics"]["byDistanceToNearestTrainKm"]) >= 4
        assert v["operational30dCheck"]["available"] is True

    # Verify exploratory stratified S2 T2m analysis block is populated and labeled exploratory
    strat = ev.get("exploratoryStratifiedT2m")
    assert isinstance(strat, dict)
    assert strat["exploratory"] is True
    assert strat["v1DomainVerdict"]["v2BeatsV1InsideV1Domain"] is False
    assert set(strat["byV1Activity"].keys()) == {"v1_fully_active", "v1_partly_or_fully_off"}
    assert set(strat["byCycleUtc"].keys()) == {"00Z", "06Z", "12Z", "18Z"}
    assert set(strat["byValidHourUtc"].keys()) == {"00Z", "03Z", "06Z", "09Z", "12Z", "15Z", "18Z", "21Z"}
    assert strat["byV1Activity"]["v1_fully_active"]["box"]["commonSampleIfsAifs"]["nPairs"] > 0


def test_gfs_ml2_inference_land_only_support_radius_and_wind_passthrough():
    pytest.importorskip("lightgbm")
    from ml.config import GLOBAL_COL_END, GLOBAL_COL_START, GLOBAL_ROW_END, GLOBAL_ROW_START
    from ml.inference_v2 import StationV2BiasCorrector

    corr = StationV2BiasCorrector()
    assert corr.passed_vars == {"t2m"}

    rng = np.random.default_rng(77)
    temp_k = np.full((361, 720), 300.0, dtype=np.float32) + rng.normal(0, 1.0, (361, 720)).astype(np.float32)
    u10 = rng.normal(1.5, 1.0, (361, 720)).astype(np.float32)
    v10 = rng.normal(-1.0, 1.0, (361, 720)).astype(np.float32)
    pres = np.full((361, 720), 101100.0, dtype=np.float32)
    rh2m = np.full((361, 720), 78.0, dtype=np.float32)

    # Evaluate at 06Z (afternoon 13:00 ICT — where v1 is switched off, v2 must be active!)
    out = corr.apply_to_global_gfs(
        temp_k=temp_k,
        u10=u10,
        v10=v10,
        pressure_pa=pres,
        lead_hour=18,
        valid_time_utc=datetime(2025, 7, 15, 6, 0, tzinfo=timezone.utc),
        rh2m_pct=rh2m,
    )
    # Wind failed gate -> must be bit-for-bit identical everywhere
    np.testing.assert_array_equal(out["u10"], u10)
    np.testing.assert_array_equal(out["v10"], v10)

    # Outside regional box -> bit-for-bit identical
    diff_t = out["temp_k"] - temp_k
    outside = np.ones((361, 720), dtype=bool)
    outside[GLOBAL_ROW_START:GLOBAL_ROW_END, GLOBAL_COL_START:GLOBAL_COL_END] = False
    assert float(np.max(np.abs(diff_t[outside]))) == 0.0

    # Inside regional box: ocean pixels (land_fraction <= 0.2) -> strictly 0.0 delta!
    box_diff = diff_t[GLOBAL_ROW_START:GLOBAL_ROW_END, GLOBAL_COL_START:GLOBAL_COL_END]
    ocean_mask = corr.lsm <= 0.2
    assert float(np.max(np.abs(box_diff[ocean_mask]))) == 0.0

    # Inside inland Vietnam/Indochina at 06Z (13:00 ICT) -> non-zero active correction!
    inland_core = (corr.lsm >= 0.8) & (corr.support_weights["t2m"] >= 0.9) & (corr.feather_mask >= 0.9)
    assert float(np.max(np.abs(box_diff[inland_core]))) > 0.1


def test_gfs_ml2_rh2m_fetcher_passes_http_method_and_caches(tmp_path, monkeypatch):
    from pipeline.models import gfs_ml2 as mod

    seen_calls: list[tuple[str, str]] = []

    class _FakeResp:
        def __init__(self, status_code: int, text: str = "", content: bytes = b""):
            self.status_code = status_code
            self.text = text
            self.content = content

    def _fake_request(session, method, url, **kwargs):
        seen_calls.append((method, url))
        if url.endswith(".idx"):
            return _FakeResp(200, text="1:0:d=2026120100:RH:2 m above ground:anl:\n2:200:d=2026120100:TMP:2 m above ground:anl:\n")
        return _FakeResp(206, content=b"fake-grib")

    def _fake_decode(raw_bytes):
        lats = np.linspace(90.0, -90.0, 361, dtype=np.float32)
        lons = np.linspace(0.0, 359.5, 720, dtype=np.float32)
        return np.full((361, 720), 68.5, dtype=np.float32), lats, lons

    monkeypatch.setattr(mod, "request_with_retry", _fake_request)
    monkeypatch.setattr(mod, "decode_grib2_with_coords", _fake_decode)

    box = mod._fetch_or_load_rh2m_box(
        gfs_dir=tmp_path,
        run_dt=datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
        forecast_hour=0,
        gfs_base_url="https://example.invalid",
        session=object(),  # type: ignore[arg-type]
        allow_network=True,
    )
    assert box is not None
    assert box.shape == (61, 81)
    assert float(np.mean(box)) == pytest.approx(68.5, abs=0.2)
    assert len(seen_calls) == 2
    assert seen_calls[0][0] == "GET" and seen_calls[0][1].endswith(".idx")
    assert seen_calls[1][0] == "GET" and not seen_calls[1][1].endswith(".idx")

    # Second call hits local cache without any HTTP calls
    seen_calls.clear()
    box_cached = mod._fetch_or_load_rh2m_box(
        gfs_dir=tmp_path,
        run_dt=datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
        forecast_hour=0,
        gfs_base_url="https://example.invalid",
        session=object(),  # type: ignore[arg-type]
        allow_network=False,
    )
    assert box_cached is not None
    assert len(seen_calls) == 0


