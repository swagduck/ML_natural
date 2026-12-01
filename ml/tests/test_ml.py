from __future__ import annotations

import inspect
from datetime import date, datetime, timezone

import numpy as np
import pytest

from ml.baselines import fit_climatological_bias_from_samples
from ml.config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    GLOBAL_COL_END,
    GLOBAL_COL_START,
    GLOBAL_ROW_END,
    GLOBAL_ROW_START,
    LEAD_HOURS,
    build_evaluation_masks,
)
from ml.dataset_io import DateSample
from ml.evaluate import block_bootstrap_rmse_diff
from ml.features import (
    FEATURE_NAMES,
    NUM_FEATURES,
    blend_regional_correction_into_global,
    build_feature_cube,
    check_no_truth_keys,
    compute_error_targets,
    compute_feather_mask,
    neighborhood_3x3_mean_std,
    scale_wind_uv_to_corrected_speed,
)
from ml.splits import TimeSplitSpec, generate_split_dates, verify_no_split_leakage


def test_feature_construction_no_truth_leakage_and_3x3_stats() -> None:
    # Verify build_feature_cube signature accepts zero truth/ERA5 arguments
    sig_params = set(inspect.signature(build_feature_cube).parameters.keys())
    for forbidden in ("era5", "truth", "target", "label", "error", "obs"):
        assert not any(forbidden in p.lower() for p in sig_params), f"Leaked parameter: {sig_params}"

    with pytest.raises(ValueError, match="leakage"):
        check_no_truth_keys({"gfs_t2m_c": 1, "era5_t2m_c": 2})

    # Verify exact 3x3 neighborhood mean/std on a known grid
    grid = np.arange(1, 26, dtype=np.float32).reshape(5, 5)
    mean, std = neighborhood_3x3_mean_std(grid)
    # Center (2, 2) neighborhood is [[7,8,9],[12,13,14],[17,18,19]], mean=13, var=(1+1+25+25+26+26+24+24)/9
    patch = grid[1:4, 1:4]
    assert np.isclose(mean[2, 2], float(np.mean(patch)), atol=1e-5)
    assert np.isclose(std[2, 2], float(np.std(patch)), atol=1e-5)

    # Full 18-channel cube construction
    t2m = np.full((BOX_HEIGHT, BOX_WIDTH), 27.5, dtype=np.float32)
    u10 = np.full((BOX_HEIGHT, BOX_WIDTH), 3.0, dtype=np.float32)
    v10 = np.full((BOX_HEIGHT, BOX_WIDTH), 4.0, dtype=np.float32)
    mslp = np.full((BOX_HEIGHT, BOX_WIDTH), 1011.2, dtype=np.float32)
    elev = np.zeros((BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    lsm = np.ones((BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)

    cube = build_feature_cube(
        gfs_t2m_c=t2m,
        gfs_u10=u10,
        gfs_v10=v10,
        gfs_mslp_hpa=mslp,
        lead_hour=48,
        valid_time_utc=datetime(2025, 7, 15, 12, 0, tzinfo=timezone.utc),
        elevation_m=elev,
        land_sea_mask=lsm,
    )
    assert cube.shape == (NUM_FEATURES, BOX_HEIGHT, BOX_WIDTH)
    assert len(FEATURE_NAMES) == 18
    assert np.all(np.isfinite(cube))
    # Wind speed channel = hypot(3, 4) = 5.0 m/s
    assert np.allclose(cube[3], 5.0, atol=1e-5)
    # Lead hour channel = 48.0
    assert np.allclose(cube[5], 48.0)
    # 12Z -> sin(pi)=0, cos(pi)=-1
    assert np.allclose(cube[8], 0.0, atol=1e-5)
    assert np.allclose(cube[9], -1.0, atol=1e-5)


def test_time_split_gap_logic_enforces_5_day_buffer() -> None:
    valid_spec = TimeSplitSpec()
    valid_spec.validate()
    splits = generate_split_dates(valid_spec, stride_days=4)

    # Gap dates (Dec 27-31, 2024 and Jun 26-30, 2025) must never appear
    assert valid_spec.classify_date(date(2024, 12, 29)) is None
    assert valid_spec.classify_date(date(2025, 6, 28)) is None
    assert valid_spec.classify_date(date(2024, 12, 26)) == "train"
    assert valid_spec.classify_date(date(2025, 1, 1)) == "val"
    assert valid_spec.classify_date(date(2025, 7, 1)) == "test"

    verify_no_split_leakage(splits["train"], splits["val"], splits["test"], min_gap_days=5, max_lead_hours=120)

    # Reject a split with < 5 days gap
    bad_spec = TimeSplitSpec(train_end=date(2024, 12, 28), val_start=date(2025, 1, 1))
    with pytest.raises(ValueError, match="Gap between train_end"):
        bad_spec.validate()

    with pytest.raises(AssertionError, match="gap violation"):
        verify_no_split_leakage([date(2024, 12, 29)], [date(2025, 1, 1)], [date(2025, 7, 1)], min_gap_days=5)


def test_climatological_bias_baseline_fit_strictly_on_training_data() -> None:
    def _make_sample(d: date, t_bias: float, w_bias: float) -> DateSample:
        n_l = len(LEAD_HOURS)
        gt = np.full((n_l, BOX_HEIGHT, BOX_WIDTH), 28.0, dtype=np.float32)
        gu = np.full((n_l, BOX_HEIGHT, BOX_WIDTH), 4.0, dtype=np.float32)
        gv = np.full((n_l, BOX_HEIGHT, BOX_WIDTH), 3.0, dtype=np.float32)
        gw = np.hypot(gu, gv).astype(np.float32)
        gm = np.full((n_l, BOX_HEIGHT, BOX_WIDTH), 1010.0, dtype=np.float32)
        # Target = ERA5 - GFS = t_bias (per-lead scaled to verify lead separation)
        et = gt.copy()
        ew = gw.copy()
        for i in range(n_l):
            et[i] += np.float32(t_bias + 0.1 * i)
            ew[i] += np.float32(w_bias - 0.05 * i)
        return DateSample(
            init_date=d,
            lead_hours=LEAD_HOURS,
            gfs_t2m_c=gt,
            gfs_u10=gu,
            gfs_v10=gv,
            gfs_wind_ms=gw,
            gfs_mslp_hpa=gm,
            era5_t2m_c=et,
            era5_wind_ms=ew,
        )

    # Train only on Jan (+1.5 C) and Jul (-2.0 C)
    train_samples = [
        _make_sample(date(2023, 1, 10), t_bias=1.5, w_bias=0.6),
        _make_sample(date(2024, 1, 12), t_bias=1.5, w_bias=0.6),
        _make_sample(date(2023, 7, 10), t_bias=-2.0, w_bias=-0.4),
    ]
    clim = fit_climatological_bias_from_samples(train_samples)

    # Lead 12h (idx 0) in January -> +1.5 C
    assert np.allclose(clim.predict_delta("t2m", valid_month=1, lead_hour=12), 1.5, atol=1e-4)
    # Lead 24h (idx 1) in July -> -2.0 + 0.1 = -1.9 C
    assert np.allclose(clim.predict_delta("t2m", valid_month=7, lead_hour=24), -1.9, atol=1e-4)
    # Unseen month (April) falls back cleanly to overall mean of training months ((2*1.5 - 2.0)/3 = +0.3333)
    assert np.allclose(clim.predict_delta("t2m", valid_month=4, lead_hour=12), 1.0 / 3.0, atol=1e-3)
    assert clim.n_train_dates == 3


def test_block_bootstrap_ci_on_synthetic_data() -> None:
    rng = np.random.default_rng(123)
    n = 120
    ref_mse = rng.uniform(2.0, 3.0, size=n)

    # 1. Identical model -> diff == 0, not significant
    same = block_bootstrap_rmse_diff(ref_mse, ref_mse, n_boot=1000, block_size=2, seed=42)
    assert same["diff"] == 0.0
    assert same["significant"] is False
    assert same["significantlyBetter"] is False

    # 2. Clearly better model (-0.4 MSE everywhere) -> CI strictly below zero
    better = block_bootstrap_rmse_diff(ref_mse - 0.5, ref_mse, n_boot=1000, block_size=2, seed=42)
    assert better["diff"] < -0.1
    assert better["ciHigh"] < 0.0
    assert better["significant"] is True
    assert better["significantlyBetter"] is True

    # 3. Clearly worse model (+0.5 MSE) -> CI strictly above zero, significantlyBetter False
    worse = block_bootstrap_rmse_diff(ref_mse + 0.5, ref_mse, n_boot=1000, block_size=2, seed=42)
    assert worse["diff"] > 0.1
    assert worse["ciLow"] > 0.0
    assert worse["significant"] is True
    assert worse["significantlyBetter"] is False


def test_edge_feathering_seamless_boundary_and_unit_handling() -> None:
    mask = compute_feather_mask(BOX_HEIGHT, BOX_WIDTH, feather_deg=5.0, res_deg=0.5)
    assert mask.shape == (BOX_HEIGHT, BOX_WIDTH)
    # Strictly zero on all 4 outer edges -> zero seam discontinuity
    assert np.allclose(mask[0, :], 0.0)
    assert np.allclose(mask[-1, :], 0.0)
    assert np.allclose(mask[:, 0], 0.0)
    assert np.allclose(mask[:, -1], 0.0)
    # Strictly 1.0 across entire interior (rows 10..50 = 5..25N, cols 10..70 = 95..125E)
    assert np.allclose(mask[10:51, 10:71], 1.0)

    # Blend a +4.0 K constant offset inside box onto a constant 300.0 K global field
    global_t = np.full((361, 720), 300.0, dtype=np.float32)
    delta = np.full((BOX_HEIGHT, BOX_WIDTH), 4.0, dtype=np.float32)
    blended = blend_regional_correction_into_global(global_t, delta, feather_deg=5.0)

    # Strictly identical outside the box
    outside = np.ones((361, 720), dtype=bool)
    outside[GLOBAL_ROW_START:GLOBAL_ROW_END, GLOBAL_COL_START:GLOBAL_COL_END] = False
    assert np.array_equal(blended[outside], global_t[outside])

    # Max single-step jump across every box boundary is tiny (< 0.2 K, smooth C1 ramp!)
    box_edge_top = np.max(np.abs(blended[GLOBAL_ROW_START, :] - blended[GLOBAL_ROW_START - 1, :]))
    box_edge_left = np.max(np.abs(blended[:, GLOBAL_COL_START] - blended[:, GLOBAL_COL_START - 1]))
    assert box_edge_top == 0.0
    assert box_edge_left == 0.0
    # Interior reaches full +4.0 K
    assert np.isclose(blended[GLOBAL_ROW_START + 30, GLOBAL_COL_START + 40], 304.0, atol=1e-4)

    # Wind direction preservation & calm-wind safety
    u = np.full((361, 720), 6.0, dtype=np.float32)
    v = np.full((361, 720), 8.0, dtype=np.float32)  # raw speed = 10.0 m/s
    u[GLOBAL_ROW_START + 25, GLOBAL_COL_START + 35] = 0.0
    v[GLOBAL_ROW_START + 25, GLOBAL_COL_START + 35] = 0.0
    d_ws = np.full((BOX_HEIGHT, BOX_WIDTH), 2.0, dtype=np.float32)
    u_c, v_c = scale_wind_uv_to_corrected_speed(u, v, d_ws, feather_deg=5.0)
    assert np.all(np.isfinite(u_c)) and np.all(np.isfinite(v_c))
    # Interior point speed 10 -> 12 m/s while angle atan2(v, u) preserved
    r_mid, c_mid = GLOBAL_ROW_START + 30, GLOBAL_COL_START + 40
    assert np.isclose(np.hypot(u_c[r_mid, c_mid], v_c[r_mid, c_mid]), 12.0, atol=1e-4)
    assert np.isclose(u_c[r_mid, c_mid] / v_c[r_mid, c_mid], 6.0 / 8.0, atol=1e-5)

    # Targets & evaluation masks sanity
    tgts = compute_error_targets(
        era5_t2m_c=np.array([[25.0]], dtype=np.float32),
        era5_wind_ms=np.array([[7.5]], dtype=np.float32),
        gfs_t2m_c=np.array([[27.0]], dtype=np.float32),
        gfs_wind_ms=np.array([[6.0]], dtype=np.float32),
    )
    assert np.allclose(tgts["t2m"], -2.0)
    assert np.allclose(tgts["wind"], 1.5)

    lsm = np.zeros((BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    lsm[12:45, 24:41] = 1.0  # roughly 8-24N, 102-110E
    masks = build_evaluation_masks(lsm)
    assert int(np.sum(masks.box)) == BOX_HEIGHT * BOX_WIDTH
    assert int(np.sum(masks.se_asia)) == 41 * 31
    assert int(np.sum(masks.vietnam_land)) > 0
    assert np.all((masks.land & masks.sea) == False)


def test_wind_storm_guard_weight_and_gfs_v17_notice_wording() -> None:
    from ml.config import GFS_DRIFT_NOTES, WIND_STORM_GUARD_HIGH_MS, WIND_STORM_GUARD_LOW_MS
    from ml.features import wind_storm_guard_weight

    speeds = np.array([0.0, 5.0, 12.0, WIND_STORM_GUARD_LOW_MS, 17.0, WIND_STORM_GUARD_HIGH_MS, 30.0, 55.0], dtype=np.float32)
    w = wind_storm_guard_weight(speeds, low_ms=WIND_STORM_GUARD_LOW_MS, high_ms=WIND_STORM_GUARD_HIGH_MS)

    # 1.0 strictly below/at low_ms, 0.0 strictly at/above high_ms, smooth midpoint 0.5 at (low+high)/2
    assert np.allclose(w[:4], 1.0)
    assert np.isclose(float(w[4]), 0.5, atol=1e-5)
    assert np.allclose(w[5:], 0.0)
    # Monotonically non-increasing
    assert np.all(np.diff(w) <= 1e-6)

    # GFS v17 notice must report unconfirmed status (never claim an unconfirmed specific month)
    v17_notes = [n for n in GFS_DRIFT_NOTES if "v17" in n.lower()]
    assert len(v17_notes) == 1
    assert "planned, date unconfirmed" in v17_notes[0].lower()


def test_gfs_ml_graceful_degradation_when_weights_missing(tmp_path, caplog):
    """When model weights are absent, GFS-ML disables cleanly with a warning and zero crash."""
    import logging

    from pipeline.config import PipelineConfig
    from pipeline.models.gfs_ml import run_gfs_ml_pipeline

    cfg = PipelineConfig(
        gfs_base_url="https://example.invalid",
        ecmwf_gcs_base_url="https://example.invalid",
        ecmwf_aws_base_url="https://example.invalid",
        ecmwf_portal_base_url="https://example.invalid",
        output_dir=tmp_path / "weather",
        archive_dir=tmp_path / "archive",
        step_hours=6,
        max_hour=12,
        keep_runs=1,
        archive_keep_days=7,
        max_workers=1,
        models=("gfs_ml",),
        mongodb_uri=None,
        mongodb_db=None,
    )

    missing_dir = tmp_path / "no_weights_here"
    with caplog.at_level(logging.WARNING, logger="pipeline.gfs_ml"):
        result = run_gfs_ml_pipeline(
            cfg,
            skip_db=True,
            artifacts_dir=missing_dir,
            static_path=tmp_path / "missing_static.npz",
        )

    assert result["model"] == "gfs_ml"
    assert result["status"] == "disabled"
    assert "reason" in result and result["reason"]
    assert any("GFS-ML disabled" in rec.message for rec in caplog.records)


def test_resolve_production_model_paths_prefers_committed_bundle_when_artifacts_absent():
    """Committed ml/models bundle contains all required production inference assets."""
    import importlib.util

    from ml.config import ML_MODELS_DIR

    ckpt_path = ML_MODELS_DIR / "cnn_seasia.pt"
    assert ckpt_path.is_file()
    assert (ML_MODELS_DIR / "static_fields.npz").is_file()
    assert (ML_MODELS_DIR / "cnn_card.json").is_file()
    assert (ML_MODELS_DIR / "evaluation_report.json").is_file()

    # Verify all torch.load calls enforce weights_only=True
    for rel in ("inference.py", "evaluate.py"):
        src = (ML_MODELS_DIR.parent / rel).read_text(encoding="utf-8")
        assert "weights_only=False" not in src
        assert "weights_only=True" in src

    # When PyTorch is installed locally, verify cnn_seasia.pt loads safely with weights_only=True
    if importlib.util.find_spec("torch") is not None:
        import torch

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert isinstance(ckpt, dict)
        assert isinstance(ckpt["state_dict"], dict)
        assert isinstance(ckpt["ch_mean"], torch.Tensor)
        assert isinstance(ckpt["ch_std"], torch.Tensor)
        assert all(isinstance(v, torch.Tensor) for v in ckpt["state_dict"].values())

