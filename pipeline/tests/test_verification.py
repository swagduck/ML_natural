from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from pipeline.archive import (
    ARCHIVE_HEIGHT,
    ARCHIVE_WIDTH,
    archive_lats_deg,
    archive_lons_deg,
    load_archive_run,
    prune_old_archives,
    save_archive_run,
)
from pipeline.verify import (
    build_region_mask,
    compute_rmse_skill_score,
    compute_verification_records,
    compute_weighted_rmse_and_bias,
    cosine_latitude_weights,
)


def test_cosine_latitude_weighted_rmse_and_bias_sign() -> None:
    lats = np.array([60.0, 0.0, -60.0])  # cos(60)=0.5, cos(0)=1.0, cos(-60)=0.5
    weights = cosine_latitude_weights(lats, lon_count=2)

    truth = np.zeros((3, 2), dtype=np.float64)
    # Equator has error +2.0 (weight 1.0), poles at ±60° have error +4.0 (weight 0.5 each)
    # Weighted mean error = (0.5*4 + 1.0*2 + 0.5*4) / (0.5 + 1.0 + 0.5) = 6 / 2 = +3.0
    # Weighted MSE = (0.5*16 + 1.0*4 + 0.5*16) / 2 = 20 / 2 = 10 -> RMSE = sqrt(10)
    forecast_warm = np.array([[4.0, 4.0], [2.0, 2.0], [4.0, 4.0]], dtype=np.float64)
    rmse, bias = compute_weighted_rmse_and_bias(forecast_warm, truth, weights)
    assert np.isclose(bias, 3.0, atol=1e-9)
    assert np.isclose(rmse, np.sqrt(10.0), atol=1e-9)

    # Opposite sign -> negative bias, identical RMSE
    rmse_cold, bias_cold = compute_weighted_rmse_and_bias(-forecast_warm, truth, weights)
    assert np.isclose(bias_cold, -3.0, atol=1e-9)
    assert np.isclose(rmse_cold, rmse, atol=1e-9)


def test_region_masks_cover_exact_boxes() -> None:
    lats = archive_lats_deg()
    lons = archive_lons_deg()

    g = build_region_mask("global", lats, lons)
    assert g.sum() == ARCHIVE_HEIGHT * ARCHIVE_WIDTH

    trop = build_region_mask("tropics", lats, lons)
    # -30..+30 inclusive = 61 latitudes x 360 longitudes
    assert trop.sum() == 61 * 360

    sea = build_region_mask("se_asia", lats, lons)
    # 5..25N inclusive = 21 lats, 100..115E inclusive = 16 lons
    assert sea.sum() == 21 * 16


def test_persistence_skill_score() -> None:
    assert np.isclose(compute_rmse_skill_score(1.5, 3.0), 0.5)
    assert np.isclose(compute_rmse_skill_score(3.0, 3.0), 0.0)
    assert compute_rmse_skill_score(4.5, 3.0) < 0.0
    assert compute_rmse_skill_score(1.0, 0.0) == 0.0


def test_archive_float16_roundtrip_and_45day_pruning(tmp_path: Path) -> None:
    t0 = datetime(2026, 11, 28, 0, 0, tzinfo=timezone.utc)
    t_old = t0 - timedelta(days=50)

    t2m = np.full((361, 720), 298.4, dtype=np.float32)
    ws = np.full((361, 720), 11.75, dtype=np.float32)
    mslp = np.full((361, 720), 101325.0, dtype=np.float32)

    p_new = save_archive_run(
        archive_dir=tmp_path,
        model_id="ifs",
        run_time=t0,
        fields_by_lead={
            0: {"temp_k": t2m, "wind_speed_ms": ws, "pressure_pa": mslp},
            6: {"temp_k": t2m + 1.0, "wind_speed_ms": ws + 0.5, "pressure_pa": mslp - 400.0},
        },
    )
    p_old = save_archive_run(
        archive_dir=tmp_path,
        model_id="ifs",
        run_time=t_old,
        fields_by_lead={0: {"temp_k": t2m, "wind_speed_ms": ws, "pressure_pa": mslp}},
    )

    loaded = load_archive_run(p_new)
    assert loaded.t2m_k.shape == (2, ARCHIVE_HEIGHT, ARCHIVE_WIDTH)
    assert np.all(np.isfinite(loaded.mslp_pa))
    assert abs(float(loaded.t2m_k[0, 90, 180]) - 298.4) < 0.05
    assert abs(float(loaded.wind_speed_ms[0, 90, 180]) - 11.75) < 0.05
    assert abs(float(loaded.mslp_pa[0, 90, 180]) - 101325.0) < 5.0  # < 0.05 hPa, zero float16 overflow!

    prune_res = prune_old_archives(tmp_path, keep_days=45, now_utc=t0 + timedelta(days=1))
    assert prune_res["deletedCount"] == 1
    assert not p_old.exists()
    assert p_new.exists()


def test_idempotent_verification_scoring_with_consensus_truth(tmp_path: Path) -> None:
    t0 = datetime(2026, 11, 28, 0, 0, tzinfo=timezone.utc)
    t6 = t0 + timedelta(hours=6)

    def make_field(val: float) -> np.ndarray:
        return np.full((ARCHIVE_HEIGHT, ARCHIVE_WIDTH), val, dtype=np.float32)

    # At t0 (init): T2m = 290K everywhere. At t6 (truth): GFS=294K, IFS=296K -> consensus truth = 295K
    # GFS +6h forecast = 294K -> error = -1K (RMSE=1K, bias=-1K); persistence = 290K -> error = -5K (RMSE=5K) -> skill = 0.8
    # IFS +6h forecast = 295K -> error = 0K (RMSE=0K, bias=0K); persistence = 290K -> error = -5K -> skill = 1.0
    save_archive_run(
        archive_dir=tmp_path,
        model_id="gfs",
        run_time=t0,
        fields_by_lead={
            0: {"temp_k": make_field(290.0), "wind_speed_ms": make_field(5.0), "pressure_pa": make_field(101000.0)},
            6: {"temp_k": make_field(294.0), "wind_speed_ms": make_field(7.0), "pressure_pa": make_field(101200.0)},
        },
    )
    save_archive_run(
        archive_dir=tmp_path,
        model_id="ifs",
        run_time=t0,
        fields_by_lead={
            0: {"temp_k": make_field(290.0), "wind_speed_ms": make_field(5.0), "pressure_pa": make_field(101000.0)},
            6: {"temp_k": make_field(295.0), "wind_speed_ms": make_field(8.0), "pressure_pa": make_field(101300.0)},
        },
    )
    # Step-0 analyses at t6
    save_archive_run(
        archive_dir=tmp_path,
        model_id="gfs",
        run_time=t6,
        fields_by_lead={
            0: {"temp_k": make_field(294.0), "wind_speed_ms": make_field(8.0), "pressure_pa": make_field(101300.0)},
        },
    )
    save_archive_run(
        archive_dir=tmp_path,
        model_id="ifs",
        run_time=t6,
        fields_by_lead={
            0: {"temp_k": make_field(296.0), "wind_speed_ms": make_field(8.0), "pressure_pa": make_field(101300.0)},
        },
    )

    now = t6 + timedelta(hours=1)
    rec1 = compute_verification_records(tmp_path, now_utc=now, include_era5=False)
    rec2 = compute_verification_records(tmp_path, now_utc=now, include_era5=False)

    assert len(rec1) == len(rec2) and len(rec1) > 0
    for a, b in zip(rec1, rec2):
        assert a["rmse"] == b["rmse"]
        assert a["bias"] == b["bias"]
        assert a["skillScore"] == b["skillScore"]
        assert a["n"] == b["n"]

    gfs_global_t = next(
        r for r in rec1 if r["model"] == "gfs" and r["region"] == "global" and r["variable"] == "temp" and r["leadHour"] == 6
    )
    assert gfs_global_t["truthSource"] == "consensus_gfs_ifs"
    assert abs(gfs_global_t["rmse"] - 1.0) < 0.05
    assert abs(gfs_global_t["bias"] - (-1.0)) < 0.05
    assert abs(gfs_global_t["skillScore"] - 0.8) < 0.02
    assert gfs_global_t["n"] == 1


def test_arco_era5_truth_provider_regrid_cache_and_nan_guard(tmp_path: Path, monkeypatch) -> None:
    from pipeline.truth import era5 as era5_mod

    now = datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc)
    vt_recent = now - timedelta(days=2)  # inside 5-day ERA5 latency window -> must return None
    vt_ready = now - timedelta(days=10)
    vt_nan = now - timedelta(days=12)

    calls: list[tuple[str, int]] = []

    def fake_fetch(var: str, t_idx: int) -> np.ndarray | None:
        calls.append((var, t_idx))
        nan_idx = int((vt_nan - era5_mod._ARCO_EPOCH).total_seconds() // 3600)
        if t_idx == nan_idx:
            arr = np.full((721, 1440), np.nan, dtype=np.float32)
            return arr
        if var == "2m_temperature":
            return np.full((721, 1440), 295.5, dtype=np.float32)
        if var == "10m_u_component_of_wind":
            return np.full((721, 1440), 3.0, dtype=np.float32)
        if var == "10m_v_component_of_wind":
            return np.full((721, 1440), 4.0, dtype=np.float32)
        if var == "mean_sea_level_pressure":
            return np.full((721, 1440), 101200.0, dtype=np.float32)
        return None

    monkeypatch.setattr(era5_mod, "_fetch_arco_global_chunk", fake_fetch)

    provider = era5_mod.Era5TruthProvider(tmp_path, now_utc=now, enable_arco=True)
    assert provider.is_available()

    # Recent timestamp respects 5-day ERA5 latency guard without hitting HTTP
    assert provider.get_truth(vt_recent) is None
    assert len(calls) == 0

    # All-NaN ERA5 timestamp is cleanly rejected and negatively cached
    assert provider.get_truth(vt_nan) is None
    calls_after_nan = len(calls)
    assert provider.get_truth(vt_nan) is None
    assert len(calls) == calls_after_nan

    # Valid timestamp fetches once, normalizes to (181, 360), computes hypot(3, 4) == 5 m/s, and caches to disk
    bundle = provider.get_truth(vt_ready)
    assert bundle is not None
    assert bundle.truth_source == "era5"
    assert bundle.t2m_k.shape == (ARCHIVE_HEIGHT, ARCHIVE_WIDTH)
    assert np.isclose(float(bundle.t2m_k[90, 180]), 295.5, atol=1e-3)
    assert np.isclose(float(bundle.wind_speed_ms[90, 180]), 5.0, atol=1e-3)
    assert np.isclose(float(bundle.mslp_pa[90, 180]), 101200.0, atol=1.0)

    # Second provider reads from disk cache with zero new HTTP calls
    calls_before_cache = len(calls)
    provider2 = era5_mod.Era5TruthProvider(tmp_path, now_utc=now, enable_arco=True)
    bundle2 = provider2.get_truth(vt_ready)
    assert bundle2 is not None
    assert len(calls) == calls_before_cache
    assert np.allclose(bundle2.t2m_k, bundle.t2m_k, atol=1e-3)


def test_drift_monitor_14d_30d_and_warning_threshold(tmp_path: Path) -> None:
    import json
    from pipeline.archive import format_utc_to_run_id
    from pipeline.verify import compute_drift_monitor

    now = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    # Write 6 paired (gfs, gfs_ml) runs inside the 14d window (valid times 10..15 days before now)
    # and matching cached ERA5 truth files under tmp_path/_era5_truth/
    era5_dir = tmp_path / "_era5_truth"
    era5_dir.mkdir(parents=True, exist_ok=True)

    def _field(v: float) -> np.ndarray:
        return np.full((ARCHIVE_HEIGHT, ARCHIVE_WIDTH), v, dtype=np.float32)

    for day_off in range(10, 16):
        rt = now - timedelta(days=day_off)
        # At +24h: ERA5 temp=300K, wind=6.0 m/s.
        # Raw GFS: temp=302K (err 2.0), wind=8.0 (err 2.0).
        # GFS-ML: temp=301K (err 1.0 -> ratio 0.50, within baseline 0.53 + 0.10 = 0.63 -> OK)
        #         wind=7.8 (err 1.8 -> ratio 0.90, exceeds baseline 0.69 + 0.10 = 0.79 -> WARN!)
        save_archive_run(
            archive_dir=tmp_path,
            model_id="gfs",
            run_time=rt,
            fields_by_lead={
                0: {"temp_k": _field(300.0), "wind_speed_ms": _field(6.0), "pressure_pa": _field(101000.0)},
                24: {"temp_k": _field(302.0), "wind_speed_ms": _field(8.0), "pressure_pa": _field(101000.0)},
                72: {"temp_k": _field(302.0), "wind_speed_ms": _field(8.0), "pressure_pa": _field(101000.0)},
            },
        )
        save_archive_run(
            archive_dir=tmp_path,
            model_id="gfs_ml",
            run_time=rt,
            fields_by_lead={
                0: {"temp_k": _field(300.0), "wind_speed_ms": _field(6.0), "pressure_pa": _field(101000.0)},
                24: {"temp_k": _field(301.0), "wind_speed_ms": _field(7.8), "pressure_pa": _field(101000.0)},
                72: {"temp_k": _field(301.0), "wind_speed_ms": _field(7.8), "pressure_pa": _field(101000.0)},
            },
        )
        for lh in (24, 72):
            vt = rt + timedelta(hours=lh)
            np.savez_compressed(
                era5_dir / f"{format_utc_to_run_id(vt)}.npz",
                t2m_k=_field(300.0),
                wind_speed_ms=_field(6.0),
                mslp_pa=_field(101000.0),
            )

    fake_eval = tmp_path / "eval.json"
    fake_eval.write_text(
        json.dumps(
            {
                "driftBaseline": {
                    "region": "se_asia",
                    "margin": 0.10,
                    "ratios": {
                        "temp": {"24": {"testRatio": 0.53}, "72": {"testRatio": 0.54}},
                        "wind": {"24": {"testRatio": 0.69}, "72": {"testRatio": 0.70}},
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    drift = compute_drift_monitor(tmp_path, now_utc=now, eval_report_path=fake_eval)
    assert drift["overallStatus"] == "warn"
    assert "Trained on GFS v16-era data; accuracy may change after a GFS upgrade." in drift["gfsV16UpgradeNote"]
    assert "never disabled automatically" in drift["autoDisablePolicy"].lower()

    w14 = drift["windows"]["14d"]["metrics"]
    t24 = next(m for m in w14 if m["variable"] == "temp" and m["leadHour"] == 24)
    w24 = next(m for m in w14 if m["variable"] == "wind" and m["leadHour"] == 24)
    assert t24["nRuns"] == 6
    assert abs(t24["rmseRatio"] - 0.5) < 0.03
    assert t24["status"] == "ok"
    assert w24["nRuns"] == 6
    assert abs(w24["rmseRatio"] - 0.9) < 0.03
    assert w24["status"] == "warn"
