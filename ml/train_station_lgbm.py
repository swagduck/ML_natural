from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import GFS_ERA5_DIR, LEAD_HOURS, ML_ARTIFACTS_DIR
from .dataset_io import list_available_dates, load_date_sample
from .evaluate_stations import (
    BOOTSTRAP_REPLICATES,
    StationCalibratedGfsBaseline,
    StationClimatologyBaseline,
    compute_basic_metrics,
    evaluate_decision_rule,
    paired_day_block_bootstrap_rmse,
)
from .stations_io import (
    STATION_CATALOG_PATH,
    STATIONS_OBS_DIR,
    adjust_temperature_for_elevation,
    bilinear_sample_box,
    load_station_obs_arrays,
    match_nearest_within_window,
)

logger = logging.getLogger("ml.train_station_lgbm")

STATION_LGBM_FEATURES: tuple[str, ...] = (
    "gfs_t2m_adj_c",
    "gfs_u10",
    "gfs_v10",
    "gfs_wind_ms",
    "gfs_mslp_hpa",
    "lead_hour",
    "sin_doy",
    "cos_doy",
    "sin_hour",
    "cos_hour",
    "lat",
    "lon",
    "station_elev_m",
    "elev_diff_m",
    "land_fraction",
)


def split_stations_spatial_holdout(
    stations: list[dict[str, Any]],
    *,
    holdout_frac: float = 0.20,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """
    Stratified spatial holdout (~20% of stations held out completely unseen during training)
    preserving balance across Vietnam regions and rest_of_box.
    Returns (seen_indices, unseen_indices).
    """
    rng = np.random.default_rng(seed)
    by_reg: dict[str, list[int]] = {}
    for i, st in enumerate(stations):
        by_reg.setdefault(str(st["region"]), []).append(i)

    seen: list[int] = []
    unseen: list[int] = []
    for reg in sorted(by_reg.keys()):
        idxs = list(by_reg[reg])
        rng.shuffle(idxs)
        n_hold = max(1, int(round(len(idxs) * holdout_frac))) if len(idxs) >= 3 else 0
        unseen.extend(idxs[:n_hold])
        seen.extend(idxs[n_hold:])
    return sorted(seen), sorted(unseen)


def _extract_split_arrays(
    dates: list[date],
    stations: list[dict[str, Any]],
    obs_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    var: str,
    gfs_era5_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds feature tensor X (D, L, S, F), baseline GFS pred (D, L, S), obs (D, L, S),
    and residual target y = obs - gfs_pred (D, L, S).
    For t2m, gfs_pred is elevation-adjusted at 6.5 K/km so residual targets are consistent
    with the primary elevation-adjusted evaluation.
    """
    n_d = len(dates)
    n_l = len(LEAD_HOURS)
    n_s = len(stations)
    n_f = len(STATION_LGBM_FEATURES)

    lats = np.asarray([s["lat"] for s in stations], dtype=np.float32)
    lons = np.asarray([s["lon"] for s in stations], dtype=np.float32)
    st_elev = np.asarray([s["elevationM"] for s in stations], dtype=np.float32)
    mod_elev = np.asarray([s["modelElevM"] for s in stations], dtype=np.float32)
    elev_diff = (mod_elev - st_elev).astype(np.float32)
    land_frac = np.asarray([s["landFraction"] for s in stations], dtype=np.float32)

    X = np.empty((n_d, n_l, n_s, n_f), dtype=np.float32)
    gfs_ref = np.empty((n_d, n_l, n_s), dtype=np.float32)
    ts_grid = np.empty((n_d, n_l), dtype=np.int64)

    for di, d in enumerate(dates):
        sample = load_date_sample(d, gfs_era5_dir)
        s_t = bilinear_sample_box(sample.gfs_t2m_c, lats, lons)
        s_u = bilinear_sample_box(sample.gfs_u10, lats, lons)
        s_v = bilinear_sample_box(sample.gfs_v10, lats, lons)
        s_w = bilinear_sample_box(sample.gfs_wind_ms, lats, lons)
        s_p = bilinear_sample_box(sample.gfs_mslp_hpa, lats, lons)
        s_t_adj = adjust_temperature_for_elevation(s_t, mod_elev[None, :], st_elev[None, :]).astype(np.float32)

        for li, lh in enumerate(sample.lead_hours):
            vt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(hours=int(lh))
            ts_grid[di, li] = int(vt.timestamp())
            doy = vt.timetuple().tm_yday
            ang_doy = 2.0 * math.pi * (doy / 365.25)
            ang_hr = 2.0 * math.pi * (vt.hour / 24.0)

            X[di, li, :, 0] = s_t_adj[li]
            X[di, li, :, 1] = s_u[li]
            X[di, li, :, 2] = s_v[li]
            X[di, li, :, 3] = s_w[li]
            X[di, li, :, 4] = s_p[li]
            X[di, li, :, 5] = float(lh)
            X[di, li, :, 6] = math.sin(ang_doy)
            X[di, li, :, 7] = math.cos(ang_doy)
            X[di, li, :, 8] = math.sin(ang_hr)
            X[di, li, :, 9] = math.cos(ang_hr)
            X[di, li, :, 10] = lats
            X[di, li, :, 11] = lons
            X[di, li, :, 12] = st_elev
            X[di, li, :, 13] = elev_diff
            X[di, li, :, 14] = land_frac
            gfs_ref[di, li] = s_t_adj[li] if var == "t2m" else s_w[li]

    obs = np.full((n_d, n_l, n_s), np.nan, dtype=np.float32)
    flat_ts = ts_grid.ravel()
    for si, st in enumerate(stations):
        ts_s, t_arr, w_arr = obs_cache[st["id"]]
        vals = t_arr if var == "t2m" else w_arr
        obs[:, :, si] = match_nearest_within_window(ts_s, vals, flat_ts, window_sec=1800).reshape(n_d, n_l)

    y_resid = (obs - gfs_ref).astype(np.float32)
    return X, gfs_ref, obs, y_resid


def run_station_lgbm_experiment(
    *,
    catalog_path: Path = STATION_CATALOG_PATH,
    obs_dir: Path = STATIONS_OBS_DIR,
    gfs_era5_dir: Path = GFS_ERA5_DIR,
    artifacts_dir: Path = ML_ARTIFACTS_DIR,
    existing_eval_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Part C (Optional Experiment — NOT integrated into live pipeline):
    Trains LightGBM per variable directly on station observations with M5 time splits
    (train 2022-2024, val 2025-H1, test 2025-07..2026-11) PLUS a 20% spatial holdout
    to test generalization to completely unseen stations.
    """
    import lightgbm as lgb

    started = time.perf_counter()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    all_stations: list[dict[str, Any]] = catalog["stations"]
    splits = list_available_dates(gfs_era5_dir)
    train_dates, val_dates, test_dates = splits["train"], splits["val"], splits["test"]

    t2m_stations = [s for s in all_stations if s["quality"]["includeT2m"]]
    wind_stations = [s for s in all_stations if s["quality"]["includeWind"]]
    needed_ids = sorted({s["id"] for s in t2m_stations} | {s["id"] for s in wind_stations})
    obs_cache = {sid: load_station_obs_arrays(sid, obs_dir=obs_dir) for sid in needed_ids}

    # Load M5 grid CNN predictions on test set for direct paired comparison on seen & unseen stations
    from .evaluate_stations import _M5GridModels
    from .config import BOX_HEIGHT, BOX_WIDTH, ML_MODELS_DIR, STATIC_FIELDS_PATH, box_lats_deg, box_lons_deg
    from .dataset_io import load_static_fields

    static_path = STATIC_FIELDS_PATH if STATIC_FIELDS_PATH.is_file() else (ML_MODELS_DIR / "static_fields.npz")
    elev_box, lsm_box = load_static_fields(static_path)
    lat2d = np.broadcast_to(box_lats_deg()[:, None], (BOX_HEIGHT, BOX_WIDTH))
    lon2d = np.broadcast_to(box_lons_deg()[None, :], (BOX_HEIGHT, BOX_WIDTH))
    grid_models = _M5GridModels(artifacts_dir)

    # Pre-sample CNN GFS-ML predictions on the 125 test dates
    cnn_test_t = np.full((len(test_dates), len(LEAD_HOURS), len(t2m_stations)), np.nan, dtype=np.float32)
    cnn_test_w = np.full((len(test_dates), len(LEAD_HOURS), len(wind_stations)), np.nan, dtype=np.float32)
    t_lats = [s["lat"] for s in t2m_stations]
    t_lons = [s["lon"] for s in t2m_stations]
    t_mod_e = np.asarray([s["modelElevM"] for s in t2m_stations], dtype=np.float32)
    t_st_e = np.asarray([s["elevationM"] for s in t2m_stations], dtype=np.float32)
    w_lats = [s["lat"] for s in wind_stations]
    w_lons = [s["lon"] for s in wind_stations]

    for di, d in enumerate(test_dates):
        sample = load_date_sample(d, gfs_era5_dir)
        gp = grid_models.predict_date_grids(sample, elev_box, lsm_box, lat2d, lon2d)
        raw_t = bilinear_sample_box(gp["t2m"]["gfs_ml"], t_lats, t_lons)
        cnn_test_t[di] = adjust_temperature_for_elevation(raw_t, t_mod_e[None, :], t_st_e[None, :])
        cnn_test_w[di] = bilinear_sample_box(gp["wind"]["gfs_ml"], w_lats, w_lons)

    results_by_var: dict[str, Any] = {}

    for var, stations, cnn_te in (("t2m", t2m_stations, cnn_test_t), ("wind", wind_stations, cnn_test_w)):
        seen_idx, unseen_idx = split_stations_spatial_holdout(stations, holdout_frac=0.20, seed=42)
        logger.info(
            "Part C station-LightGBM [%s]: total=%d stations -> seen=%d, spatial_holdout_unseen=%d",
            var,
            len(stations),
            len(seen_idx),
            len(unseen_idx),
        )

        X_tr, gfs_tr, obs_tr, y_tr = _extract_split_arrays(train_dates, stations, obs_cache, var, gfs_era5_dir)
        X_va, gfs_va, obs_va, y_va = _extract_split_arrays(val_dates, stations, obs_cache, var, gfs_era5_dir)
        X_te, gfs_te, obs_te, _ = _extract_split_arrays(test_dates, stations, obs_cache, var, gfs_era5_dir)

        # Fit 2022-2024 station-calibrated GFS on seen stations for paired comparison
        cal = StationCalibratedGfsBaseline(non_negative=(var == "wind"))
        tr_months = np.asarray(
            [
                (datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(hours=int(lh))).month
                for d in train_dates
                for lh in LEAD_HOURS
            ],
            dtype=np.int32,
        )
        cal.fit(
            [s["id"] for s in stations],
            tr_months,
            gfs_tr.reshape(-1, len(stations)),
            obs_tr.reshape(-1, len(stations)),
        )
        cal_te = np.full_like(gfs_te, np.nan)
        for di, d in enumerate(test_dates):
            for li, lh in enumerate(LEAD_HOURS):
                mo = (datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(hours=int(lh))).month
                for si, st in enumerate(stations):
                    cal_te[di, li, si] = cal.predict(st["id"], mo, float(gfs_te[di, li, si]))

        # Train strictly on SEEN stations during 2022-2024; early-stop on SEEN stations during 2025-H1
        X_tr_seen = X_tr[:, :, seen_idx, :].reshape(-1, len(STATION_LGBM_FEATURES))
        y_tr_seen = y_tr[:, :, seen_idx].ravel()
        m_tr = np.isfinite(y_tr_seen) & np.all(np.isfinite(X_tr_seen), axis=1)

        X_va_seen = X_va[:, :, seen_idx, :].reshape(-1, len(STATION_LGBM_FEATURES))
        y_va_seen = y_va[:, :, seen_idx].ravel()
        m_va = np.isfinite(y_va_seen) & np.all(np.isfinite(X_va_seen), axis=1)

        params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 80,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "lambda_l2": 2.0,
            "seed": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
        dtrain = lgb.Dataset(X_tr_seen[m_tr], label=y_tr_seen[m_tr], feature_name=list(STATION_LGBM_FEATURES))
        dval = lgb.Dataset(X_va_seen[m_va], label=y_va_seen[m_va], reference=dtrain)
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=800,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )

        # Save experimental artifact locally under gitignored ml/artifacts/ (NOT live pipeline)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(artifacts_dir / f"station_lgbm_{var}.txt"))

        # Predict on ALL test stations (both seen and completely unseen spatial holdout)
        pred_delta = booster.predict(X_te.reshape(-1, len(STATION_LGBM_FEATURES))).astype(np.float32).reshape(gfs_te.shape)
        pred_te = gfs_te + pred_delta
        if var == "wind":
            pred_te = np.clip(pred_te, 0.0, None)

        day_3d = np.broadcast_to(np.arange(len(test_dates), dtype=np.int32)[:, None, None], gfs_te.shape)
        is_vn = np.asarray([bool(s["isVietnam"]) for s in stations], dtype=bool)
        seen_mask = np.zeros(len(stations), dtype=bool)
        seen_mask[seen_idx] = True
        unseen_mask = np.zeros(len(stations), dtype=bool)
        unseen_mask[unseen_idx] = True

        subsets: dict[str, Any] = {}
        for sub_name, smask in (
            ("all_test_box", np.ones(len(stations), dtype=bool)),
            ("all_test_vietnam", is_vn),
            ("seen_stations_box", seen_mask),
            ("seen_stations_vietnam", seen_mask & is_vn),
            ("unseen_holdout_box", unseen_mask),
            ("unseen_holdout_vietnam", unseen_mask & is_vn),
        ):
            n_st_sub = int(np.sum(smask))
            if n_st_sub == 0:
                subsets[sub_name] = {"nStations": 0}
                continue
            o_s = obs_te[:, :, smask]
            d_s = day_3d[:, :, smask]
            subsets[sub_name] = {
                "nStations": n_st_sub,
                "metrics": {
                    "raw_gfs": compute_basic_metrics(gfs_te[:, :, smask], o_s),
                    "station_cal_gfs": compute_basic_metrics(cal_te[:, :, smask], o_s),
                    "gfs_ml_cnn": compute_basic_metrics(cnn_te[:, :, smask], o_s),
                    "station_lgbm": compute_basic_metrics(pred_te[:, :, smask], o_s),
                },
                "bootstrapStationLgbmVsRawGfs": paired_day_block_bootstrap_rmse(
                    pred_te[:, :, smask], gfs_te[:, :, smask], o_s, d_s, n_resamples=BOOTSTRAP_REPLICATES
                ),
                "bootstrapStationLgbmVsCnn": paired_day_block_bootstrap_rmse(
                    pred_te[:, :, smask], cnn_te[:, :, smask], o_s, d_s, n_resamples=BOOTSTRAP_REPLICATES
                ),
                "bootstrapStationLgbmVsStationCal": paired_day_block_bootstrap_rmse(
                    pred_te[:, :, smask], cal_te[:, :, smask], o_s, d_s, n_resamples=BOOTSTRAP_REPLICATES
                ),
            }

        results_by_var[var] = {
            "bestIteration": int(booster.best_iteration),
            "trainSamples": int(np.sum(m_tr)),
            "valSamples": int(np.sum(m_va)),
            "seenStationCount": len(seen_idx),
            "unseenHoldoutStationCount": len(unseen_idx),
            "unseenHoldoutVietnamCount": int(np.sum(unseen_mask & is_vn)),
            "subsets": subsets,
            "decisionRuleAllTest": {
                "closerThanRawGfs": evaluate_decision_rule(
                    subsets["all_test_box"]["bootstrapStationLgbmVsRawGfs"],
                    subsets["all_test_vietnam"]["bootstrapStationLgbmVsRawGfs"],
                ),
                "closerThanCnn": evaluate_decision_rule(
                    subsets["all_test_box"]["bootstrapStationLgbmVsCnn"],
                    subsets["all_test_vietnam"]["bootstrapStationLgbmVsCnn"],
                ),
                "closerThanStationCalGfs": evaluate_decision_rule(
                    subsets["all_test_box"]["bootstrapStationLgbmVsStationCal"],
                    subsets["all_test_vietnam"]["bootstrapStationLgbmVsStationCal"],
                ),
            },
        }

    return {
        "integratedIntoLivePipeline": False,
        "note": (
            "Experimental station-trained LightGBM (Part C) trained on 80% of stations during 2022-2024 "
            "with 20% spatial station holdout to measure unseen-station generalization. Not integrated into the live pipeline."
        ),
        "features": list(STATION_LGBM_FEATURES),
        "elapsedSec": round(time.perf_counter() - started, 2),
        "variables": results_by_var,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    parser = argparse.ArgumentParser(prog="python -m ml.train_station_lgbm")
    parser.add_argument("--merge-into-report", action="store_true", help="Attach Part C results to station_evaluation.json")
    args = parser.parse_args(argv)

    res = run_station_lgbm_experiment()
    print(json.dumps(res["variables"], indent=2))

    if args.merge_into_report:
        from .evaluate_stations import DEFAULT_BUNDLED_STATION_REPORT_PATH, DEFAULT_WEB_STATION_REPORT_PATH

        for path in (DEFAULT_WEB_STATION_REPORT_PATH, DEFAULT_BUNDLED_STATION_REPORT_PATH):
            if path.is_file():
                doc = json.loads(path.read_text(encoding="utf-8"))
                doc["stationTrainedExperiment"] = res
                path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
                logger.info("Merged Part C station-LightGBM results into %s (%.2f KB)", path, path.stat().st_size / 1024.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
