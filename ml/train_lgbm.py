from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np

from .baselines import fit_and_save_climatological_bias
from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    GFS_DRIFT_NOTES,
    GFS_ERA5_DIR,
    INIT_CYCLE_UTC,
    LEAD_HOURS,
    ML_ARTIFACTS_DIR,
    STATIC_FIELDS_PATH,
    TARGET_VARIABLES,
    box_area_weights,
    box_lats_deg,
    box_lons_deg,
)
from .dataset_io import list_available_dates, load_date_sample, load_static_fields
from .features import (
    FEATURE_NAMES,
    NUM_FEATURES,
    build_feature_cube,
    build_feature_matrix_from_cube,
    compute_error_targets,
    forecast_valid_time,
)

logger = logging.getLogger("ml.train_lgbm")

DEFAULT_SEED = 42


def _build_tabular_split(
    dates: list[date],
    *,
    elevation_m: np.ndarray,
    land_sea_mask: np.ndarray,
    points_per_day_lead: int,
    seed: int,
    data_dir: Path = GFS_ERA5_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Streams per-date samples into compact pre-allocated float32 arrays (X, y_t2m, y_wind, weights)
    by deterministically subsampling `points_per_day_lead` grid points per (date, lead).
    Keeps RAM < 450 MB even for 273 train days x 6 leads!
    """
    n_grid = BOX_HEIGHT * BOX_WIDTH
    k = min(int(points_per_day_lead), n_grid)
    total_rows = len(dates) * len(LEAD_HOURS) * k

    X = np.empty((total_rows, NUM_FEATURES), dtype=np.float32)
    y_t2m = np.empty(total_rows, dtype=np.float32)
    y_wind = np.empty(total_rows, dtype=np.float32)
    w_flat = box_area_weights().astype(np.float32).ravel()
    sample_weights = np.empty(total_rows, dtype=np.float32)

    lat2d = np.broadcast_to(box_lats_deg()[:, None], (BOX_HEIGHT, BOX_WIDTH))
    lon2d = np.broadcast_to(box_lons_deg()[None, :], (BOX_HEIGHT, BOX_WIDTH))
    rng = np.random.default_rng(seed)

    cursor = 0
    for d in dates:
        sample = load_date_sample(d, data_dir=data_dir)
        d_str = d.isoformat()
        for l_idx, lh in enumerate(sample.lead_hours):
            if lh not in LEAD_HOURS:
                continue
            vt = forecast_valid_time(d_str, lh, INIT_CYCLE_UTC)
            cube = build_feature_cube(
                gfs_t2m_c=sample.gfs_t2m_c[l_idx],
                gfs_u10=sample.gfs_u10[l_idx],
                gfs_v10=sample.gfs_v10[l_idx],
                gfs_mslp_hpa=sample.gfs_mslp_hpa[l_idx],
                lead_hour=lh,
                valid_time_utc=vt,
                elevation_m=elevation_m,
                land_sea_mask=land_sea_mask,
                lat2d=lat2d,
                lon2d=lon2d,
            )
            targets = compute_error_targets(
                era5_t2m_c=sample.era5_t2m_c[l_idx],
                era5_wind_ms=sample.era5_wind_ms[l_idx],
                gfs_t2m_c=sample.gfs_t2m_c[l_idx],
                gfs_wind_ms=sample.gfs_wind_ms[l_idx],
            )
            idx = np.arange(n_grid) if k >= n_grid else rng.choice(n_grid, size=k, replace=False)
            X[cursor : cursor + k] = build_feature_matrix_from_cube(cube, idx)
            y_t2m[cursor : cursor + k] = targets["t2m"].ravel()[idx]
            y_wind[cursor : cursor + k] = targets["wind"].ravel()[idx]
            sample_weights[cursor : cursor + k] = w_flat[idx]
            cursor += k

    return X[:cursor], y_t2m[:cursor], y_wind[:cursor], sample_weights[:cursor]


def _downsample_curve(values: list[float], max_points: int = 60) -> list[dict[str, float]]:
    if not values:
        return []
    n = len(values)
    step = max(1, n // max_points)
    indices = list(range(0, n, step))
    if indices[-1] != n - 1:
        indices.append(n - 1)
    return [{"step": int(i + 1), "rmse": round(float(values[i]), 5)} for i in indices]


def train_lightgbm_models(
    *,
    train_pts_per_day_lead: int = 1200,
    val_pts_per_day_lead: int = 2000,
    num_boost_round: int = 1200,
    early_stopping_rounds: int = 50,
    seed: int = DEFAULT_SEED,
    data_dir: Path = GFS_ERA5_DIR,
    artifacts_dir: Path = ML_ARTIFACTS_DIR,
) -> dict[str, Any]:
    started = time.perf_counter()
    splits = list_available_dates(data_dir=data_dir)
    train_dates, val_dates, test_dates = splits["train"], splits["val"], splits["test"]
    if not train_dates or not val_dates:
        raise RuntimeError(f"Insufficient dataset splits: train={len(train_dates)}, val={len(val_dates)}")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    elev, lsm = load_static_fields(STATIC_FIELDS_PATH)

    # Also fit & save the climatological bias baseline on the exact same training dates
    logger.info("Fitting climatological bias baseline on %d train dates...", len(train_dates))
    clim_model = fit_and_save_climatological_bias(train_dates, data_dir=data_dir, artifacts_dir=artifacts_dir)

    logger.info(
        "Building LightGBM tabular splits: train=%d dates (%d pts/day/lead), val=%d dates (%d pts/day/lead)...",
        len(train_dates),
        train_pts_per_day_lead,
        len(val_dates),
        val_pts_per_day_lead,
    )
    X_train, y_t2m_tr, y_wind_tr, w_tr = _build_tabular_split(
        train_dates,
        elevation_m=elev,
        land_sea_mask=lsm,
        points_per_day_lead=train_pts_per_day_lead,
        seed=seed,
        data_dir=data_dir,
    )
    X_val, y_t2m_va, y_wind_va, w_va = _build_tabular_split(
        val_dates,
        elevation_m=elev,
        land_sea_mask=lsm,
        points_per_day_lead=val_pts_per_day_lead,
        seed=seed + 101,
        data_dir=data_dir,
    )
    logger.info("Tabular shapes: X_train=%s (%.1f MB), X_val=%s (%.1f MB)", X_train.shape, X_train.nbytes / 1e6, X_val.shape, X_val.nbytes / 1e6)

    params: dict[str, Any] = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 120,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": max(1, (os.cpu_count() or 4) - 1),
        "seed": seed,
        "feature_fraction_seed": seed + 1,
        "bagging_seed": seed + 2,
        "deterministic": True,
        "verbose": -1,
    }

    per_var_results: dict[str, Any] = {}
    targets_map = {
        "t2m": (y_t2m_tr, y_t2m_va),
        "wind": (y_wind_tr, y_wind_va),
    }

    for var in TARGET_VARIABLES:
        t_v0 = time.perf_counter()
        y_tr, y_va = targets_map[var]
        raw_val_rmse = float(np.sqrt(np.average(y_va * y_va, weights=w_va)))

        dtrain = lgb.Dataset(X_train, label=y_tr, weight=w_tr, feature_name=list(FEATURE_NAMES), free_raw_data=False)
        dval = lgb.Dataset(X_val, label=y_va, weight=w_va, feature_name=list(FEATURE_NAMES), reference=dtrain, free_raw_data=False)

        evals_result: dict[str, dict[str, list[float]]] = {}
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dtrain, dval],
            valid_names=["train", "val"],
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
                lgb.record_evaluation(evals_result),
                lgb.log_evaluation(period=200),
            ],
        )

        model_path = artifacts_dir / f"lgbm_{var}.txt"
        tmp_path = model_path.with_name(f".{model_path.stem}.tmp.{os.getpid()}.txt")
        booster.save_model(str(tmp_path), num_iteration=booster.best_iteration)
        os.replace(tmp_path, model_path)

        val_pred = booster.predict(X_val, num_iteration=booster.best_iteration).astype(np.float32)
        val_rmse = float(np.sqrt(np.average((y_va - val_pred) ** 2, weights=w_va)))
        val_mae = float(np.average(np.abs(y_va - val_pred), weights=w_va))

        gains = booster.feature_importance(importance_type="gain").astype(np.float64)
        splits_imp = booster.feature_importance(importance_type="split").astype(np.int64)
        gain_sum = float(np.sum(gains)) or 1.0
        feat_imp = sorted(
            [
                {
                    "feature": FEATURE_NAMES[i],
                    "gainPct": round(100.0 * float(gains[i]) / gain_sum, 2),
                    "splits": int(splits_imp[i]),
                }
                for i in range(NUM_FEATURES)
            ],
            key=lambda r: r["gainPct"],
            reverse=True,
        )

        train_curve = evals_result.get("train", {}).get("rmse", [])
        val_curve = evals_result.get("val", {}).get("rmse", [])
        var_sec = time.perf_counter() - t_v0

        per_var_results[var] = {
            "modelPath": str(model_path.name),
            "bestIteration": int(booster.best_iteration),
            "rawGfsValRmse": round(raw_val_rmse, 4),
            "valRmse": round(val_rmse, 4),
            "valMae": round(val_mae, 4),
            "valRmseGainPct": round(100.0 * (raw_val_rmse - val_rmse) / max(raw_val_rmse, 1e-6), 2),
            "trainTimeSec": round(var_sec, 1),
            "featureImportance": feat_imp,
            "learningCurve": {
                "train": _downsample_curve(train_curve),
                "val": _downsample_curve(val_curve),
            },
        }
        logger.info(
            "LightGBM [%s] done in %.1fs: best_iter=%d, raw_val_rmse=%.4f -> lgbm_val_rmse=%.4f (%+.2f%%)",
            var,
            var_sec,
            booster.best_iteration,
            raw_val_rmse,
            val_rmse,
            100.0 * (val_rmse - raw_val_rmse) / max(raw_val_rmse, 1e-6),
        )
        del dtrain, dval, booster, val_pred
        gc.collect()

    total_sec = time.perf_counter() - started
    card = {
        "model": "lightgbm",
        "modelType": "LightGBM GBDT (CPU, one regressor per variable)",
        "createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trainingPeriod": [train_dates[0].isoformat(), train_dates[-1].isoformat()],
        "validationPeriod": [val_dates[0].isoformat(), val_dates[-1].isoformat()],
        "testPeriodUntouched": [test_dates[0].isoformat(), test_dates[-1].isoformat()] if test_dates else None,
        "splitDateCounts": {"train": len(train_dates), "val": len(val_dates), "test": len(test_dates)},
        "trainRows": int(X_train.shape[0]),
        "valRows": int(X_val.shape[0]),
        "features": list(FEATURE_NAMES),
        "dataSources": ["NOAA GFS 0.5° (00Z)", "ERA5 Reanalysis (Earthmover AWS / Google ARCO-ERA5)"],
        "gfsDriftNotes": list(GFS_DRIFT_NOTES),
        "hyperparameters": {
            **params,
            "num_boost_round": num_boost_round,
            "early_stopping_rounds": early_stopping_rounds,
            "train_pts_per_day_lead": train_pts_per_day_lead,
            "val_pts_per_day_lead": val_pts_per_day_lead,
        },
        "seed": seed,
        "totalTrainTimeSec": round(total_sec, 1),
        "climBaselineDates": clim_model.n_train_dates,
        "variables": per_var_results,
    }

    card_path = artifacts_dir / "lgbm_card.json"
    tmp_card = card_path.with_name(f".{card_path.stem}.tmp.{os.getpid()}.json")
    tmp_card.write_text(json.dumps(card, indent=2), encoding="utf-8")
    os.replace(tmp_card, card_path)
    logger.info("Saved LightGBM model card -> %s (total %.1fs)", card_path, total_sec)
    return card


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="Train CPU LightGBM bias-correction models for SE Asia")
    parser.add_argument("--train-pts", type=int, default=1200, help="Subsampled grid points per day/lead for training")
    parser.add_argument("--val-pts", type=int, default=2000, help="Subsampled grid points per day/lead for validation")
    parser.add_argument("--rounds", type=int, default=1200, help="Max boosting rounds")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    card = train_lightgbm_models(
        train_pts_per_day_lead=args.train_pts,
        val_pts_per_day_lead=args.val_pts,
        num_boost_round=args.rounds,
        seed=args.seed,
    )
    print(json.dumps({k: v for k, v in card.items() if k != "variables"}, indent=2))
    for var, info in card["variables"].items():
        print(f"  {var}: raw_val_rmse={info['rawGfsValRmse']} -> lgbm_val_rmse={info['valRmse']} (gain {info['valRmseGainPct']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
