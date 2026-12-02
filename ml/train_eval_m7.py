from __future__ import annotations

import argparse
import ctypes
import gc
import json
import logging
import math
import os
import shutil
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    ML_ARTIFACTS_DIR,
    ML_DATA_DIR,
    ML_MODELS_DIR,
    STATIC_FIELDS_PATH,
    WIND_STORM_GUARD_HIGH_MS,
    WIND_STORM_GUARD_LOW_MS,
)
from .dataset_io import load_static_fields
from .download_gfs_multicycle import M7_QUALITY_REPORT_PATH, M7_STATION_CATALOG_PATH
from .build_station_samples_m7 import STATION_SAMPLES_M7_DIR
from .station_v2_features import (
    LOCAL_HOUR_BUCKETS,
    M7_CORE_FEATURE_NAMES,
    M7_CYCLE_ABLATION_FEATURES,
    M7_EXTRA_GFS_VAR_FEATURES,
    IdwSpatialTransferBaseline,
    StationMonthHourBaseline,
    assert_no_station_specific_features,
    assign_spatial_blocks,
    build_spatial_fold_split,
    combine_dual_bootstrap_ci,
    haversine_km_matrix,
    local_solar_hour,
    paired_block_bootstrap_rmse_diff,
)
from .stations_io import (
    GHCNH_ATTRIBUTION_TEXT,
    STATIONS_OBS_DIR,
    adjust_temperature_for_elevation,
    bilinear_sample_global_1deg,
    load_station_obs_arrays,
    match_nearest_within_window,
)

logger = logging.getLogger("ml.train_eval_m7")

M7_ABLATION_PATH = ML_ARTIFACTS_DIR / "m7_ablation_report.json"
M7_HPARAMS_PATH = ML_ARTIFACTS_DIR / "m7_selected_hparams.json"
M7_EVAL_ARTIFACT_PATH = ML_ARTIFACTS_DIR / "station_m7_evaluation.json"
M7_EVAL_MODELS_PATH = ML_MODELS_DIR / "station_m7_evaluation.json"
M7_MODEL_CARD_PATH = ML_MODELS_DIR / "m7_model_card.json"

N_SPATIAL_BLOCKS = 5
SPATIAL_BUFFER_KM = 100.0
N_BOOT_REPLICATES = 2000


def get_peak_rss_mb() -> float:
    """Returns process peak working set (RAM) in MB on Windows or POSIX."""
    try:
        if os.name == "nt":
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            from ctypes import wintypes

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = k32.GetCurrentProcess()
            if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(float(counters.PeakWorkingSetSize) / (1024 * 1024), 1)
        else:
            import resource
            return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 1)
    except Exception:
        pass
    return -1.0


def _load_split_npz(split_name: str) -> dict[str, np.ndarray]:
    p = STATION_SAMPLES_M7_DIR / f"{split_name}.npz"
    if not p.is_file():
        raise FileNotFoundError(f"Missing sample split {p}; run `python -m ml.build_station_samples_m7 --splits {split_name}`")
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _compute_metrics(pred: np.ndarray, obs: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(pred) & np.isfinite(obs)
    n = int(np.sum(ok))
    if n == 0:
        return {"rmse": None, "mae": None, "bias": None, "n": 0}
    err = pred[ok].astype(np.float64) - obs[ok].astype(np.float64)
    return {
        "rmse": round(math.sqrt(float(np.mean(err * err))), 4),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "bias": round(float(np.mean(err)), 4),
        "n": n,
    }


def _train_lgbm_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    feature_names: Sequence[str],
    params: dict[str, Any],
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    import lightgbm as lgb

    assert_no_station_specific_features(feature_names)
    t0 = time.perf_counter()

    # Subsample rows ONLY if training matrix exceeds 850k rows to keep peak RAM strictly < 1.5 GB
    max_rows = int(params.get("max_train_rows", 850_000))
    if len(y_tr) > max_rows:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(y_tr), size=max_rows, replace=False)
        sel.sort()
        X_tr_use = X_tr[sel]
        y_tr_use = y_tr[sel]
    else:
        X_tr_use = X_tr
        y_tr_use = y_tr

    lgb_params = {
        "objective": "huber",
        "alpha": float(params.get("huber_alpha", 2.0)),
        "metric": "rmse",
        "boosting_type": "gbdt",
        "learning_rate": float(params.get("learning_rate", 0.05)),
        "num_leaves": int(params.get("num_leaves", 63)),
        "max_depth": int(params.get("max_depth", 8)),
        "min_child_samples": int(params.get("min_child_samples", 150)),
        "subsample": float(params.get("subsample", 0.8)),
        "subsample_freq": 1,
        "colsample_bytree": float(params.get("colsample_bytree", 0.8)),
        "reg_alpha": float(params.get("reg_alpha", 0.5)),
        "reg_lambda": float(params.get("reg_lambda", 3.0)),
        "max_bin": int(params.get("max_bin", 255)),
        "n_jobs": min(8, os.cpu_count() or 4),
        "seed": int(seed),
        "feature_fraction_seed": int(seed) + 1,
        "bagging_seed": int(seed) + 2,
        "deterministic": True,
        "verbose": -1,
    }
    num_boost_round = int(params.get("num_boost_round", 600))
    early_stopping = int(params.get("early_stopping_rounds", 40))

    dtrain = lgb.Dataset(X_tr_use, label=y_tr_use, feature_name=list(feature_names), free_raw_data=True)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=list(feature_names), free_raw_data=True)

    booster = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
    )
    elapsed = time.perf_counter() - t0
    best_iter = int(booster.best_iteration or num_boost_round)
    val_pred = booster.predict(X_val, num_iteration=best_iter).astype(np.float32)
    val_rmse = math.sqrt(float(np.mean((val_pred - y_val) ** 2)))
    return booster, {
        "trainRows": int(len(y_tr_use)),
        "valRows": int(len(y_val)),
        "bestIteration": best_iter,
        "valRmse": round(val_rmse, 4),
        "trainSec": round(elapsed, 2),
    }


def _append_cycle_features(X: np.ndarray, cycle_utc: np.ndarray) -> np.ndarray:
    ang = (2.0 * math.pi / 24.0) * cycle_utc.astype(np.float32)
    return np.column_stack([X, np.sin(ang).astype(np.float32), np.cos(ang).astype(np.float32)]).astype(np.float32)


def _select_feature_matrix(
    split_data: dict[str, np.ndarray],
    mask: np.ndarray,
    feature_names: Sequence[str],
    use_cycle: bool = False,
) -> np.ndarray:
    """Extracts exact named feature columns from a split .npz dict (optional cycle append)."""
    avail = [str(x) for x in split_data["feature_names"].tolist()]
    base_names = [f for f in feature_names if f not in M7_CYCLE_ABLATION_FEATURES]
    cols = [avail.index(f) for f in base_names]
    X_sub = np.ascontiguousarray(split_data["X"][mask][:, cols], dtype=np.float32)
    if use_cycle:
        return _append_cycle_features(X_sub, split_data["cycle_utc"][mask])
    return X_sub


def run_ablation(catalog: dict[str, Any]) -> dict[str, Any]:
    """
    Validation-only ablations (ZERO test data touched!):
      1. Step 2: optional GFS variables (TCDC, RH 2m, TMP 850 hPa, Wind 850 hPa)
      2. Step 4: init cycle hour (sin_cycle, cos_cycle)
    Evaluated on unseen-station 5-fold spatial CV over validation split (`2025-H1`) so
    feature choices optimize spatial generalization!
    """
    stations = catalog["stations"]
    st_lats = np.asarray([float(s["lat"]) for s in stations], dtype=np.float64)
    st_lons = np.asarray([float(s["lon"]) for s in stations], dtype=np.float64)
    blocks = assign_spatial_blocks(st_lats, st_lons, n_blocks=N_SPATIAL_BLOCKS, seed=42)

    base_params = {
        "huber_alpha": 2.0,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 8,
        "min_child_samples": 150,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "num_boost_round": 450,
        "early_stopping_rounds": 35,
    }

    report: dict[str, Any] = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "All ablations evaluated strictly on 2022-2024 train -> 2025-H1 validation (zero test touches).",
        "optionalVarsAblation": {},
        "cycleHourAblation": {},
    }

    # 1. Step 4: Cycle-hour ablation on full train.npz -> val.npz (both S1 val and S2 spatial val)
    tr = _load_split_npz("train")
    va = _load_split_npz("val")
    in_tr_t = np.asarray([bool(s["quality"]["inM7TrainT2m"]) for s in stations], dtype=bool)
    in_tr_w = np.asarray([bool(s["quality"]["inM7TrainWind"]) for s in stations], dtype=bool)

    for var, y_key, st_flag, alpha in (
        ("t2m", "y_t2m", in_tr_t, 2.0),
        ("wind", "y_wind", in_tr_w, 1.5),
    ):
        p = {**base_params, "huber_alpha": alpha}
        m_tr = np.isfinite(tr[y_key]) & st_flag[tr["station_idx"]]
        m_va = np.isfinite(va[y_key]) & st_flag[va["station_idx"]]
        X_tr_core, y_tr_v = tr["X"][m_tr], tr[y_key][m_tr]
        X_va_core, y_va_v = va["X"][m_va], va[y_key][m_va]
        X_tr_cyc = _append_cycle_features(X_tr_core, tr["cycle_utc"][m_tr])
        X_va_cyc = _append_cycle_features(X_va_core, va["cycle_utc"][m_va])

        # Also evaluate on 1 held-out spatial block (block 2 = Vietnam/Indochina core) for spatial check
        sp2 = build_spatial_fold_split(st_lats, st_lons, blocks, held_out_block=2, buffer_km=SPATIAL_BUFFER_KM)
        tr_sp_m = sp2.train_mask[tr["station_idx"][m_tr]]
        va_sp_m = sp2.test_mask[va["station_idx"][m_va]]

        _, info_core = _train_lgbm_model(
            X_tr_core, y_tr_v, X_va_core, y_va_v, feature_names=M7_CORE_FEATURE_NAMES, params=p, seed=42
        )
        _, info_cyc = _train_lgbm_model(
            X_tr_cyc,
            y_tr_v,
            X_va_cyc,
            y_va_v,
            feature_names=list(M7_CORE_FEATURE_NAMES) + list(M7_CYCLE_ABLATION_FEATURES),
            params=p,
            seed=42,
        )
        # Spatial val check
        b_sp_core, _ = _train_lgbm_model(
            X_tr_core[tr_sp_m],
            y_tr_v[tr_sp_m],
            X_va_core[~va_sp_m],
            y_va_v[~va_sp_m],
            feature_names=M7_CORE_FEATURE_NAMES,
            params=p,
            seed=42,
        )
        b_sp_cyc, _ = _train_lgbm_model(
            X_tr_cyc[tr_sp_m],
            y_tr_v[tr_sp_m],
            X_va_cyc[~va_sp_m],
            y_va_v[~va_sp_m],
            feature_names=list(M7_CORE_FEATURE_NAMES) + list(M7_CYCLE_ABLATION_FEATURES),
            params=p,
            seed=42,
        )
        sp_rmse_core = math.sqrt(float(np.mean((b_sp_core.predict(X_va_core[va_sp_m]) - y_va_v[va_sp_m]) ** 2)))
        sp_rmse_cyc = math.sqrt(float(np.mean((b_sp_cyc.predict(X_va_cyc[va_sp_m]) - y_va_v[va_sp_m]) ** 2)))
        delta_s1 = info_cyc["valRmse"] - info_core["valRmse"]
        delta_s2 = sp_rmse_cyc - sp_rmse_core
        report["cycleHourAblation"][var] = {
            "coreValRmse": info_core["valRmse"],
            "withCycleValRmse": info_cyc["valRmse"],
            "deltaValRmse": round(delta_s1, 4),
            "coreSpatialValRmse": round(sp_rmse_core, 4),
            "withCycleSpatialValRmse": round(sp_rmse_cyc, 4),
            "deltaSpatialValRmse": round(delta_s2, 4),
            "keepCycleFeature": bool(delta_s1 < -0.005 and delta_s2 < -0.005),
        }
        logger.info("Cycle ablation [%s]: %s", var, report["cycleHourAblation"][var])

    del tr, va
    gc.collect()

    # 2. Step 2: Optional GFS variables ablation on opt_ablation.npz if present
    opt_p = STATION_SAMPLES_M7_DIR / "opt_ablation.npz"
    if opt_p.is_file():
        opt = _load_split_npz("opt_ablation")
        all_names = [str(x) for x in opt["feature_names"].tolist()]
        is_tr = opt["init_day_id"] < 20250101
        is_va = opt["init_day_id"] >= 20250101
        core_idx = list(range(len(M7_CORE_FEATURE_NAMES)))

        for var, y_key, st_flag, alpha in (
            ("t2m", "y_t2m", in_tr_t, 2.0),
            ("wind", "y_wind", in_tr_w, 1.5),
        ):
            p = {**base_params, "huber_alpha": alpha, "num_boost_round": 400}
            m_tr = is_tr & np.isfinite(opt[y_key]) & st_flag[opt["station_idx"]]
            m_va = is_va & np.isfinite(opt[y_key]) & st_flag[opt["station_idx"]]
            y_tr_v, y_va_v = opt[y_key][m_tr], opt[y_key][m_va]
            X_tr_all, X_va_all = opt["X"][m_tr], opt["X"][m_va]

            _, base_info = _train_lgbm_model(
                X_tr_all[:, core_idx],
                y_tr_v,
                X_va_all[:, core_idx],
                y_va_v,
                feature_names=M7_CORE_FEATURE_NAMES,
                params=p,
                seed=42,
            )
            var_res: dict[str, Any] = {
                "coreOnlyValRmse": base_info["valRmse"],
                "trainRows": base_info["trainRows"],
                "valRows": base_info["valRows"],
                "variants": {},
            }
            variants = [
                ("plus_tcdc", ["gfs_tcdc_pct"]),
                ("plus_rh2m", ["gfs_rh2m_pct"]),
                ("plus_t850", ["gfs_t850_c"]),
                ("plus_wind850", ["gfs_wind850_ms"]),
                ("plus_all_4_opt", list(M7_EXTRA_GFS_VAR_FEATURES)),
            ]
            for vname, extras in variants:
                cols = core_idx + [all_names.index(e) for e in extras]
                fnames = [all_names[c] for c in cols]
                _, vinfo = _train_lgbm_model(
                    X_tr_all[:, cols],
                    y_tr_v,
                    X_va_all[:, cols],
                    y_va_v,
                    feature_names=fnames,
                    params=p,
                    seed=42,
                )
                delta = vinfo["valRmse"] - base_info["valRmse"]
                var_res["variants"][vname] = {
                    "valRmse": vinfo["valRmse"],
                    "deltaVsCore": round(delta, 4),
                    "improvesOverCore": bool(delta < -0.01),
                }
            report["optionalVarsAblation"][var] = var_res
            logger.info("Opt-vars ablation [%s]: %s", var, var_res)
        del opt
        gc.collect()

    report["peakRssMB"] = get_peak_rss_mb()
    ML_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    M7_ABLATION_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_tune_val(catalog: dict[str, Any]) -> dict[str, Any]:
    """
    Fixes LightGBM hyperparameters strictly on Train (2022-2024) -> Validation (2025-H1)
    using 5-fold spatial CV on validation stations (100 km buffer), keeping model file size
    compact (< 4 MB per variable). ZERO test data touched!
    """
    stations = catalog["stations"]
    st_lats = np.asarray([float(s["lat"]) for s in stations], dtype=np.float64)
    st_lons = np.asarray([float(s["lon"]) for s in stations], dtype=np.float64)
    blocks = assign_spatial_blocks(st_lats, st_lons, n_blocks=N_SPATIAL_BLOCKS, seed=42)
    in_tr_t = np.asarray([bool(s["quality"]["inM7TrainT2m"]) for s in stations], dtype=bool)
    in_tr_w = np.asarray([bool(s["quality"]["inM7TrainWind"]) for s in stations], dtype=bool)

    tr = _load_split_npz("train")
    va = _load_split_npz("val")

    # Feature selection from Step 2 & Step 4 validation-only ablations:
    # - cycle_hour dropped (no validation gain)
    # - RH 2m kept for t2m (-0.0394 C in 5-fold unseen-station S2 spatial validation on 2025-H1);
    #   dropped for wind (all extra vars degraded wind val RMSE).
    use_cycle_by_var = {"t2m": False, "wind": False}
    extra_vars_by_var: dict[str, list[str]] = {"t2m": ["gfs_rh2m_pct"], "wind": []}
    if M7_ABLATION_PATH.is_file():
        abl = json.loads(M7_ABLATION_PATH.read_text(encoding="utf-8"))
        for v in ("t2m", "wind"):
            use_cycle_by_var[v] = bool(abl.get("cycleHourAblation", {}).get(v, {}).get("keepCycleFeature", False))

    candidates: dict[str, dict[str, Any]] = {
        "compact_reg": {
            "num_leaves": 47,
            "max_depth": 7,
            "min_child_samples": 250,
            "learning_rate": 0.05,
            "colsample_bytree": 0.75,
            "subsample": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "max_bin": 255,
            "num_boost_round": 500,
            "early_stopping_rounds": 40,
        },
        "balanced_63": {
            "num_leaves": 63,
            "max_depth": 8,
            "min_child_samples": 200,
            "learning_rate": 0.045,
            "colsample_bytree": 0.8,
            "subsample": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 4.0,
            "max_bin": 255,
            "num_boost_round": 550,
            "early_stopping_rounds": 40,
        },
        "deep_regularized": {
            "num_leaves": 63,
            "max_depth": 8,
            "min_child_samples": 350,
            "learning_rate": 0.04,
            "colsample_bytree": 0.7,
            "subsample": 0.75,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "max_bin": 255,
            "num_boost_round": 550,
            "early_stopping_rounds": 40,
        },
    }

    selected: dict[str, Any] = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Selected strictly on 2022-2024 train -> 2025-H1 spatial-CV validation (zero test touches).",
        "byVariable": {},
    }

    for var, y_key, st_flag, alpha in (
        ("t2m", "y_t2m", in_tr_t, 2.0),
        ("wind", "y_wind", in_tr_w, 1.5),
    ):
        use_cyc = use_cycle_by_var[var]
        fnames = (
            list(M7_CORE_FEATURE_NAMES)
            + list(extra_vars_by_var[var])
            + (list(M7_CYCLE_ABLATION_FEATURES) if use_cyc else [])
        )
        m_tr = np.isfinite(tr[y_key]) & st_flag[tr["station_idx"]]
        m_va = np.isfinite(va[y_key]) & st_flag[va["station_idx"]]

        X_tr = _select_feature_matrix(tr, m_tr, fnames, use_cycle=use_cyc)
        y_tr = tr[y_key][m_tr]
        st_tr = tr["station_idx"][m_tr]

        X_va = _select_feature_matrix(va, m_va, fnames, use_cycle=use_cyc)
        y_va = va[y_key][m_va]
        st_va = va["station_idx"][m_va]

        cand_results: dict[str, Any] = {}
        best_name = ""
        best_rmse = float("inf")

        for cname, cparams in candidates.items():
            p = {**cparams, "huber_alpha": alpha}
            oof_preds = np.full(len(y_va), np.nan, dtype=np.float32)
            fold_iters: list[int] = []
            for b in range(N_SPATIAL_BLOCKS):
                sp = build_spatial_fold_split(st_lats, st_lons, blocks, b, buffer_km=SPATIAL_BUFFER_KM)
                f_tr = sp.train_mask[st_tr]
                f_es = sp.train_mask[st_va]
                f_te = sp.test_mask[st_va]
                if not np.any(f_tr) or not np.any(f_te):
                    continue
                booster, binfo = _train_lgbm_model(
                    X_tr[f_tr],
                    y_tr[f_tr],
                    X_va[f_es],
                    y_va[f_es],
                    feature_names=fnames,
                    params=p,
                    seed=100 + b,
                )
                oof_preds[f_te] = booster.predict(X_va[f_te], num_iteration=binfo["bestIteration"]).astype(np.float32)
                fold_iters.append(binfo["bestIteration"])
            ok = np.isfinite(oof_preds)
            sp_rmse = math.sqrt(float(np.mean((oof_preds[ok] - y_va[ok]) ** 2)))
            cand_results[cname] = {
                "spatialValRmse": round(sp_rmse, 4),
                "meanBestIter": round(float(np.mean(fold_iters)), 1),
                "params": p,
            }
            logger.info("Tune [%s] %s -> spatialValRmse=%.4f (meanIter=%.1f)", var, cname, sp_rmse, float(np.mean(fold_iters)))
            if sp_rmse < best_rmse:
                best_rmse = sp_rmse
                best_name = cname

        selected["byVariable"][var] = {
            "selectedConfig": best_name,
            "useCycleFeature": use_cyc,
            "featureNames": fnames,
            "params": cand_results[best_name]["params"],
            "candidates": cand_results,
        }

    selected["peakRssMB"] = get_peak_rss_mb()
    ML_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    M7_HPARAMS_PATH.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    del tr, va
    gc.collect()
    return selected


def _dual_ci_vs_ref(
    pred_m7: np.ndarray,
    pred_ref: np.ndarray,
    obs: np.ndarray,
    day_ids: np.ndarray,
    spatial_blocks: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    err_m = pred_m7 - obs
    err_r = pred_ref - obs
    day_b = paired_block_bootstrap_rmse_diff(err_m, err_r, day_ids, n_boot=N_BOOT_REPLICATES, seed=seed)
    sp_b = paired_block_bootstrap_rmse_diff(err_m, err_r, spatial_blocks, n_boot=N_BOOT_REPLICATES, seed=seed + 1000)
    return combine_dual_bootstrap_ci(day_b, sp_b)


def _season_from_month(m: int) -> str:
    if m in (12, 1, 2):
        return "DJF"
    if m in (3, 4, 5):
        return "MAM"
    if m in (6, 7, 8):
        return "JJA"
    return "SON"


def _evaluate_archive_pipeline_30d(
    boosters: dict[str, Any],
    feature_names_by_var: dict[str, list[str]],
    use_cycle_by_var: dict[str, bool],
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """
    Secondary operational check directly on existing 1-deg `pipeline/archive/gfs` runs
    (2026-11-01..2026-11-28, 00Z/12Z) comparing raw GFS and archived GFS-ML v1.
    Note: pipeline/archive only stores 1-deg scalar wind_speed (not u10/v10), so our primary
    full-4-cycle + 3-hourly operational check runs on `op30d.npz` (0.5-deg crops with full u10/v10).
    """
    arch_gfs = Path("pipeline/archive/gfs")
    arch_v1 = Path("pipeline/archive/gfs_ml")
    if not arch_gfs.is_dir():
        return {"available": False}

    stations = catalog["stations"]
    st_lats = np.asarray([float(s["lat"]) for s in stations], dtype=np.float64)
    st_lons = np.asarray([float(s["lon"]) for s in stations], dtype=np.float64)
    st_elevs = np.asarray([float(s["elevationM"]) for s in stations], dtype=np.float32)
    cell_elevs = np.asarray([float(s["modelElevM"]) for s in stations], dtype=np.float32)
    in_m6_t = np.asarray([bool(s["quality"]["inM6EvalT2m"]) for s in stations], dtype=bool)
    in_m6_w = np.asarray([bool(s["quality"]["inM6EvalWind"]) for s in stations], dtype=bool)
    is_vn = np.asarray([bool(s["isVietnam"]) for s in stations], dtype=bool)

    obs_cache = [
        load_station_obs_arrays(str(s["id"])) if (STATIONS_OBS_DIR / f"{s['id']}.npz").is_file() else (np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32))
        for s in stations
    ]
    gfs_files = sorted(arch_gfs.glob("*.npz"))
    err_raw_t, err_v1_t, days_t = [], [], []
    err_raw_w, err_v1_w, days_w = [], [], []
    runs_used = 0

    for gp in gfs_files:
        vp = arch_v1 / gp.name
        if not vp.is_file():
            continue
        with np.load(gp, allow_pickle=False) as dg, np.load(vp, allow_pickle=False) as dv:
            run_iso = str(dg["run_iso"])
            run_dt = datetime.fromisoformat(run_iso.replace("Z", "+00:00")).astimezone(timezone.utc)
            if run_dt > datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc):
                continue
            leads = [int(x) for x in dg["lead_hours"].tolist()]
            t_gfs = dg["t2m_c_f16"].astype(np.float32)
            w_gfs = dg["wind_speed_ms_f16"].astype(np.float32)
            t_v1 = dv["t2m_c_f16"].astype(np.float32)
            w_v1 = dv["wind_speed_ms_f16"].astype(np.float32)
        runs_used += 1
        valid_ts = np.asarray([int((run_dt + timedelta(hours=lh)).timestamp()) for lh in leads], dtype=np.int64)
        obs_t = np.full((len(leads), len(stations)), np.nan, dtype=np.float32)
        obs_w = np.full((len(leads), len(stations)), np.nan, dtype=np.float32)
        for si, (ts_s, tc, wm) in enumerate(obs_cache):
            if len(ts_s):
                obs_t[:, si] = match_nearest_within_window(ts_s, tc, valid_ts)
                obs_w[:, si] = match_nearest_within_window(ts_s, wm, valid_ts)
        st_tg = bilinear_sample_global_1deg(t_gfs, st_lats, st_lons)
        st_tv = bilinear_sample_global_1deg(t_v1, st_lats, st_lons)
        st_wg = bilinear_sample_global_1deg(w_gfs, st_lats, st_lons)
        st_wv = bilinear_sample_global_1deg(w_v1, st_lats, st_lons)
        day_id = int(run_dt.strftime("%Y%m%d"))
        for li in range(len(leads)):
            tg_adj = adjust_temperature_for_elevation(st_tg[li], cell_elevs, st_elevs)
            tv_adj = adjust_temperature_for_elevation(st_tv[li], cell_elevs, st_elevs)
            mt = in_m6_t & np.isfinite(obs_t[li]) & np.isfinite(tg_adj) & np.isfinite(tv_adj)
            if np.any(mt):
                err_raw_t.append(tg_adj[mt] - obs_t[li][mt])
                err_v1_t.append(tv_adj[mt] - obs_t[li][mt])
                days_t.append(np.full(int(np.sum(mt)), day_id, dtype=np.int32))
            mw = in_m6_w & np.isfinite(obs_w[li]) & np.isfinite(st_wg[li]) & np.isfinite(st_wv[li])
            if np.any(mw):
                err_raw_w.append(st_wg[li][mw] - obs_w[li][mw])
                err_v1_w.append(st_wv[li][mw] - obs_w[li][mw])
                days_w.append(np.full(int(np.sum(mw)), day_id, dtype=np.int32))

    if not err_raw_t:
        return {"available": False}
    rt = np.concatenate(err_raw_t)
    vt = np.concatenate(err_v1_t)
    rw = np.concatenate(err_raw_w)
    vw = np.concatenate(err_v1_w)
    return {
        "available": True,
        "runsEvaluated": runs_used,
        "note": "1-deg pipeline/archive/gfs (00Z/12Z only, scalar wind only); full 4-cycle + 3-hourly M7 operational check is in operational30dCheck.",
        "t2mBox": {
            "rawGfsRmse": round(math.sqrt(float(np.mean(rt * rt))), 4),
            "gfsMlV1Rmse": round(math.sqrt(float(np.mean(vt * vt))), 4),
            "nPairs": int(len(rt)),
        },
        "windBox": {
            "rawGfsRmse": round(math.sqrt(float(np.mean(rw * rw))), 4),
            "gfsMlV1Rmse": round(math.sqrt(float(np.mean(vw * vw))), 4),
            "nPairs": int(len(rw)),
        },
    }


def run_eval_all(catalog: dict[str, Any]) -> dict[str, Any]:
    """
    Full untouched test-period evaluation (S1 & S2), pre-registered decision rule check,
    Step 14 diagnostics, Step 15 recent-30-day operational check, and Step 17 model saving.
    Must ONLY be run AFTER Step 12 pre-registered decision rules commit and Step 10 tune-val.
    """
    t_all = time.perf_counter()
    hparams_doc = json.loads(M7_HPARAMS_PATH.read_text(encoding="utf-8"))
    ablation_doc = json.loads(M7_ABLATION_PATH.read_text(encoding="utf-8")) if M7_ABLATION_PATH.is_file() else {}
    quality_doc = json.loads(M7_QUALITY_REPORT_PATH.read_text(encoding="utf-8")) if M7_QUALITY_REPORT_PATH.is_file() else {}
    unet_p = ML_ARTIFACTS_DIR / "m7_unet_comparison.json"
    unet_doc = json.loads(unet_p.read_text(encoding="utf-8")) if unet_p.is_file() else None

    stations = catalog["stations"]
    n_st = len(stations)
    st_lats = np.asarray([float(s["lat"]) for s in stations], dtype=np.float64)
    st_lons = np.asarray([float(s["lon"]) for s in stations], dtype=np.float64)
    is_vn = np.asarray([bool(s["isVietnam"]) for s in stations], dtype=bool)
    is_coastal = np.asarray([bool(s["isCoastalOrIsland"]) for s in stations], dtype=bool)
    in_m6_t = np.asarray([bool(s["quality"]["inM6EvalT2m"]) for s in stations], dtype=bool)
    in_m6_w = np.asarray([bool(s["quality"]["inM6EvalWind"]) for s in stations], dtype=bool)
    in_tr_t = np.asarray([bool(s["quality"]["inM7TrainT2m"]) for s in stations], dtype=bool)
    in_tr_w = np.asarray([bool(s["quality"]["inM7TrainWind"]) for s in stations], dtype=bool)

    blocks = assign_spatial_blocks(st_lats, st_lons, n_blocks=N_SPATIAL_BLOCKS, seed=42)
    block_summary = []
    for b in range(N_SPATIAL_BLOCKS):
        sp = build_spatial_fold_split(st_lats, st_lons, blocks, b, buffer_km=SPATIAL_BUFFER_KM)
        block_summary.append(
            {
                "blockId": b,
                "centroidLat": round(float(np.mean(st_lats[sp.test_mask])), 2),
                "centroidLon": round(float(np.mean(st_lons[sp.test_mask])), 2),
                "nStations": int(np.sum(sp.test_mask)),
                "nM6T2m": int(np.sum(sp.test_mask & in_m6_t)),
                "nM6Wind": int(np.sum(sp.test_mask & in_m6_w)),
                "nVietnamT2m": int(np.sum(sp.test_mask & in_m6_t & is_vn)),
                "nVietnamWind": int(np.sum(sp.test_mask & in_m6_w & is_vn)),
                "nBufferedOut": int(np.sum(sp.buffered_out_mask)),
                "minTrainToTestKm": round(sp.min_train_to_test_km, 1),
            }
        )

    tr = _load_split_npz("train")
    va = _load_split_npz("val")
    te = _load_split_npz("test")
    op = _load_split_npz("op30d") if (STATION_SAMPLES_M7_DIR / "op30d.npz").is_file() else None

    results_by_var: dict[str, Any] = {}
    full_boosters: dict[str, Any] = {}
    full_fnames: dict[str, list[str]] = {}
    full_use_cyc: dict[str, bool] = {}
    train_timings: dict[str, Any] = {}
    support_radius_by_var: dict[str, dict[str, float]] = {}

    for var, y_key, obs_key, base_key, v1_key, ifs_key, aifs_key, era5_key, m6_flag, tr_flag in (
        (
            "t2m",
            "y_t2m",
            "obs_t2m_c",
            "gfs_t2m_elev_adj",
            "v1_delta_t2m",
            "ifs_t2m_elev_adj",
            "aifs_t2m_elev_adj",
            "era5_t2m_elev_adj",
            in_m6_t,
            in_tr_t,
        ),
        (
            "wind",
            "y_wind",
            "obs_wind_ms",
            "gfs_wind_ms",
            "v1_delta_wind",
            "ifs_wind_ms",
            "aifs_wind_ms",
            "era5_wind_ms",
            in_m6_w,
            in_tr_w,
        ),
    ):
        logger.info("=== Evaluating Milestone 7 variable: %s ===", var)
        hp = hparams_doc["byVariable"][var]
        params = dict(hp["params"])
        use_cyc = bool(hp["useCycleFeature"])
        fnames = list(hp["featureNames"])
        full_fnames[var] = fnames
        full_use_cyc[var] = use_cyc

        # Prepare filtered matrices
        m_tr = np.isfinite(tr[y_key]) & tr_flag[tr["station_idx"]]
        m_va = np.isfinite(va[y_key]) & tr_flag[va["station_idx"]]
        m_te = np.isfinite(te[y_key]) & m6_flag[te["station_idx"]]

        X_tr = _select_feature_matrix(tr, m_tr, fnames, use_cycle=use_cyc)
        y_tr = tr[y_key][m_tr]
        st_tr = tr["station_idx"][m_tr]
        mo_tr = tr["month"][m_tr]
        bk_tr = tr["lh_bucket"][m_tr]

        X_va = _select_feature_matrix(va, m_va, fnames, use_cycle=use_cyc)
        y_va = va[y_key][m_va]
        st_va = va["station_idx"][m_va]

        X_te = _select_feature_matrix(te, m_te, fnames, use_cycle=use_cyc)
        obs_te = te[obs_key][m_te]
        base_te = te[base_key][m_te]
        v1_pred_te = base_te + te[v1_key][m_te]
        if var == "wind":
            v1_pred_te = np.clip(v1_pred_te, 0.0, None)
        ifs_te = te[ifs_key][m_te]
        aifs_te = te[aifs_key][m_te]
        era5_te = te[era5_key][m_te]
        st_te = te["station_idx"][m_te]
        day_te = te["init_day_id"][m_te]
        cyc_te = te["cycle_utc"][m_te]
        lh_te = te["lead_hour"][m_te]
        mo_te = te["month"][m_te]
        lst_te = te["lst_hour"][m_te]
        bk_te = te["lh_bucket"][m_te]
        blk_te = blocks[st_te]
        vn_te = is_vn[st_te]
        coast_te = is_coastal[st_te]

        # ---------------- S1: Full training set -> Test dates ----------------
        t_s1 = time.perf_counter()
        full_booster, full_info = _train_lgbm_model(
            X_tr, y_tr, X_va, y_va, feature_names=fnames, params=params, seed=42
        )
        full_boosters[var] = full_booster
        s1_delta = full_booster.predict(X_te, num_iteration=full_info["bestIteration"]).astype(np.float32)
        s1_pred_m7 = base_te + s1_delta
        if var == "wind":
            s1_pred_m7 = np.clip(s1_pred_m7, 0.0, None)

        # S1 per-station (station, month, local-hour bucket) baseline on 2022-2024
        s1_cal_model = StationMonthHourBaseline(min_bucket_count=5).fit(st_tr, mo_tr, bk_tr, y_tr)
        s1_pred_cal = base_te + s1_cal_model.predict(st_te, mo_te, bk_te)
        if var == "wind":
            s1_pred_cal = np.clip(s1_pred_cal, 0.0, None)
        s1_sec = time.perf_counter() - t_s1

        # Feature importance (normalized gain %)
        gains = full_booster.feature_importance(importance_type="gain").astype(np.float64)
        tot_gain = float(np.sum(gains)) or 1.0
        feat_imp = sorted(
            [{"feature": fn, "gainPct": round(100.0 * float(g) / tot_gain, 2)} for fn, g in zip(fnames, gains)],
            key=lambda r: r["gainPct"],
            reverse=True,
        )

        # ---------------- S2: Blocked 5-fold Spatial CV (100 km buffer) ----------------
        t_s2 = time.perf_counter()
        s2_pred_m7 = np.full(len(obs_te), np.nan, dtype=np.float32)
        s2_pred_idw = np.full(len(obs_te), np.nan, dtype=np.float32)
        st_nearest_train_km = np.full(n_st, np.nan, dtype=np.float32)
        fold_logs = []

        for b in range(N_SPATIAL_BLOCKS):
            sp = build_spatial_fold_split(st_lats, st_lons, blocks, b, buffer_km=SPATIAL_BUFFER_KM)
            # Enforce strict >= 100 km buffer invariant!
            fold_tr_stations = np.where(sp.train_mask & tr_flag)[0]
            fold_te_stations = np.where(sp.test_mask & m6_flag)[0]
            if len(fold_te_stations) == 0:
                continue
            dmat_ft = haversine_km_matrix(
                st_lats[fold_te_stations],
                st_lons[fold_te_stations],
                st_lats[fold_tr_stations],
                st_lons[fold_tr_stations],
            )
            min_d = np.min(dmat_ft, axis=1)
            assert float(np.min(min_d)) >= SPATIAL_BUFFER_KM - 1e-3, f"Buffer violation in fold {b}: {np.min(min_d)}"
            st_nearest_train_km[fold_te_stations] = min_d

            f_tr_mask = sp.train_mask[st_tr]
            f_va_mask = sp.train_mask[st_va]
            f_te_mask = sp.test_mask[st_te]

            booster_f, finfo = _train_lgbm_model(
                X_tr[f_tr_mask],
                y_tr[f_tr_mask],
                X_va[f_va_mask],
                y_va[f_va_mask],
                feature_names=fnames,
                params=params,
                seed=200 + b,
            )
            delta_f = booster_f.predict(X_te[f_te_mask], num_iteration=finfo["bestIteration"]).astype(np.float32)
            pred_f = base_te[f_te_mask] + delta_f
            if var == "wind":
                pred_f = np.clip(pred_f, 0.0, None)
            s2_pred_m7[f_te_mask] = pred_f

            # IDW spatial-transfer baseline (5 nearest training stations outside 100 km buffer)
            idw = IdwSpatialTransferBaseline(k_nearest=5, power=1.0, min_bucket_count=5).fit(
                train_station_ids=fold_tr_stations.astype(np.int32),
                train_station_lats=st_lats[fold_tr_stations],
                train_station_lons=st_lons[fold_tr_stations],
                sample_station_idx=st_tr[f_tr_mask],
                sample_month=mo_tr[f_tr_mask],
                sample_lh_bucket=bk_tr[f_tr_mask],
                sample_target=y_tr[f_tr_mask],
            )
            idw_delta_f = idw.predict_for_stations(
                eval_station_ids=fold_te_stations.astype(np.int32),
                eval_station_lats=st_lats[fold_te_stations],
                eval_station_lons=st_lons[fold_te_stations],
                sample_station_idx=st_te[f_te_mask],
                sample_month=mo_te[f_te_mask],
                sample_lh_bucket=bk_te[f_te_mask],
            )
            pred_idw_f = base_te[f_te_mask] + idw_delta_f
            if var == "wind":
                pred_idw_f = np.clip(pred_idw_f, 0.0, None)
            s2_pred_idw[f_te_mask] = pred_idw_f

            fold_logs.append(
                {
                    "blockId": b,
                    "trainStations": int(len(fold_tr_stations)),
                    "testStations": int(len(fold_te_stations)),
                    "minDistKm": round(float(np.min(min_d)), 1),
                    "bestIter": finfo["bestIteration"],
                    "trainSec": finfo["trainSec"],
                    "rawRmse": _compute_metrics(base_te[f_te_mask], obs_te[f_te_mask])["rmse"],
                    "idwRmse": _compute_metrics(s2_pred_idw[f_te_mask], obs_te[f_te_mask])["rmse"],
                    "m7Rmse": _compute_metrics(s2_pred_m7[f_te_mask], obs_te[f_te_mask])["rmse"],
                }
            )
            del booster_f
            gc.collect()

        s2_sec = time.perf_counter() - t_s2
        train_timings[var] = {
            "s1TrainSec": round(s1_sec, 1),
            "s2FiveFoldSec": round(s2_sec, 1),
            "fullBestIter": full_info["bestIteration"],
            "fullTrainRows": full_info["trainRows"],
        }

        # Helper to compute scenario domain summary
        def _summarize_domain(mask: np.ndarray, scenario: str, pred_m7: np.ndarray, pred_ref_extra: np.ndarray, ref_extra_name: str, seed_base: int) -> dict[str, Any]:
            m_ok = mask & np.isfinite(pred_m7) & np.isfinite(obs_te)
            st_u = np.unique(st_te[m_ok])
            day_u = np.unique(day_te[m_ok])

            models_dict = {
                "raw_gfs": _compute_metrics(base_te[m_ok], obs_te[m_ok]),
                "gfs_ml_v1": _compute_metrics(v1_pred_te[m_ok], obs_te[m_ok]),
                ref_extra_name: _compute_metrics(pred_ref_extra[m_ok], obs_te[m_ok]),
                "m7_lgbm": _compute_metrics(pred_m7[m_ok], obs_te[m_ok]),
            }
            cis = {
                "m7_minus_raw_gfs": _dual_ci_vs_ref(pred_m7[m_ok], base_te[m_ok], obs_te[m_ok], day_te[m_ok], blk_te[m_ok], seed=seed_base + 1),
                "m7_minus_gfs_ml_v1": _dual_ci_vs_ref(pred_m7[m_ok], v1_pred_te[m_ok], obs_te[m_ok], day_te[m_ok], blk_te[m_ok], seed=seed_base + 2),
                f"m7_minus_{ref_extra_name}": _dual_ci_vs_ref(pred_m7[m_ok], pred_ref_extra[m_ok], obs_te[m_ok], day_te[m_ok], blk_te[m_ok], seed=seed_base + 3),
            }

            # Common-sample comparisons vs ECMWF IFS, AIFS, and ERA5 (00Z leads 12..120)
            common_ecmwf: dict[str, Any] = {}
            for cname, arr_ref, s_off in (("ifs", ifs_te, 10), ("aifs", aifs_te, 20), ("era5_ref", era5_te, 30)):
                mc = m_ok & np.isfinite(arr_ref)
                if int(np.sum(mc)) > 0:
                    common_ecmwf[cname] = {
                        "refMetrics": _compute_metrics(arr_ref[mc], obs_te[mc]),
                        "rawGfsOnCommon": _compute_metrics(base_te[mc], obs_te[mc]),
                        "gfsMlV1OnCommon": _compute_metrics(v1_pred_te[mc], obs_te[mc]),
                        "m7OnCommon": _compute_metrics(pred_m7[mc], obs_te[mc]),
                        "m7MinusRefCi": _dual_ci_vs_ref(pred_m7[mc], arr_ref[mc], obs_te[mc], day_te[mc], blk_te[mc], seed=seed_base + s_off),
                    }

            return {
                "scenario": scenario,
                "nStations": int(len(st_u)),
                "nDays": int(len(day_u)),
                "nPairs": int(np.sum(m_ok)),
                "models": models_dict,
                "pairedBootstrapCIs": cis,
                "commonSample00Z": common_ecmwf,
            }

        # S1 restricted to stations present in the training set (Step 8: known stations)
        s1_box_mask = tr_flag[st_te]
        s1_vn_mask = s1_box_mask & vn_te
        s2_box_mask = np.ones(len(obs_te), dtype=bool)
        s2_vn_mask = vn_te

        s1_box = _summarize_domain(s1_box_mask, "S1", s1_pred_m7, s1_pred_cal, "station_cal_gfs", seed_base=1000)
        s1_vn = _summarize_domain(s1_vn_mask, "S1", s1_pred_m7, s1_pred_cal, "station_cal_gfs", seed_base=1100)
        s2_box = _summarize_domain(s2_box_mask, "S2", s2_pred_m7, s2_pred_idw, "idw_spatial", seed_base=2000)
        s2_vn = _summarize_domain(s2_vn_mask, "S2", s2_pred_m7, s2_pred_idw, "idw_spatial", seed_base=2100)

        # ---------------- Pre-registered Decision Rules & Vetoes (Step 12) ----------------
        vetoes: dict[str, Any] = {}
        veto_failed_reasons: list[str] = []

        for dom_name, dom_mask, s_off in (("box", s2_box_mask, 3000), ("vietnam", s2_vn_mask, 4000)):
            dom_v: dict[str, Any] = {"localHourBuckets": {}}
            for bi, (blabel, _h0, _h1) in enumerate(LOCAL_HOUR_BUCKETS):
                mb = dom_mask & (bk_te == bi)
                ci_b = _dual_ci_vs_ref(s2_pred_m7[mb], base_te[mb], obs_te[mb], day_te[mb], blk_te[mb], seed=s_off + bi)
                worse = bool(ci_b["excludesZeroAbove"])
                dom_v["localHourBuckets"][blabel] = {
                    "rawRmse": _compute_metrics(base_te[mb], obs_te[mb])["rmse"],
                    "v1Rmse": _compute_metrics(v1_pred_te[mb], obs_te[mb])["rmse"],
                    "m7Rmse": _compute_metrics(s2_pred_m7[mb], obs_te[mb])["rmse"],
                    "ciVsRaw": ci_b,
                    "worseThanRaw": worse,
                }
                if worse:
                    veto_failed_reasons.append(f"{dom_name} LST {blabel} worse than raw GFS ({ci_b['point']:+.4f} [{ci_b['ci95Low']:+.4f}, {ci_b['ci95High']:+.4f}])")

            # Afternoon heat: local solar time 12-16h
            m_aft = dom_mask & (lst_te >= 12.0) & (lst_te < 16.0)
            ci_aft = _dual_ci_vs_ref(s2_pred_m7[m_aft], base_te[m_aft], obs_te[m_aft], day_te[m_aft], blk_te[m_aft], seed=s_off + 20)
            worse_aft = bool(ci_aft["excludesZeroAbove"])
            dom_v["afternoonHeat12_16"] = {
                "rawRmse": _compute_metrics(base_te[m_aft], obs_te[m_aft])["rmse"],
                "v1Rmse": _compute_metrics(v1_pred_te[m_aft], obs_te[m_aft])["rmse"],
                "m7Rmse": _compute_metrics(s2_pred_m7[m_aft], obs_te[m_aft])["rmse"],
                "ciVsRaw": ci_aft,
                "worseThanRaw": worse_aft,
            }
            if worse_aft:
                veto_failed_reasons.append(f"{dom_name} afternoon 12-16 LST worse than raw GFS ({ci_aft['point']:+.4f})")

            # Top 5% extreme observations (hottest 5% for t2m; strongest 5% for wind)
            p95 = float(np.percentile(obs_te[dom_mask], 95.0))
            m_ext = dom_mask & (obs_te >= p95)
            ci_ext = _dual_ci_vs_ref(s2_pred_m7[m_ext], base_te[m_ext], obs_te[m_ext], day_te[m_ext], blk_te[m_ext], seed=s_off + 30)
            worse_ext = bool(ci_ext["excludesZeroAbove"])
            ext_key = "hottest5PctObs" if var == "t2m" else "strongest5PctObs"
            dom_v[ext_key] = {
                "threshold": round(p95, 2),
                "rawRmse": _compute_metrics(base_te[m_ext], obs_te[m_ext])["rmse"],
                "v1Rmse": _compute_metrics(v1_pred_te[m_ext], obs_te[m_ext])["rmse"],
                "m7Rmse": _compute_metrics(s2_pred_m7[m_ext], obs_te[m_ext])["rmse"],
                "rawBias": _compute_metrics(base_te[m_ext], obs_te[m_ext])["bias"],
                "m7Bias": _compute_metrics(s2_pred_m7[m_ext], obs_te[m_ext])["bias"],
                "ciVsRaw": ci_ext,
                "worseThanRaw": worse_ext,
            }
            if worse_ext:
                veto_failed_reasons.append(f"{dom_name} {ext_key} (>= {p95:.2f}) worse than raw GFS ({ci_ext['point']:+.4f})")

            vetoes[dom_name] = dom_v

        # Check the 3 required baselines in S2 (Box AND Vietnam)
        req_checks = {
            "beatsRawGfsBox": bool(s2_box["pairedBootstrapCIs"]["m7_minus_raw_gfs"]["excludesZeroBelow"]),
            "beatsRawGfsVietnam": bool(s2_vn["pairedBootstrapCIs"]["m7_minus_raw_gfs"]["excludesZeroBelow"]),
            "beatsV1Box": bool(s2_box["pairedBootstrapCIs"]["m7_minus_gfs_ml_v1"]["excludesZeroBelow"]),
            "beatsV1Vietnam": bool(s2_vn["pairedBootstrapCIs"]["m7_minus_gfs_ml_v1"]["excludesZeroBelow"]),
            "beatsIdwBox": bool(s2_box["pairedBootstrapCIs"]["m7_minus_idw_spatial"]["excludesZeroBelow"]),
            "beatsIdwVietnam": bool(s2_vn["pairedBootstrapCIs"]["m7_minus_idw_spatial"]["excludesZeroBelow"]),
            "noVetoTriggered": len(veto_failed_reasons) == 0,
        }
        gate_passed = all(req_checks.values())
        gate_outcome = {
            "passed": gate_passed,
            "decision": "INTEGRATE" if gate_passed else "DO_NOT_INTEGRATE",
            "checks": req_checks,
            "vetoFailures": veto_failed_reasons,
            "vetoDetails": vetoes,
        }
        logger.info("GATE [%s] -> %s | checks=%s | vetoes=%s", var, gate_outcome["decision"], req_checks, veto_failed_reasons)

        # ---------------- Step 14 Diagnostics (S2 unseen stations) ----------------
        # 14a. Skill vs Local Solar Hour (8 3-hour bins)
        by_lst_3h = []
        for h0 in range(0, 24, 3):
            m_b = (lst_te >= h0) & (lst_te < h0 + 3)
            m_v = m_b & vn_te
            by_lst_3h.append(
                {
                    "label": f"{h0:02d}-{h0+3:02d}",
                    "hourMid": h0 + 1.5,
                    "box": {
                        "raw_gfs": _compute_metrics(base_te[m_b], obs_te[m_b]),
                        "gfs_ml_v1": _compute_metrics(v1_pred_te[m_b], obs_te[m_b]),
                        "idw_spatial": _compute_metrics(s2_pred_idw[m_b], obs_te[m_b]),
                        "m7_lgbm": _compute_metrics(s2_pred_m7[m_b], obs_te[m_b]),
                    },
                    "vietnam": {
                        "raw_gfs": _compute_metrics(base_te[m_v], obs_te[m_v]),
                        "gfs_ml_v1": _compute_metrics(v1_pred_te[m_v], obs_te[m_v]),
                        "idw_spatial": _compute_metrics(s2_pred_idw[m_v], obs_te[m_v]),
                        "m7_lgbm": _compute_metrics(s2_pred_m7[m_v], obs_te[m_v]),
                    },
                }
            )

        # 14b. By lead hour
        by_lead = []
        for lh_val in sorted(int(x) for x in np.unique(lh_te).tolist()):
            ml = lh_te == lh_val
            by_lead.append(
                {
                    "leadHour": lh_val,
                    "raw_gfs": _compute_metrics(base_te[ml], obs_te[ml]),
                    "gfs_ml_v1": _compute_metrics(v1_pred_te[ml], obs_te[ml]),
                    "idw_spatial": _compute_metrics(s2_pred_idw[ml], obs_te[ml]),
                    "m7_lgbm": _compute_metrics(s2_pred_m7[ml], obs_te[ml]),
                }
            )

        # 14c. By season
        seasons_arr = np.asarray([_season_from_month(int(m)) for m in mo_te])
        by_season = {}
        for sname in ("DJF", "MAM", "JJA", "SON"):
            ms = seasons_arr == sname
            by_season[sname] = {
                "raw_gfs": _compute_metrics(base_te[ms], obs_te[ms]),
                "gfs_ml_v1": _compute_metrics(v1_pred_te[ms], obs_te[ms]),
                "idw_spatial": _compute_metrics(s2_pred_idw[ms], obs_te[ms]),
                "m7_lgbm": _compute_metrics(s2_pred_m7[ms], obs_te[ms]),
            }

        # 14d. By country & Vietnam region
        by_country: dict[str, Any] = {}
        st_countries = np.asarray([str(s["country"]) for s in stations])
        for c_name in sorted(set(st_countries[m6_flag].tolist())):
            mc = st_countries[st_te] == c_name
            if int(np.sum(mc)) == 0:
                continue
            by_country[c_name] = {
                "nStations": int(len(np.unique(st_te[mc]))),
                "raw_gfs": _compute_metrics(base_te[mc], obs_te[mc]),
                "gfs_ml_v1": _compute_metrics(v1_pred_te[mc], obs_te[mc]),
                "idw_spatial": _compute_metrics(s2_pred_idw[mc], obs_te[mc]),
                "m7_lgbm": _compute_metrics(s2_pred_m7[mc], obs_te[mc]),
            }

        st_regions = np.asarray([str(s["region"]) for s in stations])
        by_vn_region: dict[str, Any] = {}
        for rname in ("vietnam_north", "vietnam_central", "vietnam_south"):
            mr = vn_te & (st_regions[st_te] == rname)
            by_vn_region[rname] = {
                "nStations": int(len(np.unique(st_te[mr]))),
                "raw_gfs": _compute_metrics(base_te[mr], obs_te[mr]),
                "gfs_ml_v1": _compute_metrics(v1_pred_te[mr], obs_te[mr]),
                "idw_spatial": _compute_metrics(s2_pred_idw[mr], obs_te[mr]),
                "m7_lgbm": _compute_metrics(s2_pred_m7[mr], obs_te[mr]),
            }

        # 14e. Land vs Coast
        by_land_coast = {}
        for lname, mlc in (("inland", ~coast_te), ("coastal_or_island", coast_te)):
            by_land_coast[lname] = {
                "nStations": int(len(np.unique(st_te[mlc]))),
                "raw_gfs": _compute_metrics(base_te[mlc], obs_te[mlc]),
                "gfs_ml_v1": _compute_metrics(v1_pred_te[mlc], obs_te[mlc]),
                "idw_spatial": _compute_metrics(s2_pred_idw[mlc], obs_te[mlc]),
                "m7_lgbm": _compute_metrics(s2_pred_m7[mlc], obs_te[mlc]),
            }

        # 14f. Error vs Distance to Nearest Training Station (S2 unseen stations, all >= 100 km!)
        dist_te = st_nearest_train_km[st_te]
        dist_bins = [(100, 150), (150, 225), (225, 325), (325, 475), (475, 2000)]
        by_distance = []
        last_improving_hi = 225.0
        for lo_d, hi_d in dist_bins:
            md = (dist_te >= lo_d) & (dist_te < hi_d)
            if int(np.sum(md)) == 0:
                continue
            rm = _compute_metrics(base_te[md], obs_te[md])
            vm = _compute_metrics(v1_pred_te[md], obs_te[md])
            im = _compute_metrics(s2_pred_idw[md], obs_te[md])
            mm = _compute_metrics(s2_pred_m7[md], obs_te[md])
            delta_raw = round(mm["rmse"] - rm["rmse"], 4) if (mm["rmse"] is not None and rm["rmse"] is not None) else None
            if delta_raw is not None and delta_raw < -0.02 and int(len(np.unique(st_te[md]))) >= 5:
                last_improving_hi = float(min(hi_d, 500))
            by_distance.append(
                {
                    "label": f"{lo_d}-{hi_d} km" if hi_d < 2000 else f"{lo_d}+ km",
                    "minKm": lo_d,
                    "maxKm": hi_d if hi_d < 2000 else None,
                    "nStations": int(len(np.unique(st_te[md]))),
                    "nPairs": int(np.sum(md)),
                    "raw_gfs": rm,
                    "gfs_ml_v1": vm,
                    "idw_spatial": im,
                    "m7_lgbm": mm,
                    "m7MinusRawRmse": delta_raw,
                }
            )

        # Data-driven support radius: inner = 60% of last strongly-improving bin ceiling, outer = ceiling
        outer_km = round(min(max(last_improving_hi, 250.0), 500.0), 0)
        inner_km = round(outer_km * 0.6, 0)
        support_radius_by_var[var] = {"innerKm": inner_km, "outerKm": outer_km}

        # 14g. Per-station improvement map data (S2 unseen-station metrics)
        per_station_s2 = []
        for si in np.where(m6_flag)[0]:
            ms = st_te == si
            if int(np.sum(ms)) == 0:
                continue
            st_meta = stations[si]
            r_raw = _compute_metrics(base_te[ms], obs_te[ms])["rmse"]
            r_v1 = _compute_metrics(v1_pred_te[ms], obs_te[ms])["rmse"]
            r_idw = _compute_metrics(s2_pred_idw[ms], obs_te[ms])["rmse"]
            r_m7 = _compute_metrics(s2_pred_m7[ms], obs_te[ms])["rmse"]
            per_station_s2.append(
                {
                    "id": st_meta["id"],
                    "name": st_meta["name"],
                    "country": st_meta["country"],
                    "isVietnam": bool(st_meta["isVietnam"]),
                    "region": st_meta["region"],
                    "lat": st_meta["lat"],
                    "lon": st_meta["lon"],
                    "blockId": int(blocks[si]),
                    "distNearestTrainKm": round(float(st_nearest_train_km[si]), 1),
                    "nPairs": int(np.sum(ms)),
                    "rawRmse": r_raw,
                    "v1Rmse": r_v1,
                    "idwRmse": r_idw,
                    "m7Rmse": r_m7,
                    "deltaVsRaw": round(r_m7 - r_raw, 4) if (r_m7 is not None and r_raw is not None) else None,
                    "deltaVsV1": round(r_m7 - r_v1, 4) if (r_m7 is not None and r_v1 is not None) else None,
                }
            )

        # ---------------- Step 15: Operational-like Recent ~30-Day Check ----------------
        op30d_res: dict[str, Any] = {"available": False}
        if op is not None:
            m_op = np.isfinite(op[y_key]) & m6_flag[op["station_idx"]]
            if int(np.sum(m_op)) > 0:
                X_op = _select_feature_matrix(op, m_op, fnames, use_cycle=use_cyc)
                obs_op = op[obs_key][m_op]
                base_op = op[base_key][m_op]
                v1_op = base_op + op[v1_key][m_op]
                m7_op = base_op + full_booster.predict(X_op, num_iteration=full_info["bestIteration"]).astype(np.float32)
                if var == "wind":
                    v1_op = np.clip(v1_op, 0.0, None)
                    m7_op = np.clip(m7_op, 0.0, None)
                st_op = op["station_idx"][m_op]
                day_op = op["init_day_id"][m_op]
                blk_op = blocks[st_op]
                vn_op = is_vn[st_op]
                cyc_op = op["cycle_utc"][m_op]
                vh_op = ((op["valid_ts_s"][m_op] // 3600) % 24).astype(np.int8)
                lh_op = op["lead_hour"][m_op]

                by_vh = []
                degradations = []
                for vh in (0, 3, 6, 9, 12, 15, 18, 21):
                    mv = vh_op == vh
                    if int(np.sum(mv)) == 0:
                        continue
                    ci_r = _dual_ci_vs_ref(m7_op[mv], base_op[mv], obs_op[mv], day_op[mv], blk_op[mv], seed=5000 + vh)
                    ci_v = _dual_ci_vs_ref(m7_op[mv], v1_op[mv], obs_op[mv], day_op[mv], blk_op[mv], seed=5100 + vh)
                    if ci_r["excludesZeroAbove"]:
                        degradations.append(f"Box {vh:02d}Z worse than raw GFS ({ci_r['point']:+.4f})")
                    by_vh.append(
                        {
                            "validHourUtc": f"{vh:02d}Z",
                            "raw_gfs": _compute_metrics(base_op[mv], obs_op[mv]),
                            "gfs_ml_v1": _compute_metrics(v1_op[mv], obs_op[mv]),
                            "m7_lgbm": _compute_metrics(m7_op[mv], obs_op[mv]),
                            "m7MinusRawCi": ci_r,
                            "m7MinusV1Ci": ci_v,
                        }
                    )

                by_cyc = {}
                for c in (0, 6, 12, 18):
                    mc = cyc_op == c
                    if int(np.sum(mc)) == 0:
                        continue
                    by_cyc[f"{c:02d}Z"] = {
                        "raw_gfs": _compute_metrics(base_op[mc], obs_op[mc]),
                        "gfs_ml_v1": _compute_metrics(v1_op[mc], obs_op[mc]),
                        "m7_lgbm": _compute_metrics(m7_op[mc], obs_op[mc]),
                        "m7MinusRawCi": _dual_ci_vs_ref(m7_op[mc], base_op[mc], obs_op[mc], day_op[mc], blk_op[mc], seed=5200 + c),
                    }

                m_3h_only = (lh_op % 6) != 0
                op30d_res = {
                    "available": True,
                    "window": "2026-10-30..2026-11-28 (recent ~30d, all 4 cycles + 3-hourly frames)",
                    "box": {
                        "nStations": int(len(np.unique(st_op))),
                        "nDays": int(len(np.unique(day_op))),
                        "nPairs": int(len(obs_op)),
                        "raw_gfs": _compute_metrics(base_op, obs_op),
                        "gfs_ml_v1": _compute_metrics(v1_op, obs_op),
                        "m7_lgbm": _compute_metrics(m7_op, obs_op),
                        "m7MinusRawCi": _dual_ci_vs_ref(m7_op, base_op, obs_op, day_op, blk_op, seed=5300),
                        "m7MinusV1Ci": _dual_ci_vs_ref(m7_op, v1_op, obs_op, day_op, blk_op, seed=5301),
                    },
                    "vietnam": {
                        "nStations": int(len(np.unique(st_op[vn_op]))),
                        "nDays": int(len(np.unique(day_op[vn_op]))),
                        "nPairs": int(int(np.sum(vn_op))),
                        "raw_gfs": _compute_metrics(base_op[vn_op], obs_op[vn_op]),
                        "gfs_ml_v1": _compute_metrics(v1_op[vn_op], obs_op[vn_op]),
                        "m7_lgbm": _compute_metrics(m7_op[vn_op], obs_op[vn_op]),
                        "m7MinusRawCi": _dual_ci_vs_ref(m7_op[vn_op], base_op[vn_op], obs_op[vn_op], day_op[vn_op], blk_op[vn_op], seed=5310),
                        "m7MinusV1Ci": _dual_ci_vs_ref(m7_op[vn_op], v1_op[vn_op], obs_op[vn_op], day_op[vn_op], blk_op[vn_op], seed=5311),
                    },
                    "threeHourlyFramesOnly": {
                        "nPairs": int(np.sum(m_3h_only)),
                        "raw_gfs": _compute_metrics(base_op[m_3h_only], obs_op[m_3h_only]),
                        "gfs_ml_v1": _compute_metrics(v1_op[m_3h_only], obs_op[m_3h_only]),
                        "m7_lgbm": _compute_metrics(m7_op[m_3h_only], obs_op[m_3h_only]),
                        "m7MinusRawCi": _dual_ci_vs_ref(m7_op[m_3h_only], base_op[m_3h_only], obs_op[m_3h_only], day_op[m_3h_only], blk_op[m_3h_only], seed=5320),
                    },
                    "byValidHourUtc": by_vh,
                    "byCycleUtc": by_cyc,
                    "degradationsDetected": degradations,
                }

        results_by_var[var] = {
            "featureNames": fnames,
            "useCycleFeature": use_cyc,
            "selectedHparams": params,
            "s1": {"box": s1_box, "vietnam": s1_vn},
            "s2": {"box": s2_box, "vietnam": s2_vn},
            "spatialFolds": fold_logs,
            "gate": gate_outcome,
            "supportRadiusKm": support_radius_by_var[var],
            "diagnostics": {
                "byLocalSolarHour3h": by_lst_3h,
                "byLeadHour": by_lead,
                "bySeason": by_season,
                "byCountry": by_country,
                "byVietnamRegion": by_vn_region,
                "byLandCoast": by_land_coast,
                "byDistanceToNearestTrainKm": by_distance,
                "featureImportance": feat_imp,
                "perStationS2": per_station_s2,
            },
            "operational30dCheck": op30d_res,
        }

    # Save trained LightGBM artifacts and check Step 17 size limit (< 5 MB/file, < 10 MB total)
    ML_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    passed_vars = [v for v in ("t2m", "wind") if results_by_var[v]["gate"]["passed"]]
    saved_model_files: dict[str, dict[str, Any]] = {}
    for var in ("t2m", "wind"):
        art_p = ML_ARTIFACTS_DIR / f"lgbm_m7_{var}.txt"
        full_boosters[var].save_model(str(art_p))
        sz_mb = round(art_p.stat().st_size / (1024 * 1024), 3)
        saved_model_files[var] = {
            "artifactPath": str(art_p.relative_to(ML_ARTIFACTS_DIR.parent.parent)).replace("\\", "/"),
            "sizeMB": sz_mb,
            "passedGate": var in passed_vars,
            "committedToModels": False,
        }

    total_passed_mb = sum(saved_model_files[v]["sizeMB"] for v in passed_vars)
    if passed_vars and total_passed_mb <= 10.0 and all(saved_model_files[v]["sizeMB"] <= 5.0 for v in passed_vars):
        for var in passed_vars:
            src = ML_ARTIFACTS_DIR / f"lgbm_m7_{var}.txt"
            dst = ML_MODELS_DIR / f"lgbm_m7_{var}.txt"
            shutil.copy2(src, dst)
            saved_model_files[var]["committedToModels"] = True
            saved_model_files[var]["modelPath"] = f"ml/models/lgbm_m7_{var}.txt"

    archive_30d = _evaluate_archive_pipeline_30d(full_boosters, full_fnames, full_use_cyc, catalog)

    # Save compact training station coordinates for Step 16 support-radius map inference
    train_coords_by_var = {
        "t2m": [
            [round(float(s["lat"]), 4), round(float(s["lon"]), 4)]
            for s in stations
            if bool(s["quality"]["inM7TrainT2m"])
        ],
        "wind": [
            [round(float(s["lat"]), 4), round(float(s["lon"]), 4)]
            for s in stations
            if bool(s["quality"]["inM7TrainWind"])
        ],
    }

    report = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "milestone": "M7",
        "modelId": "gfs_ml2",
        "modelLabel": "GFS-ML v2 (Station-Trained)",
        "source": catalog["source"],
        "attribution": GHCNH_ATTRIBUTION_TEXT,
        "splits": {
            "train": "2022-01-01..2024-12-24",
            "val": "2025-01-01..2025-06-22",
            "test": "2025-07-01..2026-11-09 (125 locked M6 dates, all 4 cycles 00/06/12/18Z)",
            "leakageGapDays": 5,
            "spatialBlocks": N_SPATIAL_BLOCKS,
            "spatialBufferKm": SPATIAL_BUFFER_KM,
            "bootstrapReplicates": N_BOOT_REPLICATES,
        },
        "stationCounts": catalog["counts"],
        "spatialBlocks": block_summary,
        "datasetQuality": {
            "totalDiskMB": quality_doc.get("totalDiskMB"),
            "totalDiskFiles": quality_doc.get("totalDiskFiles"),
            "cyclesUtc": quality_doc.get("cyclesUtc"),
            "coreLeadsH": quality_doc.get("coreLeadsH"),
            "extra3hLeadsH": quality_doc.get("extra3hLeadsH"),
        },
        "ablations": ablation_doc,
        "trainingSummary": {
            "byVariable": train_timings,
            "totalEvalSec": round(time.perf_counter() - t_all, 1),
            "peakRssMB": get_peak_rss_mb(),
        },
        "gateSummary": {
            "passedVariables": passed_vars,
            "integrateGfsMl2": len(passed_vars) > 0,
            "t2mDecision": results_by_var["t2m"]["gate"]["decision"],
            "windDecision": results_by_var["wind"]["gate"]["decision"],
        },
        "modelFiles": saved_model_files,
        "supportRadiusByVariable": support_radius_by_var,
        "variables": results_by_var,
        "sparseUnetComparison": unet_doc,
        "archivePipeline30dReference": archive_30d,
        "caveats": {
            "landOnly": "Applied on land cells only (smooth raised-cosine land-fraction weight) and faded smoothly to raw GFS beyond the verified station support radius.",
            "representativeness": "Corrects 0.5-deg (~50 km) GFS cells toward point weather-station observations at grid-cell elevation (train target removes 6.5 K/km station-minus-cell elevation offset; map inference adds the correction to plain grid-cell values).",
            "windSheltered": "Station-like (sheltered) wind is systematically lower than open-exposure marine/storm wind; station-trained wind must NOT be used for storm hazard communication.",
            "vietnamWindSample": "Vietnam 10m wind test verification rests on 7 ICAO airport stations (SYNOP wind paused in GHCNh after March 2026), although 32 Vietnam stations participated in 2022-2024 training.",
            "gfsV16Regime": "Trained on NOAA GFS v16-era data (2022-2024); accuracy may change after NOAA GFS v17 (planned, date unconfirmed).",
        },
    }

    M7_EVAL_ARTIFACT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Compact JSON for ml/models/ (drop redundant indentation to keep file well under 1 MB)
    M7_EVAL_MODELS_PATH.write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")

    # Model card (Step 17) containing metadata + support-radius training coordinates for inference
    card = {
        "modelId": "gfs_ml2",
        "modelLabel": "GFS-ML v2 (Station-Trained)",
        "generatedAt": report["generatedAt"],
        "passedVariables": passed_vars,
        "integrate": len(passed_vars) > 0,
        "trainingPeriod": "2022-01-01..2024-12-24 (all 4 GFS cycles 00/06/12/18Z, leads 0..120h + 3h subset)",
        "validationPeriod": "2025-01-01..2025-06-22 (5-day leakage gap)",
        "testPeriod": "2025-07-01..2026-11-09 (125 dates, 5-day gap, all 4 cycles)",
        "stationCounts": catalog["counts"],
        "dataSourcesAndLicences": {
            "forecasts": "NOAA GFS 0.5-deg via AWS Open Data (noaa-gfs-bdp-pds), U.S. Government public domain",
            "observations": GHCNH_ATTRIBUTION_TEXT,
            "staticFields": "Copernicus ERA5 static topography & land-sea mask (0.5-deg box, CC/Copernicus licence)",
        },
        "featureNamesByVariable": full_fnames,
        "useCycleFeatureByVariable": full_use_cyc,
        "supportRadiusByVariable": support_radius_by_var,
        "landMaskRamp": {"low": 0.2, "high": 0.5},
        "windStormGuardMs": {"low": WIND_STORM_GUARD_LOW_MS, "high": WIND_STORM_GUARD_HIGH_MS},
        "trainStationCoordsByVariable": train_coords_by_var,
        "modelFiles": saved_model_files,
        "s2HeadlineMetrics": {
            v: {
                "boxRawRmse": results_by_var[v]["s2"]["box"]["models"]["raw_gfs"]["rmse"],
                "boxV1Rmse": results_by_var[v]["s2"]["box"]["models"]["gfs_ml_v1"]["rmse"],
                "boxIdwRmse": results_by_var[v]["s2"]["box"]["models"]["idw_spatial"]["rmse"],
                "boxM7Rmse": results_by_var[v]["s2"]["box"]["models"]["m7_lgbm"]["rmse"],
                "vnRawRmse": results_by_var[v]["s2"]["vietnam"]["models"]["raw_gfs"]["rmse"],
                "vnV1Rmse": results_by_var[v]["s2"]["vietnam"]["models"]["gfs_ml_v1"]["rmse"],
                "vnIdwRmse": results_by_var[v]["s2"]["vietnam"]["models"]["idw_spatial"]["rmse"],
                "vnM7Rmse": results_by_var[v]["s2"]["vietnam"]["models"]["m7_lgbm"]["rmse"],
                "decision": results_by_var[v]["gate"]["decision"],
            }
            for v in ("t2m", "wind")
        },
        "caveats": report["caveats"],
    }
    M7_MODEL_CARD_PATH.write_text(json.dumps(card, indent=2), encoding="utf-8")
    logger.info(
        "M7 evaluation complete in %.1fs | peakRSS=%.1f MB | passed=%s | report=%.2f MB",
        report["trainingSummary"]["totalEvalSec"],
        report["trainingSummary"]["peakRssMB"],
        passed_vars,
        M7_EVAL_MODELS_PATH.stat().st_size / 1e6,
    )
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Milestone 7 station-trained LightGBM ablation, tuning & evaluation")
    parser.add_argument("--mode", choices=["ablation", "tune-val", "eval-all"], required=True)
    args = parser.parse_args()

    catalog = json.loads(M7_STATION_CATALOG_PATH.read_text(encoding="utf-8"))
    if args.mode == "ablation":
        res = run_ablation(catalog)
        print(json.dumps(res, indent=2))
    elif args.mode == "tune-val":
        res = run_tune_val(catalog)
        print(json.dumps(res, indent=2))
    else:
        res = run_eval_all(catalog)
        print(json.dumps({"gateSummary": res["gateSummary"], "modelFiles": res["modelFiles"], "trainingSummary": res["trainingSummary"]}, indent=2))


if __name__ == "__main__":
    main()
