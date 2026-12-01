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

import numpy as np

from .baselines import ClimatologicalBiasModel
from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    ECMWF_TEST_DIR,
    ERA5_ATTRIBUTION_TEXT,
    ERA5_CONSISTENCY_NOTE,
    ERA5_REANALYSIS_NOTE,
    GFS_DRIFT_NOTES,
    GFS_ERA5_DIR,
    GFS_V16_UPGRADE_NOTE,
    INIT_CYCLE_UTC,
    LEAD_HOURS,
    ML_ARTIFACTS_DIR,
    QUALITY_REPORT_PATH,
    STATIC_FIELDS_PATH,
    TARGET_VARIABLES,
    WIND_STORM_GUARD_HIGH_MS,
    WIND_STORM_GUARD_LOW_MS,
    box_area_weights,
    box_lats_deg,
    box_lons_deg,
    build_evaluation_masks,
    month_to_season,
)
from .dataset_io import (
    DateSample,
    list_available_dates,
    load_date_sample,
    load_ecmwf_baseline_sample,
    load_static_fields,
)
from .features import (
    FEATURE_NAMES,
    build_feature_cube,
    build_feature_matrix_from_cube,
    forecast_valid_time,
    wind_storm_guard_weight,
)

logger = logging.getLogger("ml.evaluate")

EVAL_MODELS_VAL = ("raw_gfs", "clim_bias", "lightgbm", "cnn", "cnn_guarded")
EVAL_MODELS_TEST = ("raw_gfs", "clim_bias", "lightgbm", "cnn", "cnn_guarded", "ifs", "aifs")
REGION_KEYS = ("box", "se_asia", "vietnam_land", "land", "sea")
SEASONS = ("DJF", "MAM", "JJA", "SON")


def block_bootstrap_rmse_diff(
    day_mse_model: np.ndarray,
    day_mse_ref: np.ndarray,
    *,
    n_boot: int = 2000,
    block_size: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Paired block bootstrap over init days for RMSE(model) - RMSE(ref).
    Negative delta means `model` has lower (better) RMSE than `ref`.
    Uses moving blocks of length `block_size` to account for synoptic autocorrelation.
    """
    m = np.asarray(day_mse_model, dtype=np.float64)
    r = np.asarray(day_mse_ref, dtype=np.float64)
    valid = np.isfinite(m) & np.isfinite(r)
    m = m[valid]
    r = r[valid]
    n = len(m)
    if n < 2:
        return {
            "nDays": int(n),
            "rmseModel": round(float(np.sqrt(np.mean(m))), 4) if n else None,
            "rmseRef": round(float(np.sqrt(np.mean(r))), 4) if n else None,
            "diff": None,
            "ciLow": None,
            "ciHigh": None,
            "significant": False,
            "significantlyBetter": False,
        }

    point_m = float(np.sqrt(max(float(np.mean(m)), 0.0)))
    point_r = float(np.sqrt(max(float(np.mean(r)), 0.0)))
    point_diff = point_m - point_r

    b = max(1, min(int(block_size), n))
    n_blocks = int(np.ceil(n / b))
    rng = np.random.default_rng(seed)

    # Moving circular blocks for stationary bootstrap resampling
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    idx = idx.reshape(n_boot, n_blocks * b)[:, :n]

    boot_m = np.sqrt(np.maximum(np.mean(m[idx], axis=1), 0.0))
    boot_r = np.sqrt(np.maximum(np.mean(r[idx], axis=1), 0.0))
    diffs = boot_m - boot_r

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    sig_better = bool(ci_high < 0.0)
    sig_worse = bool(ci_low > 0.0)

    return {
        "nDays": int(n),
        "rmseModel": round(point_m, 4),
        "rmseRef": round(point_r, 4),
        "diff": round(point_diff, 4),
        "ciLow": round(float(ci_low), 4),
        "ciHigh": round(float(ci_high), 4),
        "significant": bool(sig_better or sig_worse),
        "significantlyBetter": sig_better,
    }


def block_bootstrap_mean_diff(
    day_val_model: np.ndarray,
    day_val_ref: np.ndarray,
    *,
    n_boot: int = 2000,
    block_size: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired moving-block bootstrap over init days for mean(model) - mean(ref) (e.g. bias)."""
    m = np.asarray(day_val_model, dtype=np.float64)
    r = np.asarray(day_val_ref, dtype=np.float64)
    valid = np.isfinite(m) & np.isfinite(r)
    m = m[valid]
    r = r[valid]
    n = len(m)
    if n < 2:
        return {"nDays": int(n), "valModel": None, "valRef": None, "diff": None, "ciLow": None, "ciHigh": None, "significant": False}

    point_m = float(np.mean(m))
    point_r = float(np.mean(r))
    point_diff = point_m - point_r
    b = max(1, min(int(block_size), n))
    n_blocks = int(np.ceil(n / b))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    idx = idx.reshape(n_boot, n_blocks * b)[:, :n]
    diffs = np.mean(m[idx], axis=1) - np.mean(r[idx], axis=1)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "nDays": int(n),
        "valModel": round(point_m, 4),
        "valRef": round(point_r, 4),
        "diff": round(point_diff, 4),
        "ciLow": round(float(ci_low), 4),
        "ciHigh": round(float(ci_high), 4),
        "significant": bool(ci_high < 0.0 or ci_low > 0.0),
    }


def _weighted_stats(pred: np.ndarray, truth: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Returns (mse, mae, bias) where bias = forecast - truth."""
    w = weights[mask]
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return float("nan"), float("nan"), float("nan")
    diff = pred[mask].astype(np.float64) - truth[mask].astype(np.float64)
    mse = float(np.sum(w * diff * diff) / w_sum)
    mae = float(np.sum(w * np.abs(diff)) / w_sum)
    bias = float(np.sum(w * diff) / w_sum)
    return mse, mae, bias


class _LoadedModels:
    def __init__(self, artifacts_dir: Path) -> None:
        import lightgbm as lgb
        import torch
        from .train_cnn import BiasCorrectionUNet

        self.clim = ClimatologicalBiasModel.load(artifacts_dir / "clim_bias.npz")
        self.lgb_t2m = lgb.Booster(model_file=str(artifacts_dir / "lgbm_t2m.txt"))
        self.lgb_wind = lgb.Booster(model_file=str(artifacts_dir / "lgbm_wind.txt"))

        ckpt_path = artifacts_dir / "cnn_seasia.pt"
        self.cnn_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cnn: Any = None
        self.ch_mean: np.ndarray | None = None
        self.ch_std: np.ndarray | None = None
        if ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location=self.cnn_device, weights_only=True)
            net = BiasCorrectionUNet(
                in_channels=int(ckpt["in_channels"]),
                base_ch=int(ckpt["base_ch"]),
                out_channels=2,
            ).to(self.cnn_device)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.cnn = net
            raw_mean = ckpt["ch_mean"]
            raw_std = ckpt["ch_std"]
            self.ch_mean = (
                raw_mean.detach().cpu().numpy().astype(np.float32)
                if isinstance(raw_mean, torch.Tensor)
                else np.asarray(raw_mean, dtype=np.float32)
            )
            self.ch_std = (
                raw_std.detach().cpu().numpy().astype(np.float32)
                if isinstance(raw_std, torch.Tensor)
                else np.asarray(raw_std, dtype=np.float32)
            )

    def predict_sample_all_leads(
        self,
        sample: DateSample,
        elevation_m: np.ndarray,
        land_sea_mask: np.ndarray,
        lat2d: np.ndarray,
        lon2d: np.ndarray,
    ) -> dict[str, dict[str, np.ndarray]]:
        """
        Produces (L, 61, 81) forecast arrays for raw_gfs, clim_bias, lightgbm, and cnn
        for both 't2m' and 'wind'.
        """
        n_leads = len(sample.lead_hours)
        d_str = sample.init_date.isoformat()

        cubes = np.empty((n_leads, len(FEATURE_NAMES), BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
        clim_t = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
        clim_w = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
        lgb_t = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
        lgb_w = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)

        for l_idx, lh in enumerate(sample.lead_hours):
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
            cubes[l_idx] = cube

            clim_t[l_idx] = sample.gfs_t2m_c[l_idx] + self.clim.predict_delta("t2m", vt.month, lh)
            clim_w[l_idx] = np.maximum(
                sample.gfs_wind_ms[l_idx] + self.clim.predict_delta("wind", vt.month, lh),
                np.float32(0.0),
            )

            mat = build_feature_matrix_from_cube(cube)
            dt_lgb = self.lgb_t2m.predict(mat).astype(np.float32).reshape(BOX_HEIGHT, BOX_WIDTH)
            dw_lgb = self.lgb_wind.predict(mat).astype(np.float32).reshape(BOX_HEIGHT, BOX_WIDTH)
            lgb_t[l_idx] = sample.gfs_t2m_c[l_idx] + dt_lgb
            lgb_w[l_idx] = np.maximum(sample.gfs_wind_ms[l_idx] + dw_lgb, np.float32(0.0))

        out: dict[str, dict[str, np.ndarray]] = {
            "raw_gfs": {"t2m": sample.gfs_t2m_c, "wind": sample.gfs_wind_ms},
            "clim_bias": {"t2m": clim_t, "wind": clim_w},
            "lightgbm": {"t2m": lgb_t, "wind": lgb_w},
        }

        if self.cnn is not None and self.ch_mean is not None and self.ch_std is not None:
            import torch

            norm_x = (cubes - self.ch_mean[None, :, None, None]) / self.ch_std[None, :, None, None]
            with torch.no_grad():
                xt = torch.from_numpy(norm_x).to(self.cnn_device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.cnn_device.type == "cuda")):
                    pred = self.cnn(xt).float().cpu().numpy()
            out["cnn"] = {
                "t2m": sample.gfs_t2m_c + pred[:, 0],
                "wind": np.maximum(sample.gfs_wind_ms + pred[:, 1], np.float32(0.0)),
            }
            guard_w = wind_storm_guard_weight(
                sample.gfs_wind_ms,
                low_ms=WIND_STORM_GUARD_LOW_MS,
                high_ms=WIND_STORM_GUARD_HIGH_MS,
            )
            out["cnn_guarded"] = {
                "t2m": out["cnn"]["t2m"],  # Temperature correction unchanged by wind storm guard
                "wind": np.maximum(sample.gfs_wind_ms + guard_w * pred[:, 1], np.float32(0.0)),
            }

        return out


def _evaluate_split(
    split_name: str,
    dates: list[date],
    models: _LoadedModels,
    *,
    elevation_m: np.ndarray,
    land_sea_mask: np.ndarray,
    include_ecmwf: bool,
    data_dir: Path = GFS_ERA5_DIR,
    ecmwf_dir: Path = ECMWF_TEST_DIR,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    eval_model_names = list(EVAL_MODELS_TEST if include_ecmwf else EVAL_MODELS_VAL)
    if models.cnn is None:
        for nm in ("cnn", "cnn_guarded"):
            if nm in eval_model_names:
                eval_model_names.remove(nm)

    masks_obj = build_evaluation_masks(land_sea_mask)
    masks: dict[str, np.ndarray] = {
        "box": masks_obj.box,
        "se_asia": masks_obj.se_asia,
        "vietnam_land": masks_obj.vietnam_land,
        "land": masks_obj.land,
        "sea": masks_obj.sea,
    }
    weights = box_area_weights()
    lat2d = np.broadcast_to(box_lats_deg()[:, None], (BOX_HEIGHT, BOX_WIDTH))
    lon2d = np.broadcast_to(box_lons_deg()[None, :], (BOX_HEIGHT, BOX_WIDTH))

    n_days = len(dates)
    n_leads = len(LEAD_HOURS)

    # First pass for extremes threshold on ERA5 truth across this split (95th percentile of box pixels)
    t2m_vals_sample: list[np.ndarray] = []
    wind_vals_sample: list[np.ndarray] = []
    for d in dates:
        s = load_date_sample(d, data_dir=data_dir)
        t2m_vals_sample.append(s.era5_t2m_c.ravel()[::4])
        wind_vals_sample.append(s.era5_wind_ms.ravel()[::4])
    t2m_p95 = float(np.percentile(np.concatenate(t2m_vals_sample), 95.0))
    wind_p95 = float(np.percentile(np.concatenate(wind_vals_sample), 95.0))
    del t2m_vals_sample, wind_vals_sample

    # Store per-(day, lead) MSE/MAE/Bias for each (model, var, region) -> exact block bootstrap by day!
    day_lead_mse: dict[tuple[str, str, str], np.ndarray] = {}
    day_lead_mae: dict[tuple[str, str, str], np.ndarray] = {}
    day_lead_bias: dict[tuple[str, str, str], np.ndarray] = {}
    for m in eval_model_names:
        for v in TARGET_VARIABLES:
            for r in (*REGION_KEYS, "extreme_top5"):
                day_lead_mse[(m, v, r)] = np.full((n_days, n_leads), np.nan, dtype=np.float64)
                day_lead_mae[(m, v, r)] = np.full((n_days, n_leads), np.nan, dtype=np.float64)
                day_lead_bias[(m, v, r)] = np.full((n_days, n_leads), np.nan, dtype=np.float64)

    day_seasons = [month_to_season(d.month) for d in dates]

    # Also accumulate raw GFS mean error 2D grid (GFS - ERA5) over this split for heat map
    raw_err_t2m_sum = np.zeros((BOX_HEIGHT, BOX_WIDTH), dtype=np.float64)
    raw_err_wind_sum = np.zeros((BOX_HEIGHT, BOX_WIDTH), dtype=np.float64)
    raw_err_count = 0

    ecmwf_avail_days = {"ifs": 0, "aifs": 0}

    for d_idx, d in enumerate(dates):
        sample = load_date_sample(d, data_dir=data_dir)
        preds = models.predict_sample_all_leads(sample, elevation_m, land_sea_mask, lat2d, lon2d)

        if include_ecmwf:
            for ec_m in ("ifs", "aifs"):
                ec = load_ecmwf_baseline_sample(ec_m, d, ecmwf_dir=ecmwf_dir)
                if ec is not None:
                    preds[ec_m] = {"t2m": ec["t2m_c"], "wind": ec["wind_speed_ms"]}
                    ecmwf_avail_days[ec_m] += 1

        truth_map = {"t2m": sample.era5_t2m_c, "wind": sample.era5_wind_ms}
        raw_err_t2m_sum += np.sum(sample.gfs_t2m_c - sample.era5_t2m_c, axis=0, dtype=np.float64)
        raw_err_wind_sum += np.sum(sample.gfs_wind_ms - sample.era5_wind_ms, axis=0, dtype=np.float64)
        raw_err_count += n_leads

        for l_idx in range(n_leads):
            ext_masks = {
                "t2m": truth_map["t2m"][l_idx] >= t2m_p95,
                "wind": truth_map["wind"][l_idx] >= wind_p95,
            }
            for m_name, m_preds in preds.items():
                for v in TARGET_VARIABLES:
                    p_grid = m_preds[v][l_idx]
                    t_grid = truth_map[v][l_idx]
                    for r in REGION_KEYS:
                        mse, mae, bias = _weighted_stats(p_grid, t_grid, weights, masks[r])
                        day_lead_mse[(m_name, v, r)][d_idx, l_idx] = mse
                        day_lead_mae[(m_name, v, r)][d_idx, l_idx] = mae
                        day_lead_bias[(m_name, v, r)][d_idx, l_idx] = bias
                    if np.any(ext_masks[v]):
                        mse, mae, bias = _weighted_stats(p_grid, t_grid, weights, ext_masks[v])
                        day_lead_mse[(m_name, v, "extreme_top5")][d_idx, l_idx] = mse
                        day_lead_mae[(m_name, v, "extreme_top5")][d_idx, l_idx] = mae
                        day_lead_bias[(m_name, v, "extreme_top5")][d_idx, l_idx] = bias

    def _agg_metrics(mse_mat: np.ndarray, mae_mat: np.ndarray, bias_mat: np.ndarray) -> dict[str, Any]:
        valid = np.isfinite(mse_mat)
        n_valid = int(np.sum(valid))
        if n_valid == 0:
            return {"rmse": None, "mae": None, "bias": None, "n": 0}
        return {
            "rmse": round(float(np.sqrt(max(float(np.mean(mse_mat[valid])), 0.0))), 4),
            "mae": round(float(np.mean(mae_mat[valid])), 4),
            "bias": round(float(np.mean(bias_mat[valid])), 4),
            "n": n_valid,
        }

    # Build structured metrics summary
    summary: dict[str, Any] = {
        "split": split_name,
        "dateRange": [dates[0].isoformat(), dates[-1].isoformat()],
        "nDays": n_days,
        "ecmwfAvailableDays": ecmwf_avail_days if include_ecmwf else None,
        "extremeThresholds95": {"t2mC": round(t2m_p95, 2), "windMs": round(wind_p95, 2)},
        "byVariable": {},
    }

    for v in TARGET_VARIABLES:
        var_out: dict[str, Any] = {
            "overallByRegion": {},
            "byLead": {},
            "seAsiaByLead": {},
            "bySeason": {},
            "extremesTop5": {},
            "bootstrapVsRawGfs": {},
            "bootstrapVsClimBias": {},
            "bootstrapExtremesTop5": {},
            "bootstrapGuardedVsUnguarded": {},
        }

        for r in REGION_KEYS:
            var_out["overallByRegion"][r] = {
                m: _agg_metrics(
                    day_lead_mse[(m, v, r)],
                    day_lead_mae[(m, v, r)],
                    day_lead_bias[(m, v, r)],
                )
                for m in eval_model_names
            }

        for l_idx, lh in enumerate(LEAD_HOURS):
            var_out["byLead"][str(lh)] = {
                m: _agg_metrics(
                    day_lead_mse[(m, v, "box")][:, l_idx],
                    day_lead_mae[(m, v, "box")][:, l_idx],
                    day_lead_bias[(m, v, "box")][:, l_idx],
                )
                for m in eval_model_names
            }
            var_out["seAsiaByLead"][str(lh)] = {
                m: _agg_metrics(
                    day_lead_mse[(m, v, "se_asia")][:, l_idx],
                    day_lead_mae[(m, v, "se_asia")][:, l_idx],
                    day_lead_bias[(m, v, "se_asia")][:, l_idx],
                )
                for m in eval_model_names
            }

        for s_code in SEASONS:
            s_idx = [i for i, sc in enumerate(day_seasons) if sc == s_code]
            if not s_idx:
                continue
            var_out["bySeason"][s_code] = {
                m: _agg_metrics(
                    day_lead_mse[(m, v, "box")][s_idx, :],
                    day_lead_mae[(m, v, "box")][s_idx, :],
                    day_lead_bias[(m, v, "box")][s_idx, :],
                )
                for m in eval_model_names
            }

        var_out["extremesTop5"] = {
            m: _agg_metrics(
                day_lead_mse[(m, v, "extreme_top5")],
                day_lead_mae[(m, v, "extreme_top5")],
                day_lead_bias[(m, v, "extreme_top5")],
            )
            for m in eval_model_names
        }

        # Paired block-bootstrap 95% CIs by day over all 5 evaluation sub-regions + top 5% extremes
        for r in REGION_KEYS:
            raw_day_mse = np.nanmean(day_lead_mse[("raw_gfs", v, r)], axis=1)
            clim_day_mse = np.nanmean(day_lead_mse[("clim_bias", v, r)], axis=1)
            var_out["bootstrapVsRawGfs"][r] = {}
            var_out["bootstrapVsClimBias"][r] = {}
            for m in eval_model_names:
                m_day_mse = np.nanmean(day_lead_mse[(m, v, r)], axis=1)
                if m != "raw_gfs":
                    var_out["bootstrapVsRawGfs"][r][m] = block_bootstrap_rmse_diff(
                        m_day_mse, raw_day_mse, n_boot=n_boot, block_size=2, seed=seed
                    )
                if m != "clim_bias":
                    var_out["bootstrapVsClimBias"][r][m] = block_bootstrap_rmse_diff(
                        m_day_mse, clim_day_mse, n_boot=n_boot, block_size=2, seed=seed + 7
                    )

        # Extremes (top 5%) paired block-bootstrap CIs vs Raw GFS & Clim Bias
        raw_ext_mse = np.nanmean(day_lead_mse[("raw_gfs", v, "extreme_top5")], axis=1)
        clim_ext_mse = np.nanmean(day_lead_mse[("clim_bias", v, "extreme_top5")], axis=1)
        for m in eval_model_names:
            m_ext_mse = np.nanmean(day_lead_mse[(m, v, "extreme_top5")], axis=1)
            var_out["bootstrapExtremesTop5"][m] = {
                "vsRawGfs": block_bootstrap_rmse_diff(m_ext_mse, raw_ext_mse, n_boot=n_boot, block_size=2, seed=seed + 11)
                if m != "raw_gfs"
                else None,
                "vsClimBias": block_bootstrap_rmse_diff(m_ext_mse, clim_ext_mse, n_boot=n_boot, block_size=2, seed=seed + 13)
                if m != "clim_bias"
                else None,
            }

        # Direct paired block-bootstrap comparison: cnn_guarded vs cnn (unguarded) for RMSE & Bias
        if "cnn_guarded" in eval_model_names and "cnn" in eval_model_names:
            for rk in ("box", "se_asia", "vietnam_land", "extreme_top5"):
                g_mse = np.nanmean(day_lead_mse[("cnn_guarded", v, rk)], axis=1)
                u_mse = np.nanmean(day_lead_mse[("cnn", v, rk)], axis=1)
                g_bias = np.nanmean(day_lead_bias[("cnn_guarded", v, rk)], axis=1)
                u_bias = np.nanmean(day_lead_bias[("cnn", v, rk)], axis=1)
                var_out["bootstrapGuardedVsUnguarded"][rk] = {
                    "rmse": block_bootstrap_rmse_diff(g_mse, u_mse, n_boot=n_boot, block_size=2, seed=seed + 19),
                    "bias": block_bootstrap_mean_diff(g_bias, u_bias, n_boot=n_boot, block_size=2, seed=seed + 23),
                }

        summary["byVariable"][v] = var_out

    # Save 2D raw GFS mean error heatmap downsampled cleanly (16 x 21 ~ 2.0-deg cells) for SVG rendering
    mean_err_t2m = (raw_err_t2m_sum / max(1, raw_err_count)).astype(np.float32)
    mean_err_wind = (raw_err_wind_sum / max(1, raw_err_count)).astype(np.float32)
    summary["rawGfsMeanErrorMap"] = {
        "lats": [round(float(x), 2) for x in box_lats_deg()[::4]],  # 16 rows: +30..0 step 2 deg
        "lons": [round(float(x), 2) for x in box_lons_deg()[::4]],  # 21 cols: +90..+130 step 2 deg
        "t2mBiasC": [[round(float(val), 2) for val in row] for row in mean_err_t2m[::4, ::4]],
        "windBiasMs": [[round(float(val), 2) for val in row] for row in mean_err_wind[::4, ::4]],
    }
    return summary


def decide_gate(val_summary: dict[str, Any], test_summary: dict[str, Any]) -> dict[str, Any]:
    """
    Applies the strict Milestone 5 gate:
      A model counts as 'better' ONLY IF it beats the climatological-bias baseline on
      BOTH validation AND test with a 95% block-bootstrap CI excluding zero (ciHigh < 0)
      for at least one variable (on the primary regional box).
    Prefers LightGBM in production (CPU-only) unless CNN clearly outperforms LightGBM.
    """
    candidates = ("lightgbm", "cnn")
    per_model_gate: dict[str, dict[str, Any]] = {}

    for m in candidates:
        passed_vars: list[str] = []
        var_details: dict[str, Any] = {}
        for v in TARGET_VARIABLES:
            val_ci = val_summary["byVariable"][v]["bootstrapVsClimBias"]["box"].get(m)
            test_ci = test_summary["byVariable"][v]["bootstrapVsClimBias"]["box"].get(m)
            val_ok = bool(val_ci and val_ci.get("significantlyBetter"))
            test_ok = bool(test_ci and test_ci.get("significantlyBetter"))
            both_ok = val_ok and test_ok
            if both_ok:
                passed_vars.append(v)
            var_details[v] = {
                "valBeatsClim": val_ok,
                "valDiffVsClim": val_ci.get("diff") if val_ci else None,
                "valCi": [val_ci.get("ciLow"), val_ci.get("ciHigh")] if val_ci else None,
                "testBeatsClim": test_ok,
                "testDiffVsClim": test_ci.get("diff") if test_ci else None,
                "testCi": [test_ci.get("ciLow"), test_ci.get("ciHigh")] if test_ci else None,
                "passed": both_ok,
            }
        per_model_gate[m] = {
            "passed": len(passed_vars) > 0,
            "passedVariables": passed_vars,
            "details": var_details,
        }

    lgb_ok = per_model_gate["lightgbm"]["passed"]
    cnn_ok = per_model_gate["cnn"]["passed"]

    selected: str | None = None
    corrected_vars: list[str] = []
    rationale = ""

    if not lgb_ok and not cnn_ok:
        rationale = (
            "No ML model beat the monthly per-grid-point climatological-bias baseline on BOTH "
            "validation and test with a 95% block-bootstrap CI excluding zero."
        )
    elif lgb_ok and not cnn_ok:
        selected = "lightgbm"
        corrected_vars = per_model_gate["lightgbm"]["passedVariables"]
        rationale = f"LightGBM passed the strict val+test CI gate for {corrected_vars} (CPU-only production inference)."
    elif cnn_ok and not lgb_ok:
        selected = "cnn"
        corrected_vars = per_model_gate["cnn"]["passedVariables"]
        rationale = f"CNN passed the strict val+test CI gate for {corrected_vars} while LightGBM did not."
    else:
        # Both passed: prefer LightGBM unless CNN beats LightGBM by >5% RMSE on both passed variables
        lgb_t = test_summary["byVariable"]["t2m"]["overallByRegion"]["box"]["lightgbm"]["rmse"]
        cnn_t = test_summary["byVariable"]["t2m"]["overallByRegion"]["box"]["cnn"]["rmse"]
        lgb_w = test_summary["byVariable"]["wind"]["overallByRegion"]["box"]["lightgbm"]["rmse"]
        cnn_w = test_summary["byVariable"]["wind"]["overallByRegion"]["box"]["cnn"]["rmse"]
        t_gain = (lgb_t - cnn_t) / max(lgb_t, 1e-6)
        w_gain = (lgb_w - cnn_w) / max(lgb_w, 1e-6)
        if t_gain > 0.05 and w_gain > 0.05:
            selected = "cnn"
            corrected_vars = per_model_gate["cnn"]["passedVariables"]
            rationale = (
                f"Both LightGBM and CNN passed the gate; CNN beat LightGBM by >5% on both variables "
                f"(t2m {t_gain*100:.1f}%, wind {w_gain*100:.1f}%) and is selected."
            )
        else:
            selected = "lightgbm"
            corrected_vars = per_model_gate["lightgbm"]["passedVariables"]
            rationale = (
                f"Both LightGBM and CNN passed the gate (CNN vs LightGBM delta: "
                f"t2m {t_gain*100:+.1f}%, wind {w_gain*100:+.1f}%); preferring LightGBM for zero-GPU production inference."
            )

    return {
        "passed": selected is not None,
        "selectedProductionModel": selected,
        "correctedVariables": corrected_vars,
        "rationale": rationale,
        "perModel": per_model_gate,
    }


def run_evaluation(
    *,
    data_dir: Path = GFS_ERA5_DIR,
    ecmwf_dir: Path = ECMWF_TEST_DIR,
    artifacts_dir: Path = ML_ARTIFACTS_DIR,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    started = time.perf_counter()
    splits = list_available_dates(data_dir=data_dir)
    val_dates, test_dates, train_dates = splits["val"], splits["test"], splits["train"]
    if not val_dates or not test_dates:
        raise RuntimeError(f"Need non-empty val ({len(val_dates)}) and test ({len(test_dates)}) splits")

    elev, lsm = load_static_fields(STATIC_FIELDS_PATH)
    loaded = _LoadedModels(artifacts_dir)

    logger.info("Evaluating all models on VALIDATION split (%d dates)...", len(val_dates))
    val_summary = _evaluate_split(
        "val",
        val_dates,
        loaded,
        elevation_m=elev,
        land_sea_mask=lsm,
        include_ecmwf=False,
        data_dir=data_dir,
        ecmwf_dir=ecmwf_dir,
        n_boot=n_boot,
        seed=seed,
    )

    logger.info("Evaluating all models ONCE on untouched TEST split (%d dates, including IFS & AIFS)...", len(test_dates))
    test_summary = _evaluate_split(
        "test",
        test_dates,
        loaded,
        elevation_m=elev,
        land_sea_mask=lsm,
        include_ecmwf=True,
        data_dir=data_dir,
        ecmwf_dir=ecmwf_dir,
        n_boot=n_boot,
        seed=seed + 17,
    )

    gate = decide_gate(val_summary, test_summary)
    logger.info("GATE DECISION: passed=%s, selected=%s | %s", gate["passed"], gate["selectedProductionModel"], gate["rationale"])

    def _read_json(p: Path) -> dict[str, Any] | None:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def _refresh_card_notes(card_path: Path, card: dict[str, Any] | None) -> dict[str, Any] | None:
        if not card:
            return None
        card["gfsDriftNotes"] = list(GFS_DRIFT_NOTES)
        card["gfsV16UpgradeNote"] = GFS_V16_UPGRADE_NOTE
        card["era5ConsistencyNote"] = ERA5_CONSISTENCY_NOTE
        card["era5ReanalysisNote"] = ERA5_REANALYSIS_NOTE
        if card.get("model") == "unet_cnn":
            card["windStormGuard"] = {
                "lowMs": WIND_STORM_GUARD_LOW_MS,
                "highMs": WIND_STORM_GUARD_HIGH_MS,
                "tunedOn": "validation split only (44 dates, 2025-01-01..2025-06-22)",
            }
        tmp_c = card_path.with_name(f".{card_path.stem}.tmp.{os.getpid()}.json")
        tmp_c.write_text(json.dumps(card, indent=2), encoding="utf-8")
        os.replace(tmp_c, card_path)
        return card

    quality = _read_json(QUALITY_REPORT_PATH)
    lgb_card = _refresh_card_notes(artifacts_dir / "lgbm_card.json", _read_json(artifacts_dir / "lgbm_card.json"))
    cnn_card = _refresh_card_notes(artifacts_dir / "cnn_card.json", _read_json(artifacts_dir / "cnn_card.json"))

    # Inspect one real recent typhoon case inside SE Asia box on the test set (0.5-deg grid)
    storm_case_study: dict[str, Any] | None = None
    lat2d = np.broadcast_to(box_lats_deg()[:, None], (BOX_HEIGHT, BOX_WIDTH))
    lon2d = np.broadcast_to(box_lons_deg()[None, :], (BOX_HEIGHT, BOX_WIDTH))
    best_peak: tuple[float, date, int] | None = None
    for d in test_dates:
        s = load_date_sample(d, data_dir=data_dir)
        for l_idx, lh in enumerate(s.lead_hours):
            if lh not in (24, 48, 72):
                continue
            # Prefer a strong storm well inside the interior of the box (away from 5-deg border)
            inner = s.era5_wind_ms[l_idx, 10:-10, 10:-10]
            pk = float(np.max(inner))
            if best_peak is None or pk > best_peak[0]:
                best_peak = (pk, d, l_idx)
    if best_peak is not None:
        _, case_d, case_l_idx = best_peak
        case_lh = int(LEAD_HOURS[case_l_idx])
        case_s = load_date_sample(case_d, data_dir=data_dir)
        case_preds = loaded.predict_sample_all_leads(case_s, elev, lsm, lat2d, lon2d)
        raw_w = case_s.gfs_wind_ms[case_l_idx]
        era_w = case_s.era5_wind_ms[case_l_idx]
        ung_w = case_preds["cnn"]["wind"][case_l_idx]
        grd_w = case_preds["cnn_guarded"]["wind"][case_l_idx]
        # Peak grid point at GFS storm core inside interior (5-25N, 95-125E)
        inner_slice = (slice(10, -10), slice(10, -10))
        ri_in, ci_in = np.unravel_index(int(np.argmax(raw_w[inner_slice])), raw_w[inner_slice].shape)
        ri, ci = ri_in + 10, ci_in + 10
        storm_case_study = {
            "initDate": case_d.isoformat(),
            "leadHour": case_lh,
            "validTimeUtc": forecast_valid_time(case_d.isoformat(), case_lh, INIT_CYCLE_UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "peakLat": round(float(box_lats_deg()[ri]), 2),
            "peakLon": round(float(box_lons_deg()[ci]), 2),
            "boxMaxWindMs": {
                "rawGfs": round(float(np.max(raw_w[inner_slice])), 2),
                "cnnUnguarded": round(float(np.max(ung_w[inner_slice])), 2),
                "cnnGuarded": round(float(np.max(grd_w[inner_slice])), 2),
                "era5": round(float(np.max(era_w[inner_slice])), 2),
            },
            "atGfsCorePointMs": {
                "rawGfs": round(float(raw_w[ri, ci]), 2),
                "cnnUnguarded": round(float(ung_w[ri, ci]), 2),
                "cnnGuarded": round(float(grd_w[ri, ci]), 2),
                "era5": round(float(era_w[ri, ci]), 2),
            },
        }

    # Summarize wind storm guard impact on test set (all points & top-5% extremes)
    w_test = test_summary["byVariable"]["wind"]
    u_all = w_test["overallByRegion"]["box"].get("cnn")
    g_all = w_test["overallByRegion"]["box"].get("cnn_guarded")
    u_ext = w_test["extremesTop5"].get("cnn")
    g_ext = w_test["extremesTop5"].get("cnn_guarded")
    rmse_cost_pct = (
        round((g_all["rmse"] - u_all["rmse"]) / max(u_all["rmse"], 1e-6) * 100.0, 2)
        if (u_all and g_all and u_all["rmse"] and g_all["rmse"])
        else None
    )
    storm_guard_summary = {
        "lowMs": WIND_STORM_GUARD_LOW_MS,
        "highMs": WIND_STORM_GUARD_HIGH_MS,
        "tunedOn": "validation split only (44 dates, 2025-01-01..2025-06-22)",
        "testAllWind": {
            "rawGfs": w_test["overallByRegion"]["box"].get("raw_gfs"),
            "unguarded": u_all,
            "guarded": g_all,
            "rmseCostPct": rmse_cost_pct,
            "exceedsOnePctCost": bool(rmse_cost_pct is not None and rmse_cost_pct > 1.0),
            "bootstrapGuardedVsUnguarded": w_test["bootstrapGuardedVsUnguarded"].get("box"),
            "bootstrapGuardedVsRawGfs": w_test["bootstrapVsRawGfs"]["box"].get("cnn_guarded"),
            "bootstrapGuardedVsClimBias": w_test["bootstrapVsClimBias"]["box"].get("cnn_guarded"),
        },
        "testTop5Wind": {
            "thresholdMs": test_summary["extremeThresholds95"]["windMs"],
            "rawGfs": w_test["extremesTop5"].get("raw_gfs"),
            "unguarded": u_ext,
            "guarded": g_ext,
            "bootstrapGuardedVsUnguarded": w_test["bootstrapGuardedVsUnguarded"].get("extreme_top5"),
            "bootstrapGuardedVsRawGfs": (w_test["bootstrapExtremesTop5"].get("cnn_guarded") or {}).get("vsRawGfs"),
            "bootstrapGuardedVsClimBias": (w_test["bootstrapExtremesTop5"].get("cnn_guarded") or {}).get("vsClimBias"),
        },
        "stormCaseStudy": storm_case_study,
    }

    # Exact test-period SE Asia (5-25N, 100-115E) gfs_ml / raw_gfs RMSE ratios for live Drift Monitor
    drift_baseline: dict[str, Any] = {
        "region": "se_asia",
        "margin": 0.10,
        "marginDescription": "Warn when rolling RMSE ratio (gfs_ml / raw_gfs) exceeds test-period ratio by > +0.10 (or >= 1.0).",
        "ratios": {},
    }
    for v_key, ver_var in (("t2m", "temp"), ("wind", "wind")):
        drift_baseline["ratios"][ver_var] = {}
        for lh in (24, 72):
            lead_tbl = test_summary["byVariable"][v_key]["seAsiaByLead"].get(str(lh), {})
            r_gfs = (lead_tbl.get("raw_gfs") or {}).get("rmse")
            r_ml = (lead_tbl.get("cnn_guarded") or lead_tbl.get("cnn") or {}).get("rmse")
            if r_gfs and r_ml and r_gfs > 0:
                drift_baseline["ratios"][ver_var][str(lh)] = {
                    "testGfsRmse": round(float(r_gfs), 4),
                    "testGfsMlRmse": round(float(r_ml), 4),
                    "testRatio": round(float(r_ml / r_gfs), 4),
                }

    report = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evalElapsedSec": round(time.perf_counter() - started, 1),
        "region": {
            "name": "Southeast Asia Box",
            "bounds": "0–30°N, 90–130°E (0.5°, 61×81)",
            "seAsiaBox": "5–25°N, 100–115°E",
            "vietnamLand": "8–24°N, 102–110°E (ERA5 land mask ≥ 0.5)",
        },
        "splits": {
            "train": {"range": [train_dates[0].isoformat(), train_dates[-1].isoformat()], "nDays": len(train_dates)},
            "val": {"range": [val_dates[0].isoformat(), val_dates[-1].isoformat()], "nDays": len(val_dates)},
            "test": {"range": [test_dates[0].isoformat(), test_dates[-1].isoformat()], "nDays": len(test_dates)},
            "gapDays": 5,
            "leadHours": list(LEAD_HOURS),
        },
        "dataset": {
            "diskMB": quality.get("diskMB") if quality else None,
            "totalGridLeadSamples": quality.get("totalGridLeadSamples") if quality else None,
            "strideDays": quality.get("strideDays") if quality else None,
            "missingDatesCount": quality.get("missingGfsOrEra5Count") if quality else 0,
        },
        "gfsDriftNotes": list(GFS_DRIFT_NOTES),
        "gfsV16UpgradeNote": GFS_V16_UPGRADE_NOTE,
        "era5Attribution": ERA5_ATTRIBUTION_TEXT,
        "era5ConsistencyNote": ERA5_CONSISTENCY_NOTE,
        "era5ReanalysisNote": ERA5_REANALYSIS_NOTE,
        "stormGuard": storm_guard_summary,
        "driftBaseline": drift_baseline,
        "gate": gate,
        "validation": val_summary,
        "test": test_summary,
        "modelsMeta": {
            "lightgbm": {
                "trainTimeSec": lgb_card.get("totalTrainTimeSec") if lgb_card else None,
                "trainRows": lgb_card.get("trainRows") if lgb_card else None,
                "featureImportance": {
                    v: lgb_card["variables"][v]["featureImportance"][:12]
                    for v in TARGET_VARIABLES
                    if lgb_card and v in lgb_card.get("variables", {})
                },
                "learningCurve": {
                    v: lgb_card["variables"][v]["learningCurve"]
                    for v in TARGET_VARIABLES
                    if lgb_card and v in lgb_card.get("variables", {})
                },
            },
            "cnn": {
                "device": cnn_card.get("device") if cnn_card else None,
                "paramCount": cnn_card.get("paramCount") if cnn_card else None,
                "peakVramMB": cnn_card.get("peakVramMB") if cnn_card else None,
                "trainTimeSec": cnn_card.get("totalTrainTimeSec") if cnn_card else None,
                "bestEpoch": cnn_card.get("hyperparameters", {}).get("bestEpoch") if cnn_card else None,
                "learningCurve": cnn_card.get("learningCurve", []) if cnn_card else [],
            },
        },
    }

    out_path = artifacts_dir / "evaluation_report.json"
    tmp = out_path.with_name(f".{out_path.stem}.tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)

    # Also write a clean UI-facing copy to server/public/weather/training_report.json so the API/UI can read it
    pub_report = Path(__file__).resolve().parent.parent / "server" / "public" / "weather" / "training_report.json"
    pub_report.parent.mkdir(parents=True, exist_ok=True)
    tmp_pub = pub_report.with_name(f".{pub_report.stem}.tmp.{os.getpid()}.json")
    tmp_pub.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp_pub, pub_report)

    gc.collect()
    return report


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="Evaluate SE Asia ML bias-correction models vs baselines & IFS/AIFS")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap replicates (default 2000)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rep = run_evaluation(n_boot=args.n_boot, seed=args.seed)
    print("\n=== GATE DECISION ===")
    print(json.dumps(rep["gate"], indent=2))
    print("\n=== TEST SET OVERALL (0-30N, 90-130E BOX) ===")
    for v in TARGET_VARIABLES:
        print(f"\nVariable: {v}")
        for m, stats in rep["test"]["byVariable"][v]["overallByRegion"]["box"].items():
            ci_raw = rep["test"]["byVariable"][v]["bootstrapVsRawGfs"]["box"].get(m)
            ci_clim = rep["test"]["byVariable"][v]["bootstrapVsClimBias"]["box"].get(m)
            s_raw = f"vsGFS {ci_raw['diff']:+.4f} [{ci_raw['ciLow']:+.4f}, {ci_raw['ciHigh']:+.4f}]" if ci_raw and ci_raw["diff"] is not None else ""
            s_clim = f"vsClim {ci_clim['diff']:+.4f} [{ci_clim['ciLow']:+.4f}, {ci_clim['ciHigh']:+.4f}]" if ci_clim and ci_clim["diff"] is not None else ""
            bias_s = f"{stats['bias']:+.4f}" if stats["bias"] is not None else "n/a"
            print(f"  {m:10s}: RMSE={stats['rmse']} MAE={stats['mae']} Bias={bias_s} | {s_raw} | {s_clim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
