from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .baselines import ClimatologicalBiasModel
from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    ECMWF_TEST_DIR,
    GFS_ERA5_DIR,
    LEAD_HOURS,
    ML_ARTIFACTS_DIR,
    ML_MODELS_DIR,
    STATIC_FIELDS_PATH,
    WIND_STORM_GUARD_HIGH_MS,
    WIND_STORM_GUARD_LOW_MS,
    box_lats_deg,
    box_lons_deg,
    month_to_season,
)
from .dataset_io import (
    DateSample,
    list_available_dates,
    load_date_sample,
    load_ecmwf_baseline_sample,
    load_static_fields,
)
from .features import build_feature_cube, build_feature_matrix_from_cube, wind_storm_guard_weight
from .stations_io import (
    GHCNH_ATTRIBUTION_TEXT,
    ML_STATIONS_DIR,
    STATION_CATALOG_PATH,
    STATIONS_OBS_DIR,
    STANDARD_LAPSE_RATE_K_PER_KM,
    adjust_temperature_for_elevation,
    bilinear_sample_box,
    bilinear_sample_global_1deg,
    load_station_obs_arrays,
    match_nearest_within_window,
)

logger = logging.getLogger("ml.evaluate_stations")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PIPELINE_ARCHIVE_DIR = REPO_ROOT / "pipeline" / "archive"
DEFAULT_WEB_STATION_REPORT_PATH = REPO_ROOT / "server" / "public" / "weather" / "station_evaluation.json"
DEFAULT_BUNDLED_STATION_REPORT_PATH = ML_MODELS_DIR / "station_evaluation.json"

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261201

PRE_REGISTERED_DECISION_RULE = (
    "Pre-registered decision rule (locked before viewing station results): "
    "GFS-ML counts as 'closer to station observations than raw GFS' for a variable "
    "(elevation-adjusted 2m temperature or 10m wind speed) ONLY if the 95% paired "
    "day-level block-bootstrap CI (2,000 replicates) of RMSE(GFS-ML) - RMSE(Raw GFS) "
    "lies strictly below zero (ciHigh < 0) in BOTH the Vietnam subset AND the whole "
    "Southeast Asia box (0-30N, 90-130E). It counts as closer than station-calibrated GFS "
    "only under the exact same joint condition (ciHigh < 0 in BOTH Vietnam and whole box)."
)

LOCAL_TIME_LIMITATION_NOTE = (
    "Test valid times are 00Z and 12Z (07:00 and 19:00 local time in Vietnam, UTC+7), "
    "so daytime maximum (midday) and nighttime minimum temperatures are NOT covered by "
    "the 125-day test-set evaluation."
)

REPRESENTATIVENESS_NOTE = (
    "Grid-cell vs point representativeness: forecasts and ERA5 sit on a 0.5-degree (~50 km) "
    "grid sampled via bilinear interpolation, whereas GHCNh measures a point sensor at a "
    "specific station exposure/elevation. Temperature is elevation-adjusted at 6.5 K/km from "
    "ERA5 model terrain height to station elevation (raw unadjusted results are also reported). "
    "ERA5 is NOT independent of surface observations (it assimilates synoptic station reports) "
    "and is shown strictly as a reanalysis reference, NOT as ground truth."
)

STATION_BIAS_EXPLANATION_NOTE = (
    "A simple per-station bias subtraction (Station-Cal GFS, fitted on 2022-2024) beat GFS-ML "
    "at weather stations on both 2m temperature and 10m wind. Because GFS-ML is trained against "
    "0.5-degree ERA5 grid targets, it inherits systematic ERA5-vs-station target offsets "
    "(warm surface bias and open-grid vs sheltered-anemometer wind offset), whereas per-station "
    "bias subtraction removes each station's local offset directly."
)

WIND_HAZARD_NOTE = (
    "Station-like wind (typical sheltered surface anemometers) is systematically lower than "
    "open-exposure wind; accordingly, GFS-ML wind must NOT be used for storm hazard communication."
)


def compute_basic_metrics(pred: np.ndarray, obs: np.ndarray) -> dict[str, Any]:
    """Computes RMSE, MAE, bias (pred - obs), Pearson correlation, and sample count."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    o = np.asarray(obs, dtype=np.float64).ravel()
    valid = np.isfinite(p) & np.isfinite(o)
    n = int(np.sum(valid))
    if n == 0:
        return {"rmse": None, "mae": None, "bias": None, "corr": None, "n": 0}
    pv = p[valid]
    ov = o[valid]
    diff = pv - ov
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))
    corr: float | None = None
    if n >= 3:
        sp = float(np.std(pv))
        so = float(np.std(ov))
        if sp > 1e-12 and so > 1e-12:
            corr = float(np.corrcoef(pv, ov)[0, 1])
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "bias": round(bias, 4),
        "corr": round(corr, 4) if corr is not None and np.isfinite(corr) else None,
        "n": n,
    }


def paired_day_block_bootstrap_rmse(
    pred_model: np.ndarray,
    pred_ref: np.ndarray,
    obs: np.ndarray,
    day_ids: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """
    Paired day-level block bootstrap (resampling unique forecast days with replacement)
    for RMSE(model) - RMSE(ref) with 95% percentile CI.
    Negative diff & ciHigh < 0 => model is closer to station observations than ref.
    """
    pm = np.asarray(pred_model, dtype=np.float64).ravel()
    pr = np.asarray(pred_ref, dtype=np.float64).ravel()
    ob = np.asarray(obs, dtype=np.float64).ravel()
    days = np.asarray(day_ids).ravel()

    valid = np.isfinite(pm) & np.isfinite(pr) & np.isfinite(ob)
    if not np.any(valid):
        return {
            "nDays": 0,
            "nSamples": 0,
            "rmseModel": None,
            "rmseRef": None,
            "diff": None,
            "ciLow": None,
            "ciHigh": None,
            "significant": False,
            "significantlyBetter": False,
        }

    pm = pm[valid]
    pr = pr[valid]
    ob = ob[valid]
    days = days[valid]

    se_m = (pm - ob) ** 2
    se_r = (pr - ob) ** 2

    uniq_days, inv = np.unique(days, return_inverse=True)
    n_days = len(uniq_days)
    n_samples = len(pm)

    day_se_m = np.bincount(inv, weights=se_m, minlength=n_days).astype(np.float64)
    day_se_r = np.bincount(inv, weights=se_r, minlength=n_days).astype(np.float64)
    day_cnt = np.bincount(inv, minlength=n_days).astype(np.float64)

    rmse_m = float(np.sqrt(np.sum(day_se_m) / np.sum(day_cnt)))
    rmse_r = float(np.sqrt(np.sum(day_se_r) / np.sum(day_cnt)))
    point_diff = rmse_m - rmse_r

    if n_days < 2:
        return {
            "nDays": int(n_days),
            "nSamples": int(n_samples),
            "rmseModel": round(rmse_m, 4),
            "rmseRef": round(rmse_r, 4),
            "diff": round(point_diff, 4),
            "ciLow": round(point_diff, 4),
            "ciHigh": round(point_diff, 4),
            "significant": False,
            "significantlyBetter": False,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_resamples, n_days))
    tot_cnt = np.sum(day_cnt[idx], axis=1)
    boot_m = np.sqrt(np.sum(day_se_m[idx], axis=1) / tot_cnt)
    boot_r = np.sqrt(np.sum(day_se_r[idx], axis=1) / tot_cnt)
    boot_diffs = boot_m - boot_r

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    significant = bool((ci_low > 0.0) or (ci_high < 0.0))
    significantly_better = bool(ci_high < 0.0)

    return {
        "nDays": int(n_days),
        "nSamples": int(n_samples),
        "rmseModel": round(rmse_m, 4),
        "rmseRef": round(rmse_r, 4),
        "diff": round(point_diff, 4),
        "ciLow": round(float(ci_low), 4),
        "ciHigh": round(float(ci_high), 4),
        "significant": significant,
        "significantlyBetter": significantly_better,
    }


def evaluate_decision_rule(
    boot_box: dict[str, Any],
    boot_vn: dict[str, Any],
) -> dict[str, Any]:
    """
    Applies the pre-registered decision rule:
      closer ONLY IF ciHigh < 0 in BOTH Vietnam subset AND whole box.
    """
    box_better = bool(boot_box.get("significantlyBetter"))
    vn_better = bool(boot_vn.get("significantlyBetter"))
    passed = box_better and vn_better
    return {
        "passed": passed,
        "boxSignificantlyBetter": box_better,
        "vietnamSignificantlyBetter": vn_better,
        "boxDiff": boot_box.get("diff"),
        "boxCi": [boot_box.get("ciLow"), boot_box.get("ciHigh")],
        "vietnamDiff": boot_vn.get("diff"),
        "vietnamCi": [boot_vn.get("ciLow"), boot_vn.get("ciHigh")],
    }


class StationClimatologyBaseline:
    """
    Per-station, per-month, per-valid-hour (00Z / 12Z) mean station observation fitted
    STRICTLY on 2022-01-01..2024-12-31 observations (zero leakage from 2025-2026).
    """

    TRAIN_START_UTC = int(datetime(2022, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
    TRAIN_END_EXCLUSIVE_UTC = int(datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())

    def __init__(self) -> None:
        # lookup[(station_id, month, valid_hour)] = mean
        self.by_smh: dict[tuple[str, int, int], float] = {}
        self.by_sh: dict[tuple[str, int], float] = {}
        self.by_s: dict[str, float] = {}

    def fit_station(
        self,
        station_id: str,
        ts_s: np.ndarray,
        obs_vals: np.ndarray,
        *,
        valid_hours: Sequence[int] = (0, 12),
    ) -> None:
        # Restrict strictly to 2022-01-01 .. 2024-12-31
        # Build exact target timestamps in 2022..2024 at valid_hours
        targets_list: list[int] = []
        months_list: list[int] = []
        hours_list: list[int] = []
        cur = datetime(2022, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        end = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        while cur < end:
            for vh in valid_hours:
                dt = cur.replace(hour=vh)
                targets_list.append(int(dt.timestamp()))
                months_list.append(dt.month)
                hours_list.append(vh)
            cur += timedelta(days=1)

        # Slice raw obs strictly inside [2021-12-31T23:30Z, 2025-01-01T00:00Z) so ZERO 2025 obs enter
        mask_tr = (ts_s >= self.TRAIN_START_UTC - 1800) & (ts_s < self.TRAIN_END_EXCLUSIVE_UTC)
        ts_tr = ts_s[mask_tr]
        vals_tr = obs_vals[mask_tr]

        matched = match_nearest_within_window(
            ts_tr,
            vals_tr,
            np.asarray(targets_list, dtype=np.int64),
            window_sec=1800,
        )
        months = np.asarray(months_list, dtype=np.int32)
        hours = np.asarray(hours_list, dtype=np.int32)

        finite = np.isfinite(matched)
        if not np.any(finite):
            return
        self.by_s[station_id] = float(np.mean(matched[finite]))
        for vh in valid_hours:
            mh = finite & (hours == vh)
            if np.any(mh):
                self.by_sh[(station_id, vh)] = float(np.mean(matched[mh]))
            for mo in range(1, 13):
                mmh = mh & (months == mo)
                if int(np.sum(mmh)) >= 3:
                    self.by_smh[(station_id, mo, vh)] = float(np.mean(matched[mmh]))

    def predict_one(self, station_id: str, month: int, valid_hour: int) -> float:
        val = self.by_smh.get((station_id, month, valid_hour))
        if val is not None:
            return val
        val = self.by_sh.get((station_id, valid_hour))
        if val is not None:
            return val
        return self.by_s.get(station_id, float("nan"))


class StationCalibratedGfsBaseline:
    """
    Station-calibrated GFS: raw_gfs - mean_train_error(station, month), where
    mean_train_error = mean(gfs_forecast - obs) over the 2022-2024 training dates ONLY.
    """

    def __init__(self, *, non_negative: bool = False) -> None:
        self.non_negative = non_negative
        self.bias_sm: dict[tuple[str, int], float] = {}
        self.bias_s: dict[str, float] = {}

    def fit(
        self,
        station_ids: Sequence[str],
        months: np.ndarray,
        gfs_vals: np.ndarray,
        obs_vals: np.ndarray,
    ) -> None:
        """
        gfs_vals, obs_vals: shape (n_samples_total, n_stations) over 2022-2024 training split ONLY.
        months: shape (n_samples_total,) int in 1..12 (valid-time month).
        """
        errs = np.asarray(gfs_vals, dtype=np.float64) - np.asarray(obs_vals, dtype=np.float64)
        mo_arr = np.asarray(months, dtype=np.int32)
        for s_idx, sid in enumerate(station_ids):
            col = errs[:, s_idx]
            fin = np.isfinite(col)
            if not np.any(fin):
                continue
            self.bias_s[sid] = float(np.mean(col[fin]))
            for mo in range(1, 13):
                m_mask = fin & (mo_arr == mo)
                if int(np.sum(m_mask)) >= 5:
                    self.bias_sm[(sid, mo)] = float(np.mean(col[m_mask]))

    def predict(self, station_id: str, month: int, gfs_val: float) -> float:
        if not np.isfinite(gfs_val):
            return float("nan")
        b = self.bias_sm.get((station_id, month), self.bias_s.get(station_id, 0.0))
        out = gfs_val - b
        if self.non_negative:
            out = max(0.0, out)
        return float(out)


class _M5GridModels:
    """Loads the M5 grid models (clim_bias, LightGBM, U-Net CNN weights_only=True) for test inference."""

    def __init__(self, artifacts_dir: Path = ML_ARTIFACTS_DIR) -> None:
        import lightgbm as lgb
        import torch
        from .train_cnn import BiasCorrectionUNet

        self._torch = torch
        self.clim = ClimatologicalBiasModel.load(artifacts_dir / "clim_bias.npz")
        self.lgb_t2m = lgb.Booster(model_file=str(artifacts_dir / "lgbm_t2m.txt"))
        self.lgb_wind = lgb.Booster(model_file=str(artifacts_dir / "lgbm_wind.txt"))

        ckpt_path = ML_MODELS_DIR / "cnn_seasia.pt"
        if not ckpt_path.is_file():
            ckpt_path = artifacts_dir / "cnn_seasia.pt"

        self.cnn_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.cnn_device, weights_only=True)
        net = BiasCorrectionUNet(
            in_channels=int(ckpt["in_channels"]),
            base_ch=int(ckpt["base_ch"]),
            out_channels=2,
        ).to(self.cnn_device)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        self.cnn = net
        raw_m = ckpt["ch_mean"]
        raw_s = ckpt["ch_std"]
        self.ch_mean = (
            raw_m.detach().cpu().numpy().astype(np.float32)
            if isinstance(raw_m, torch.Tensor)
            else np.asarray(raw_m, dtype=np.float32)
        )
        self.ch_std = (
            raw_s.detach().cpu().numpy().astype(np.float32)
            if isinstance(raw_s, torch.Tensor)
            else np.asarray(raw_s, dtype=np.float32)
        )

    def predict_date_grids(
        self,
        sample: DateSample,
        elev_box: np.ndarray,
        lsm_box: np.ndarray,
        lat2d: np.ndarray,
        lon2d: np.ndarray,
    ) -> dict[str, dict[str, np.ndarray]]:
        torch = self._torch
        n_leads = len(sample.lead_hours)
        clim_t = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
        clim_w = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
        lgb_t = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
        lgb_w = np.empty((n_leads, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
        cubes = np.empty((n_leads, len(self.ch_mean), BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)

        for li, lh in enumerate(sample.lead_hours):
            vt = datetime(
                sample.init_date.year,
                sample.init_date.month,
                sample.init_date.day,
                0,
                0,
                0,
                tzinfo=timezone.utc,
            ) + timedelta(hours=int(lh))

            dt_c = self.clim.predict_delta("t2m", vt.month, int(lh))
            dw_c = self.clim.predict_delta("wind", vt.month, int(lh))
            clim_t[li] = sample.gfs_t2m_c[li] + dt_c
            clim_w[li] = np.clip(sample.gfs_wind_ms[li] + dw_c, 0.0, None)

            cube = build_feature_cube(
                gfs_t2m_c=sample.gfs_t2m_c[li],
                gfs_u10=sample.gfs_u10[li],
                gfs_v10=sample.gfs_v10[li],
                gfs_mslp_hpa=sample.gfs_mslp_hpa[li],
                lead_hour=int(lh),
                valid_time_utc=vt,
                elevation_m=elev_box,
                land_sea_mask=lsm_box,
                lat2d=lat2d,
                lon2d=lon2d,
            )
            cubes[li] = cube
            mat = build_feature_matrix_from_cube(cube)
            lgb_t[li] = sample.gfs_t2m_c[li] + self.lgb_t2m.predict(mat).astype(np.float32).reshape(BOX_HEIGHT, BOX_WIDTH)
            lgb_w[li] = np.clip(
                sample.gfs_wind_ms[li] + self.lgb_wind.predict(mat).astype(np.float32).reshape(BOX_HEIGHT, BOX_WIDTH),
                0.0,
                None,
            )

        norm_x = (cubes - self.ch_mean[None, :, None, None]) / self.ch_std[None, :, None, None]
        with torch.no_grad():
            pred = self.cnn(torch.from_numpy(norm_x).to(self.cnn_device)).cpu().numpy()

        cnn_dt = pred[:, 0].astype(np.float32)
        cnn_dw = pred[:, 1].astype(np.float32)
        guard_w = wind_storm_guard_weight(
            sample.gfs_wind_ms,
            low_ms=WIND_STORM_GUARD_LOW_MS,
            high_ms=WIND_STORM_GUARD_HIGH_MS,
        )

        cnn_t = sample.gfs_t2m_c + cnn_dt
        cnn_w_unguarded = np.clip(sample.gfs_wind_ms + cnn_dw, 0.0, None)
        cnn_w_guarded = np.clip(sample.gfs_wind_ms + cnn_dw * guard_w, 0.0, None)

        return {
            "t2m": {
                "raw_gfs": sample.gfs_t2m_c,
                "clim_bias": clim_t,
                "lightgbm": lgb_t,
                "cnn_unguarded": cnn_t,
                "gfs_ml": cnn_t,
                "era5_ref": sample.era5_t2m_c,
            },
            "wind": {
                "raw_gfs": sample.gfs_wind_ms,
                "clim_bias": clim_w,
                "lightgbm": lgb_w,
                "cnn_unguarded": cnn_w_unguarded,
                "gfs_ml": cnn_w_guarded,
                "era5_ref": sample.era5_wind_ms,
            },
        }


def _evaluate_variable_suite(
    *,
    var: str,
    stations: list[dict[str, Any]],
    preds_by_model: dict[str, np.ndarray],  # shape (D, L, S)
    obs: np.ndarray,                        # shape (D, L, S)
    test_dates: list[date],
    lead_hours: Sequence[int],
    include_scatter: bool = True,
) -> dict[str, Any]:
    """
    Runs full stratified metrics, 2,000-rep paired day-level block bootstraps, pre-registered
    decision rule, per-station stats, and downsampled scatter payload for one variable.
    """
    n_days, n_leads, n_st = obs.shape
    model_names = list(preds_by_model.keys())

    # Broadcast day indices, leads, seasons, station metadata across (D, L, S)
    day_idx_3d = np.broadcast_to(np.arange(n_days, dtype=np.int32)[:, None, None], (n_days, n_leads, n_st))
    lead_3d = np.broadcast_to(np.asarray(lead_hours, dtype=np.int32)[None, :, None], (n_days, n_leads, n_st))

    # Valid-time season per (d, l)
    seasons_2d = np.empty((n_days, n_leads), dtype="<U3")
    for di, d in enumerate(test_dates):
        for li, lh in enumerate(lead_hours):
            vt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(hours=int(lh))
            seasons_2d[di, li] = month_to_season(vt.month)
    seasons_3d = np.broadcast_to(seasons_2d[:, :, None], (n_days, n_leads, n_st))

    is_vn = np.asarray([bool(s["isVietnam"]) for s in stations], dtype=bool)
    regions = np.asarray([str(s["region"]) for s in stations])
    is_coastal = np.asarray([bool(s["isCoastalOrIsland"]) for s in stations], dtype=bool)

    domain_station_masks: dict[str, np.ndarray] = {
        "box": np.ones(n_st, dtype=bool),
        "vietnam": is_vn,
        "vietnam_north": regions == "vietnam_north",
        "vietnam_central": regions == "vietnam_central",
        "vietnam_south": regions == "vietnam_south",
        "rest_of_box": ~is_vn,
        "inland_only": ~is_coastal,
        "coastal_island_only": is_coastal,
        "vietnam_inland_only": is_vn & (~is_coastal),
    }

    overall_by_domain: dict[str, Any] = {}
    bootstrap_by_domain: dict[str, Any] = {}

    for dom_key, st_mask in domain_station_masks.items():
        st_count = int(np.sum(st_mask))
        if st_count == 0:
            overall_by_domain[dom_key] = {"nStations": 0, "nDays": 0, "models": {}}
            bootstrap_by_domain[dom_key] = {}
            continue

        obs_sub = obs[:, :, st_mask]
        day_sub = day_idx_3d[:, :, st_mask]

        # Count active days where obs & raw_gfs are valid
        fin_ref = np.isfinite(obs_sub) & np.isfinite(preds_by_model["raw_gfs"][:, :, st_mask])
        active_days = int(len(np.unique(day_sub[fin_ref]))) if np.any(fin_ref) else 0

        dom_models: dict[str, Any] = {}
        for m in model_names:
            dom_models[m] = compute_basic_metrics(preds_by_model[m][:, :, st_mask], obs_sub)

        overall_by_domain[dom_key] = {
            "nStations": st_count,
            "nDays": active_days,
            "nPairedRawGfs": int(np.sum(fin_ref)),
            "models": dom_models,
        }

        # Paired day-level block bootstraps vs raw_gfs, station_cal_gfs, station_clim, ifs, aifs
        if dom_key in ("box", "vietnam", "inland_only", "coastal_island_only", "vietnam_inland_only", "rest_of_box"):
            b_vs_raw: dict[str, Any] = {}
            b_vs_cal: dict[str, Any] = {}
            b_vs_clim: dict[str, Any] = {}
            b_vs_ifs: dict[str, Any] = {}
            b_vs_aifs: dict[str, Any] = {}
            for m in model_names:
                if m != "raw_gfs":
                    b_vs_raw[m] = paired_day_block_bootstrap_rmse(
                        preds_by_model[m][:, :, st_mask],
                        preds_by_model["raw_gfs"][:, :, st_mask],
                        obs_sub,
                        day_sub,
                    )
                if m != "station_cal_gfs" and "station_cal_gfs" in preds_by_model:
                    b_vs_cal[m] = paired_day_block_bootstrap_rmse(
                        preds_by_model[m][:, :, st_mask],
                        preds_by_model["station_cal_gfs"][:, :, st_mask],
                        obs_sub,
                        day_sub,
                    )
                if m != "station_clim" and "station_clim" in preds_by_model:
                    b_vs_clim[m] = paired_day_block_bootstrap_rmse(
                        preds_by_model[m][:, :, st_mask],
                        preds_by_model["station_clim"][:, :, st_mask],
                        obs_sub,
                        day_sub,
                    )
                if m != "ifs" and "ifs" in preds_by_model:
                    b_vs_ifs[m] = paired_day_block_bootstrap_rmse(
                        preds_by_model[m][:, :, st_mask],
                        preds_by_model["ifs"][:, :, st_mask],
                        obs_sub,
                        day_sub,
                    )
                if m != "aifs" and "aifs" in preds_by_model:
                    b_vs_aifs[m] = paired_day_block_bootstrap_rmse(
                        preds_by_model[m][:, :, st_mask],
                        preds_by_model["aifs"][:, :, st_mask],
                        obs_sub,
                        day_sub,
                    )
            bootstrap_by_domain[dom_key] = {
                "vsRawGfs": b_vs_raw,
                "vsStationCalGfs": b_vs_cal,
                "vsStationClim": b_vs_clim,
                "vsIfs": b_vs_ifs,
                "vsAifs": b_vs_aifs,
            }

    # By lead hour (for box and vietnam)
    by_lead: dict[str, dict[str, Any]] = {}
    for dom_key in ("box", "vietnam"):
        st_mask = domain_station_masks[dom_key]
        by_lead[dom_key] = {}
        for li, lh in enumerate(lead_hours):
            obs_l = obs[:, li, st_mask]
            by_lead[dom_key][str(lh)] = {
                m: compute_basic_metrics(preds_by_model[m][:, li, st_mask], obs_l)
                for m in model_names
            }

    # By season (for box and vietnam)
    by_season: dict[str, dict[str, Any]] = {}
    for dom_key in ("box", "vietnam"):
        st_mask = domain_station_masks[dom_key]
        by_season[dom_key] = {}
        obs_d = obs[:, :, st_mask]
        seas_d = seasons_3d[:, :, st_mask]
        for scode in ("DJF", "MAM", "JJA", "SON"):
            smask = seas_d == scode
            by_season[dom_key][scode] = {
                m: compute_basic_metrics(preds_by_model[m][:, :, st_mask][smask], obs_d[smask])
                for m in model_names
            }

    # Extremes: top 5% observed values (hottest 5% / windiest 5%) for box and vietnam
    extremes_top5: dict[str, Any] = {}
    for dom_key in ("box", "vietnam"):
        st_mask = domain_station_masks[dom_key]
        obs_d = obs[:, :, st_mask]
        day_d = day_idx_3d[:, :, st_mask]
        fin = np.isfinite(obs_d) & np.isfinite(preds_by_model["raw_gfs"][:, :, st_mask])
        if not np.any(fin):
            extremes_top5[dom_key] = {"threshold": None, "models": {}, "bootstrapVsRawGfs": {}}
            continue
        p95 = float(np.percentile(obs_d[fin], 95.0))
        emask = fin & (obs_d >= p95)
        extremes_top5[dom_key] = {
            "threshold": round(p95, 2),
            "nSamples": int(np.sum(emask)),
            "models": {
                m: compute_basic_metrics(preds_by_model[m][:, :, st_mask][emask], obs_d[emask])
                for m in model_names
            },
            "bootstrapVsRawGfs": {
                m: paired_day_block_bootstrap_rmse(
                    preds_by_model[m][:, :, st_mask][emask],
                    preds_by_model["raw_gfs"][:, :, st_mask][emask],
                    obs_d[emask],
                    day_d[emask],
                )
                for m in ("gfs_ml", "cnn_unguarded", "station_cal_gfs", "ifs", "aifs", "era5_ref")
                if m in preds_by_model
            },
        }

    # Pre-registered decision rule for GFS-ML
    decision_rule_outcome = {
        "closerThanRawGfs": evaluate_decision_rule(
            bootstrap_by_domain["box"]["vsRawGfs"]["gfs_ml"],
            bootstrap_by_domain["vietnam"]["vsRawGfs"]["gfs_ml"],
        ),
        "closerThanStationCalGfs": evaluate_decision_rule(
            bootstrap_by_domain["box"]["vsStationCalGfs"]["gfs_ml"],
            bootstrap_by_domain["vietnam"]["vsStationCalGfs"]["gfs_ml"],
        ),
        "closerThanStationClim": evaluate_decision_rule(
            bootstrap_by_domain["box"]["vsStationClim"]["gfs_ml"],
            bootstrap_by_domain["vietnam"]["vsStationClim"]["gfs_ml"],
        ),
    }

    # Per-station metrics & downsampled scatter (compact, zero raw timestamps)
    per_station: list[dict[str, Any]] = []
    scatter_by_station: dict[str, Any] = {}
    scatter_models = [m for m in ("raw_gfs", "gfs_ml", "station_cal_gfs", "ifs", "aifs", "era5_ref") if m in preds_by_model]

    for s_idx, st in enumerate(stations):
        obs_s = obs[:, :, s_idx].ravel()
        m_raw = compute_basic_metrics(preds_by_model["raw_gfs"][:, :, s_idx], obs_s)
        m_ml = compute_basic_metrics(preds_by_model["gfs_ml"][:, :, s_idx], obs_s)
        m_cal = compute_basic_metrics(preds_by_model["station_cal_gfs"][:, :, s_idx], obs_s)
        m_ifs = compute_basic_metrics(preds_by_model["ifs"][:, :, s_idx], obs_s)
        m_aifs = compute_basic_metrics(preds_by_model["aifs"][:, :, s_idx], obs_s)
        m_era5 = compute_basic_metrics(preds_by_model["era5_ref"][:, :, s_idx], obs_s)

        rmse_delta = (
            round(m_ml["rmse"] - m_raw["rmse"], 4)
            if m_ml["rmse"] is not None and m_raw["rmse"] is not None
            else None
        )
        per_station.append(
            {
                "id": st["id"],
                "name": st["name"],
                "country": st["country"],
                "countryCode": st["countryCode"],
                "wmoId": st["wmoId"],
                "icaoId": st["icaoId"],
                "region": st["region"],
                "isVietnam": st["isVietnam"],
                "lat": st["lat"],
                "lon": st["lon"],
                "elevationM": st["elevationM"],
                "modelElevM": st["modelElevM"],
                "landFraction": st["landFraction"],
                "isCoastalOrIsland": st["isCoastalOrIsland"],
                "n": m_raw["n"],
                "rmseRawGfs": m_raw["rmse"],
                "rmseGfsMl": m_ml["rmse"],
                "rmseDelta": rmse_delta,
                "rmseStationCal": m_cal["rmse"],
                "rmseIfs": m_ifs["rmse"],
                "rmseAifs": m_aifs["rmse"],
                "rmseEra5Ref": m_era5["rmse"],
                "biasRawGfs": m_raw["bias"],
                "biasGfsMl": m_ml["bias"],
                "corrRawGfs": m_raw["corr"],
                "corrGfsMl": m_ml["corr"],
            }
        )

        if include_scatter:
            # Downsample up to 40 evenly-spaced valid paired points per station (no timestamps!)
            valid_idx = np.where(
                np.isfinite(obs_s)
                & np.isfinite(preds_by_model["raw_gfs"][:, :, s_idx].ravel())
                & np.isfinite(preds_by_model["gfs_ml"][:, :, s_idx].ravel())
            )[0]
            if len(valid_idx) > 0:
                if len(valid_idx) > 40:
                    picks = valid_idx[np.linspace(0, len(valid_idx) - 1, 40, dtype=np.int32)]
                else:
                    picks = valid_idx
                entry: dict[str, list[float | None]] = {
                    "obs": [round(float(obs_s[i]), 2) for i in picks]
                }
                for sm in scatter_models:
                    arr_s = preds_by_model[sm][:, :, s_idx].ravel()
                    entry[sm] = [
                        round(float(arr_s[i]), 2) if np.isfinite(arr_s[i]) else None
                        for i in picks
                    ]
                scatter_by_station[st["id"]] = entry

    return {
        "overallByDomain": overall_by_domain,
        "bootstrapByDomain": bootstrap_by_domain,
        "byLead": by_lead,
        "bySeason": by_season,
        "extremesTop5": extremes_top5,
        "decisionRule": decision_rule_outcome,
        "perStation": per_station,
        "scatterByStation": scatter_by_station,
    }


def evaluate_operational_archive(
    *,
    archive_dir: Path = DEFAULT_PIPELINE_ARCHIVE_DIR,
    t2m_stations: list[dict[str, Any]],
    wind_stations: list[dict[str, Any]],
    obs_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """
    Part B.8: Evaluates archived live pipeline outputs (GFS, GFS-ML, IFS, AIFS; 00Z & 12Z
    cycles; all archived 6h leads 6..120h) against recent GHCNh station observations,
    specifically separating in-distribution (00Z trained leads) from unseen cycles/leads
    and unseen diurnal valid hours (06Z/18Z = 13:00/01:00 ICT).
    """
    models = ("gfs", "gfs_ml", "ifs", "aifs")
    runs_by_model: dict[str, dict[str, Path]] = {}
    for m in models:
        mdir = archive_dir / m
        if mdir.is_dir():
            runs_by_model[m] = {p.stem: p for p in sorted(mdir.glob("*.npz"))}
        else:
            runs_by_model[m] = {}

    common_runs = sorted(set(runs_by_model["gfs"].keys()) & set(runs_by_model["gfs_ml"].keys()))
    if not common_runs:
        return {"available": False, "reason": "No common archived GFS & GFS-ML runs found."}

    trained_leads = {12, 24, 48, 72, 96, 120}

    def _eval_var(var_key: str, stations: list[dict[str, Any]]) -> dict[str, Any]:
        lats = [s["lat"] for s in stations]
        lons = [s["lon"] for s in stations]
        st_elev = np.asarray([s["elevationM"] for s in stations], dtype=np.float32)
        mod_elev = np.asarray([s["modelElevM"] for s in stations], dtype=np.float32)
        is_vn = np.asarray([bool(s["isVietnam"]) for s in stations], dtype=bool)
        n_st = len(stations)

        buckets = (
            "all_archived",
            "trained_exact_00z",
            "unseen_cycle_or_lead_00z12z",
            "unseen_valid_06z18z",
            "cycle_00z_all_leads",
            "cycle_12z_all_leads",
        )
        # Store flat arrays per bucket per model
        buf_obs: dict[str, list[np.ndarray]] = {b: [] for b in buckets}
        buf_day: dict[str, list[np.ndarray]] = {b: [] for b in buckets}
        buf_vn: dict[str, list[np.ndarray]] = {b: [] for b in buckets}
        buf_pred: dict[str, dict[str, list[np.ndarray]]] = {
            b: {m: [] for m in models} for b in buckets
        }

        cycles_seen: set[str] = set()
        valid_hours_seen: set[int] = set()
        min_vt: datetime | None = None
        max_vt: datetime | None = None
        matched_runs = 0

        for run_id in common_runs:
            # Parse YYYY-MM-DDTHH-00-00Z
            try:
                init_dt = datetime.strptime(run_id, "%Y-%m-%dT%H-%M-%SZ").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            cycle_hr = init_dt.hour
            cycles_seen.add(f"{cycle_hr:02d}Z")
            day_int = int(init_dt.strftime("%Y%m%d"))

            # Load archived fields for available models
            loaded: dict[str, dict[int, np.ndarray]] = {}
            for m in models:
                p = runs_by_model[m].get(run_id)
                if p is None:
                    continue
                with np.load(p, allow_pickle=False) as d:
                    lhs = [int(x) for x in d["lead_hours"].tolist()]
                    if var_key == "t2m":
                        base_k = float(d["t2m_base_k"])
                        arr = d["t2m_c_f16"].astype(np.float32) + (base_k - 273.15)
                    else:
                        arr = d["wind_speed_ms_f16"].astype(np.float32)
                    loaded[m] = {lh: arr[i] for i, lh in enumerate(lhs)}

            gfs_leads = sorted(lh for lh in loaded.get("gfs", {}) if lh > 0 and lh in loaded.get("gfs_ml", {}))
            if not gfs_leads:
                continue

            # Precompute target valid timestamps for this run
            vts = [init_dt + timedelta(hours=lh) for lh in gfs_leads]
            vt_ts = np.asarray([int(vt.timestamp()) for vt in vts], dtype=np.int64)

            # Match station observations across all stations for this run's valid times
            obs_mat = np.full((len(gfs_leads), n_st), np.nan, dtype=np.float32)
            for s_idx, st in enumerate(stations):
                ts_s, t_arr, w_arr = obs_cache[st["id"]]
                vals_arr = t_arr if var_key == "t2m" else w_arr
                obs_mat[:, s_idx] = match_nearest_within_window(ts_s, vals_arr, vt_ts, window_sec=1800)

            if not np.any(np.isfinite(obs_mat)):
                continue
            matched_runs += 1

            for li, lh in enumerate(gfs_leads):
                obs_row = obs_mat[li]
                if not np.any(np.isfinite(obs_row)):
                    continue
                vt = vts[li]
                vh = vt.hour
                valid_hours_seen.add(vh)
                if min_vt is None or vt < min_vt:
                    min_vt = vt
                if max_vt is None or vt > max_vt:
                    max_vt = vt

                # Sample each model at stations
                sampled_m: dict[str, np.ndarray] = {}
                for m in models:
                    grid = loaded.get(m, {}).get(lh)
                    if grid is None:
                        sampled_m[m] = np.full(n_st, np.nan, dtype=np.float32)
                    else:
                        vals = bilinear_sample_global_1deg(grid, lats, lons)
                        if var_key == "t2m":
                            vals = adjust_temperature_for_elevation(vals, mod_elev, st_elev).astype(np.float32)
                        sampled_m[m] = vals

                row_buckets = ["all_archived"]
                if cycle_hr == 0:
                    row_buckets.append("cycle_00z_all_leads")
                elif cycle_hr == 12:
                    row_buckets.append("cycle_12z_all_leads")

                if cycle_hr == 0 and lh in trained_leads:
                    row_buckets.append("trained_exact_00z")
                elif vh in (0, 12):
                    row_buckets.append("unseen_cycle_or_lead_00z12z")
                else:
                    row_buckets.append("unseen_valid_06z18z")

                day_vec = np.full(n_st, day_int, dtype=np.int32)
                for b in row_buckets:
                    buf_obs[b].append(obs_row)
                    buf_day[b].append(day_vec)
                    buf_vn[b].append(is_vn)
                    for m in models:
                        buf_pred[b][m].append(sampled_m[m])

        out_buckets: dict[str, Any] = {}
        for b in buckets:
            if not buf_obs[b]:
                out_buckets[b] = {"box": {"models": {}, "bootstrapGfsMlVsGfs": None}, "vietnam": {"models": {}, "bootstrapGfsMlVsGfs": None}}
                continue
            o_all = np.concatenate(buf_obs[b])
            d_all = np.concatenate(buf_day[b])
            vn_all = np.concatenate(buf_vn[b])
            p_all = {m: np.concatenate(buf_pred[b][m]) for m in models}

            b_res: dict[str, Any] = {}
            for dom, dmask in (("box", np.ones_like(vn_all, dtype=bool)), ("vietnam", vn_all)):
                dom_models = {m: compute_basic_metrics(p_all[m][dmask], o_all[dmask]) for m in models}
                boot = paired_day_block_bootstrap_rmse(
                    p_all["gfs_ml"][dmask],
                    p_all["gfs"][dmask],
                    o_all[dmask],
                    d_all[dmask],
                )
                b_res[dom] = {
                    "models": dom_models,
                    "bootstrapGfsMlVsGfs": boot,
                    "gfsMlWorseThanRawGfs": bool(
                        boot["diff"] is not None and boot["diff"] > 0.0
                    ),
                    "gfsMlSignificantlyWorse": bool(
                        boot["ciLow"] is not None and boot["ciLow"] > 0.0
                    ),
                }
            out_buckets[b] = b_res

        return {
            "matchedRuns": matched_runs,
            "cycles": sorted(cycles_seen),
            "validHoursUtc": sorted(valid_hours_seen),
            "validPeriod": [
                min_vt.strftime("%Y-%m-%dT%H:%MZ") if min_vt else None,
                max_vt.strftime("%Y-%m-%dT%H:%MZ") if max_vt else None,
            ],
            "buckets": out_buckets,
        }

    base_t2m = _eval_var("t2m", t2m_stations)
    base_wind = _eval_var("wind", wind_stations)

    # Also evaluate cached unseen 06Z/18Z operational GFS frames (before vs after Step 8 diurnal gating)
    diurnal_cache = STATIONS_OBS_DIR.parent / "operational_06z18z_cache.npz"
    before_fix: dict[str, Any] = {}
    fix_applied = False
    validated_policy = (
        "Smooth cos²(π·hour/12) diurnal validity weight: 1.0 at validated 00Z/12Z valid hours "
        "(07:00/19:00 ICT), 0.5 at 03Z/09Z/15Z/21Z, and 0.0 (unmodified GFS) at unvalidated "
        "06Z/18Z hours (13:00/01:00 ICT) and outside leads 12–120h."
    )

    if diurnal_cache.is_file():
        from .config import GLOBAL_COL_END, GLOBAL_COL_START, GLOBAL_ROW_END, GLOBAL_ROW_START
        from .inference import ProductionBiasCorrector

        dc = np.load(diurnal_cache, allow_pickle=False)
        init_ts = dc["init_ts"]
        lhs_d = dc["lead_hours"]
        tk_d = dc["temp_k"]
        u_d = dc["u10"]
        v_d = dc["v10"]
        p_d = dc["pressure_pa"]
        n_f = len(init_ts)

        corr = ProductionBiasCorrector()
        rs = slice(GLOBAL_ROW_START, GLOBAL_ROW_END)
        cs = slice(GLOBAL_COL_START, GLOBAL_COL_END)
        g_t = np.full((361, 720), 295.0, dtype=np.float32)
        g_u = np.zeros((361, 720), dtype=np.float32)
        g_v = np.zeros((361, 720), dtype=np.float32)
        g_p = np.full((361, 720), 101300.0, dtype=np.float32)

        raw_t = tk_d - np.float32(273.15)
        raw_w = np.hypot(u_d, v_d).astype(np.float32)
        ml_before_t = np.empty_like(raw_t)
        ml_before_w = np.empty_like(raw_w)
        ml_after_t = np.empty_like(raw_t)
        ml_after_w = np.empty_like(raw_w)
        valid_ts = np.empty(n_f, dtype=np.int64)
        valid_hr = np.empty(n_f, dtype=np.int32)
        day_ids = np.empty(n_f, dtype=np.int32)

        for i in range(n_f):
            rt = datetime.fromtimestamp(int(init_ts[i]), tz=timezone.utc)
            lh = int(lhs_d[i])
            vt = rt + timedelta(hours=lh)
            valid_ts[i] = int(vt.timestamp())
            valid_hr[i] = vt.hour
            day_ids[i] = int(vt.strftime("%Y%m%d"))
            g_t[rs, cs] = tk_d[i]
            g_u[rs, cs] = u_d[i]
            g_v[rs, cs] = v_d[i]
            g_p[rs, cs] = p_d[i]

            out_bef = corr.apply_to_global_gfs(
                temp_k=g_t, u10=g_u, v10=g_v, pressure_pa=g_p, lead_hour=lh, valid_time_utc=vt, enforce_validated_hours=False
            )
            ml_before_t[i] = out_bef["temp_k"][rs, cs] - np.float32(273.15)
            ml_before_w[i] = np.hypot(out_bef["u10"][rs, cs], out_bef["v10"][rs, cs])

            out_aft = corr.apply_to_global_gfs(
                temp_k=g_t, u10=g_u, v10=g_v, pressure_pa=g_p, lead_hour=lh, valid_time_utc=vt, enforce_validated_hours=True
            )
            ml_after_t[i] = out_aft["temp_k"][rs, cs] - np.float32(273.15)
            ml_after_w[i] = np.hypot(out_aft["u10"][rs, cs], out_aft["v10"][rs, cs])

        def _score_diurnal(
            vk: str,
            st_list: list[dict[str, Any]],
            raw_g: np.ndarray,
            ml_g: np.ndarray,
        ) -> dict[str, Any]:
            lats = [s["lat"] for s in st_list]
            lons = [s["lon"] for s in st_list]
            is_vn = np.asarray([bool(s["isVietnam"]) for s in st_list], dtype=bool)
            raw_p = bilinear_sample_box(raw_g, lats, lons)
            ml_p = bilinear_sample_box(ml_g, lats, lons)
            if vk == "t2m":
                me = np.asarray([s["modelElevM"] for s in st_list], dtype=np.float32)
                se = np.asarray([s["elevationM"] for s in st_list], dtype=np.float32)
                raw_p = adjust_temperature_for_elevation(raw_p, me[None, :], se[None, :])
                ml_p = adjust_temperature_for_elevation(ml_p, me[None, :], se[None, :])
            obs_m = np.full((n_f, len(st_list)), np.nan, dtype=np.float32)
            for si, st in enumerate(st_list):
                ts_s, ta, wa = obs_cache[st["id"]]
                obs_m[:, si] = match_nearest_within_window(ts_s, ta if vk == "t2m" else wa, valid_ts, window_sec=1800)
            day_m = np.broadcast_to(day_ids[:, None], obs_m.shape)

            res_b: dict[str, Any] = {}
            for b_key, h_mask in (
                ("unseen_valid_06z18z", np.ones(n_f, dtype=bool)),
                ("unseen_valid_06z", valid_hr == 6),
                ("unseen_valid_18z", valid_hr == 18),
            ):
                b_dom: dict[str, Any] = {}
                for dom, dmask in (("box", np.ones(len(st_list), dtype=bool)), ("vietnam", is_vn)):
                    o = obs_m[h_mask][:, dmask]
                    r = raw_p[h_mask][:, dmask]
                    m = ml_p[h_mask][:, dmask]
                    dy = day_m[h_mask][:, dmask]
                    bt = paired_day_block_bootstrap_rmse(m, r, o, dy)
                    b_dom[dom] = {
                        "models": {
                            "gfs": compute_basic_metrics(r, o),
                            "gfs_ml": compute_basic_metrics(m, o),
                        },
                        "bootstrapGfsMlVsGfs": bt,
                        "gfsMlWorseThanRawGfs": bool(bt["diff"] is not None and bt["diff"] > 0.0),
                        "gfsMlSignificantlyWorse": bool(bt["ciLow"] is not None and bt["ciLow"] > 0.0),
                    }
                res_b[b_key] = b_dom
            return res_b

        t2m_bef = _score_diurnal("t2m", t2m_stations, raw_t, ml_before_t)
        t2m_aft = _score_diurnal("t2m", t2m_stations, raw_t, ml_after_t)
        wind_bef = _score_diurnal("wind", wind_stations, raw_w, ml_before_w)
        wind_aft = _score_diurnal("wind", wind_stations, raw_w, ml_after_w)

        before_fix = {
            "t2m": {**base_t2m, "validHoursUtc": sorted(set(base_t2m["validHoursUtc"]) | {6, 18}), "buckets": {**base_t2m["buckets"], **t2m_bef}},
            "wind": {**base_wind, "validHoursUtc": sorted(set(base_wind["validHoursUtc"]) | {6, 18}), "buckets": {**base_wind["buckets"], **wind_bef}},
        }
        base_t2m = {**base_t2m, "validHoursUtc": sorted(set(base_t2m["validHoursUtc"]) | {6, 18}), "buckets": {**base_t2m["buckets"], **t2m_aft}}
        base_wind = {**base_wind, "validHoursUtc": sorted(set(base_wind["validHoursUtc"]) | {6, 18}), "buckets": {**base_wind["buckets"], **wind_aft}}
        fix_applied = True

    return {
        "available": True,
        "archiveRunsTotal": len(common_runs),
        "archiveRange": [common_runs[0], common_runs[-1]],
        "fixApplied": fix_applied,
        "validatedCoveragePolicy": validated_policy if fix_applied else None,
        "beforeFix": before_fix if fix_applied else None,
        "t2m": base_t2m,
        "wind": base_wind,
    }


def run_station_evaluation(
    *,
    catalog_path: Path = STATION_CATALOG_PATH,
    obs_dir: Path = STATIONS_OBS_DIR,
    gfs_era5_dir: Path = GFS_ERA5_DIR,
    ecmwf_test_dir: Path = ECMWF_TEST_DIR,
    artifacts_dir: Path = ML_ARTIFACTS_DIR,
    archive_dir: Path = DEFAULT_PIPELINE_ARCHIVE_DIR,
    station_lgbm_preds: dict[str, dict[str, Any]] | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Runs the full Milestone 6 station evaluation (Parts A.3-A.4 & B.5-B.9)."""
    started = time.perf_counter()
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Station catalog not found at {catalog_path}; run `python -m ml.stations_io` first")

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    all_stations: list[dict[str, Any]] = catalog["stations"]
    t2m_stations = [s for s in all_stations if s["quality"]["includeT2m"]]
    wind_stations = [s for s in all_stations if s["quality"]["includeWind"]]

    logger.info(
        "Loaded station catalog: T2m=%d (VN=%d), Wind=%d (VN=%d)",
        len(t2m_stations),
        sum(1 for s in t2m_stations if s["isVietnam"]),
        len(wind_stations),
        sum(1 for s in wind_stations if s["isVietnam"]),
    )

    # Load all required station observation arrays into RAM once (~10 MB total)
    needed_ids = sorted({s["id"] for s in t2m_stations} | {s["id"] for s in wind_stations})
    obs_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        sid: load_station_obs_arrays(sid, obs_dir=obs_dir) for sid in needed_ids
    }

    splits = list_available_dates(gfs_era5_dir)
    train_dates = splits["train"]
    test_dates = splits["test"]
    logger.info("Using M5 dates: train=%d (%s..%s), test=%d (%s..%s)", len(train_dates), train_dates[0], train_dates[-1], len(test_dates), test_dates[0], test_dates[-1])

    static_path = STATIC_FIELDS_PATH if STATIC_FIELDS_PATH.is_file() else (ML_MODELS_DIR / "static_fields.npz")
    elev_box, lsm_box = load_static_fields(static_path)
    lat2d = np.broadcast_to(box_lats_deg()[:, None], (BOX_HEIGHT, BOX_WIDTH))
    lon2d = np.broadcast_to(box_lons_deg()[None, :], (BOX_HEIGHT, BOX_WIDTH))

    # 1. Fit 2022-2024 station climatology baselines (STRICTLY 2022-2024 obs only)
    logger.info("Fitting 2022-2024 station climatology baselines...")
    clim_t2m = StationClimatologyBaseline()
    for st in t2m_stations:
        ts_s, t_arr, _ = obs_cache[st["id"]]
        clim_t2m.fit_station(st["id"], ts_s, t_arr)

    clim_wind = StationClimatologyBaseline()
    for st in wind_stations:
        ts_s, _, w_arr = obs_cache[st["id"]]
        clim_wind.fit_station(st["id"], ts_s, w_arr)

    # 2. Fit 2022-2024 station-calibrated GFS baselines (STRICTLY 2022-2024 train dates only)
    logger.info("Fitting 2022-2024 station-calibrated GFS baselines over %d train dates...", len(train_dates))
    t2m_lats = [s["lat"] for s in t2m_stations]
    t2m_lons = [s["lon"] for s in t2m_stations]
    t2m_st_elev = np.asarray([s["elevationM"] for s in t2m_stations], dtype=np.float32)
    t2m_mod_elev = np.asarray([s["modelElevM"] for s in t2m_stations], dtype=np.float32)
    t2m_ids = [s["id"] for s in t2m_stations]

    wind_lats = [s["lat"] for s in wind_stations]
    wind_lons = [s["lon"] for s in wind_stations]
    wind_ids = [s["id"] for s in wind_stations]

    n_tr_rows = len(train_dates) * len(LEAD_HOURS)
    tr_months = np.empty(n_tr_rows, dtype=np.int32)
    tr_gfs_t_adj = np.empty((n_tr_rows, len(t2m_stations)), dtype=np.float32)
    tr_gfs_t_raw = np.empty((n_tr_rows, len(t2m_stations)), dtype=np.float32)
    tr_obs_t = np.empty((n_tr_rows, len(t2m_stations)), dtype=np.float32)
    tr_gfs_w = np.empty((n_tr_rows, len(wind_stations)), dtype=np.float32)
    tr_obs_w = np.empty((n_tr_rows, len(wind_stations)), dtype=np.float32)

    tr_targets_ts = np.empty(n_tr_rows, dtype=np.int64)
    row_i = 0
    for d in train_dates:
        sample = load_date_sample(d, gfs_era5_dir)
        sampled_t = bilinear_sample_box(sample.gfs_t2m_c, t2m_lats, t2m_lons)  # (L, S_t)
        sampled_w = bilinear_sample_box(sample.gfs_wind_ms, wind_lats, wind_lons)  # (L, S_w)
        for li, lh in enumerate(sample.lead_hours):
            vt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(hours=int(lh))
            tr_targets_ts[row_i] = int(vt.timestamp())
            tr_months[row_i] = vt.month
            tr_gfs_t_raw[row_i] = sampled_t[li]
            tr_gfs_t_adj[row_i] = adjust_temperature_for_elevation(sampled_t[li], t2m_mod_elev, t2m_st_elev)
            tr_gfs_w[row_i] = sampled_w[li]
            row_i += 1

    # Match 2022-2024 training obs (strictly < 2025-01-01T00:00Z!)
    cutoff_2025 = StationClimatologyBaseline.TRAIN_END_EXCLUSIVE_UTC
    for s_idx, sid in enumerate(t2m_ids):
        ts_s, t_arr, _ = obs_cache[sid]
        m_tr = ts_s < cutoff_2025
        tr_obs_t[:, s_idx] = match_nearest_within_window(ts_s[m_tr], t_arr[m_tr], tr_targets_ts, window_sec=1800)
    for s_idx, sid in enumerate(wind_ids):
        ts_s, _, w_arr = obs_cache[sid]
        m_tr = ts_s < cutoff_2025
        tr_obs_w[:, s_idx] = match_nearest_within_window(ts_s[m_tr], w_arr[m_tr], tr_targets_ts, window_sec=1800)

    cal_t2m_adj = StationCalibratedGfsBaseline(non_negative=False)
    cal_t2m_adj.fit(t2m_ids, tr_months, tr_gfs_t_adj, tr_obs_t)

    cal_t2m_raw = StationCalibratedGfsBaseline(non_negative=False)
    cal_t2m_raw.fit(t2m_ids, tr_months, tr_gfs_t_raw, tr_obs_t)

    cal_wind = StationCalibratedGfsBaseline(non_negative=True)
    cal_wind.fit(wind_ids, tr_months, tr_gfs_w, tr_obs_w)

    # 3. Sample all models & references across the exact 125 M5 test dates
    logger.info("Evaluating all models & references across %d untouched test dates...", len(test_dates))
    grid_models = _M5GridModels(artifacts_dir)

    n_te = len(test_dates)
    n_l = len(LEAD_HOURS)
    n_st_t = len(t2m_stations)
    n_st_w = len(wind_stations)

    model_keys = [
        "raw_gfs",
        "clim_bias",
        "station_clim",
        "station_cal_gfs",
        "lightgbm",
        "cnn_unguarded",
        "gfs_ml",
        "ifs",
        "aifs",
        "era5_ref",
    ]

    preds_t_adj = {m: np.full((n_te, n_l, n_st_t), np.nan, dtype=np.float32) for m in model_keys}
    preds_t_raw = {m: np.full((n_te, n_l, n_st_t), np.nan, dtype=np.float32) for m in model_keys}
    preds_w = {m: np.full((n_te, n_l, n_st_w), np.nan, dtype=np.float32) for m in model_keys}

    te_targets_ts = np.empty((n_te, n_l), dtype=np.int64)

    for di, d in enumerate(test_dates):
        sample = load_date_sample(d, gfs_era5_dir)
        g_preds = grid_models.predict_date_grids(sample, elev_box, lsm_box, lat2d, lon2d)
        ifs_s = load_ecmwf_baseline_sample("ifs", d, ecmwf_test_dir)
        aifs_s = load_ecmwf_baseline_sample("aifs", d, ecmwf_test_dir)

        t_grids: dict[str, np.ndarray | None] = {
            **g_preds["t2m"],
            "ifs": ifs_s["t2m_c"] if ifs_s is not None else None,
            "aifs": aifs_s["t2m_c"] if aifs_s is not None else None,
        }
        w_grids: dict[str, np.ndarray | None] = {
            **g_preds["wind"],
            "ifs": ifs_s["wind_speed_ms"] if ifs_s is not None else None,
            "aifs": aifs_s["wind_speed_ms"] if aifs_s is not None else None,
        }

        for m, g in t_grids.items():
            if g is None:
                continue
            raw_pts = bilinear_sample_box(g, t2m_lats, t2m_lons)  # (L, S_t)
            preds_t_raw[m][di] = raw_pts
            preds_t_adj[m][di] = adjust_temperature_for_elevation(raw_pts, t2m_mod_elev[None, :], t2m_st_elev[None, :])

        for m, g in w_grids.items():
            if g is None:
                continue
            preds_w[m][di] = bilinear_sample_box(g, wind_lats, wind_lons)

        for li, lh in enumerate(LEAD_HOURS):
            vt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(hours=int(lh))
            te_targets_ts[di, li] = int(vt.timestamp())
            mo = vt.month
            vh = vt.hour
            for s_idx, sid in enumerate(t2m_ids):
                sc_val = clim_t2m.predict_one(sid, mo, vh)
                preds_t_adj["station_clim"][di, li, s_idx] = sc_val
                preds_t_raw["station_clim"][di, li, s_idx] = sc_val
                preds_t_adj["station_cal_gfs"][di, li, s_idx] = cal_t2m_adj.predict(
                    sid, mo, float(preds_t_adj["raw_gfs"][di, li, s_idx])
                )
                preds_t_raw["station_cal_gfs"][di, li, s_idx] = cal_t2m_raw.predict(
                    sid, mo, float(preds_t_raw["raw_gfs"][di, li, s_idx])
                )
            for s_idx, sid in enumerate(wind_ids):
                preds_w["station_clim"][di, li, s_idx] = clim_wind.predict_one(sid, mo, vh)
                preds_w["station_cal_gfs"][di, li, s_idx] = cal_wind.predict(
                    sid, mo, float(preds_w["raw_gfs"][di, li, s_idx])
                )

    # Optional Part C station-trained LightGBM predictions (if provided)
    if station_lgbm_preds:
        for k, arr in station_lgbm_preds.get("t2m_adj", {}).items():
            preds_t_adj[k] = arr
        for k, arr in station_lgbm_preds.get("wind", {}).items():
            preds_w[k] = arr

    # Match test observations
    obs_t = np.full((n_te, n_l, n_st_t), np.nan, dtype=np.float32)
    flat_ts = te_targets_ts.ravel()
    for s_idx, sid in enumerate(t2m_ids):
        ts_s, t_arr, _ = obs_cache[sid]
        obs_t[:, :, s_idx] = match_nearest_within_window(ts_s, t_arr, flat_ts, window_sec=1800).reshape(n_te, n_l)

    obs_w = np.full((n_te, n_l, n_st_w), np.nan, dtype=np.float32)
    for s_idx, sid in enumerate(wind_ids):
        ts_s, _, w_arr = obs_cache[sid]
        obs_w[:, :, s_idx] = match_nearest_within_window(ts_s, w_arr, flat_ts, window_sec=1800).reshape(n_te, n_l)

    logger.info("Computing stratified metrics & 2,000-rep paired day-level block bootstraps...")
    res_t2m_adj = _evaluate_variable_suite(
        var="t2m",
        stations=t2m_stations,
        preds_by_model=preds_t_adj,
        obs=obs_t,
        test_dates=test_dates,
        lead_hours=LEAD_HOURS,
        include_scatter=True,
    )
    res_t2m_raw = _evaluate_variable_suite(
        var="t2m_raw",
        stations=t2m_stations,
        preds_by_model=preds_t_raw,
        obs=obs_t,
        test_dates=test_dates,
        lead_hours=LEAD_HOURS,
        include_scatter=False,
    )
    res_wind = _evaluate_variable_suite(
        var="wind",
        stations=wind_stations,
        preds_by_model=preds_w,
        obs=obs_w,
        test_dates=test_dates,
        lead_hours=LEAD_HOURS,
        include_scatter=True,
    )

    # 4. Operational-like archive check (Part B.8)
    logger.info("Running operational-like archive check against recent GHCNh observations...")
    operational = evaluate_operational_archive(
        archive_dir=archive_dir,
        t2m_stations=t2m_stations,
        wind_stations=wind_stations,
        obs_cache=obs_cache,
    )

    elapsed = round(time.perf_counter() - started, 2)
    report: dict[str, Any] = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evalElapsedSec": elapsed,
        "source": catalog["source"],
        "attribution": GHCNH_ATTRIBUTION_TEXT,
        "preRegisteredDecisionRule": PRE_REGISTERED_DECISION_RULE,
        "localTimeLimitationNote": LOCAL_TIME_LIMITATION_NOTE,
        "representativenessNote": REPRESENTATIVENESS_NOTE,
        "stationBiasNote": STATION_BIAS_EXPLANATION_NOTE,
        "windHazardNote": WIND_HAZARD_NOTE,
        "elevationLapseRateKPerKm": STANDARD_LAPSE_RATE_K_PER_KM,
        "bootstrapReplicates": BOOTSTRAP_REPLICATES,
        "testPeriod": {
            "startDate": test_dates[0].isoformat(),
            "endDate": test_dates[-1].isoformat(),
            "nDays": len(test_dates),
            "initCycleUtc": "00Z",
            "leadHours": list(LEAD_HOURS),
            "validHoursUtc": [0, 12],
            "vietnamLocalHours": ["07:00 ICT", "19:00 ICT"],
        },
        "trainBaselinePeriod": {
            "startDate": "2022-01-01",
            "endDate": "2024-12-31",
            "nTrainInitDates": len(train_dates),
            "note": "Station climatology & station-calibrated GFS fitted strictly on 2022-2024 (zero test leakage).",
        },
        "stationCounts": catalog["counts"],
        "inclusionRule": catalog["inclusionRule"],
        "vietnamSampleNote": (
            f"Vietnam has {catalog['counts']['includedT2mVietnam']} usable stations for 2m temperature "
            f"(>=15), but only {catalog['counts']['includedWindVietnam']} usable stations for 10m wind "
            f"(<15, all ICAO airports, because Vietnam WMO SYNOP wind_speed paused in GHCNh after March 2026). "
            "Accordingly, the whole 0-30N, 90-130E box is the main sample for wind with Vietnam as a subset."
        ),
        "variables": {
            "t2m": res_t2m_adj,
            "t2m_raw": {
                "overallByDomain": res_t2m_raw["overallByDomain"],
                "bootstrapByDomain": res_t2m_raw["bootstrapByDomain"],
                "decisionRule": res_t2m_raw["decisionRule"],
            },
            "wind": res_wind,
        },
        "operationalArchiveCheck": operational,
    }

    if write_outputs:
        # Preserve optional Part C stationTrainedExperiment section if already merged
        for existing_src in (DEFAULT_BUNDLED_STATION_REPORT_PATH, DEFAULT_WEB_STATION_REPORT_PATH):
            if existing_src.is_file():
                try:
                    prev = json.loads(existing_src.read_text(encoding="utf-8"))
                    if isinstance(prev, dict) and "stationTrainedExperiment" in prev:
                        report["stationTrainedExperiment"] = prev["stationTrainedExperiment"]
                        break
                except Exception:
                    pass
        for dst in (DEFAULT_WEB_STATION_REPORT_PATH, DEFAULT_BUNDLED_STATION_REPORT_PATH):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.stem}.tmp.{os.getpid()}.json")
            tmp.write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, dst)
            logger.info("Wrote %s (%.2f KB)", dst, dst.stat().st_size / 1024.0)

    return report


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    parser = argparse.ArgumentParser(prog="python -m ml.evaluate_stations", description="Evaluate forecasts against NOAA GHCNh weather stations.")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    report = run_station_evaluation(write_outputs=not args.no_write)

    for vk, label in (("t2m", "2m Temp (elev-adj)"), ("t2m_raw", "2m Temp (raw)"), ("wind", "10m Wind")):
        v = report["variables"][vk]
        print(f"\n=== {label} ===")
        for dom in ("box", "vietnam", "inland_only", "coastal_island_only"):
            d = v["overallByDomain"][dom]
            row = {m: d["models"][m]["rmse"] for m in ("raw_gfs", "station_clim", "station_cal_gfs", "clim_bias", "lightgbm", "gfs_ml", "ifs", "aifs", "era5_ref") if m in d["models"]}
            print(f"  {dom:20s} (st={d['nStations']:3d}, days={d['nDays']:3d}): {row}")
        dr = v["decisionRule"]
        print("  Decision vs Raw GFS:", dr["closerThanRawGfs"])
        print("  Decision vs Sta-Cal:", dr["closerThanStationCalGfs"])
        for dom in ("vietnam", "box"):
            b = v["bootstrapByDomain"][dom]
            b_ifs = b.get("vsIfs", {}).get("gfs_ml")
            b_aifs = b.get("vsAifs", {}).get("gfs_ml")
            print(f"  GFS-ML vs IFS  ({dom:7s}): {b_ifs}")
            print(f"  GFS-ML vs AIFS ({dom:7s}): {b_aifs}")

    op = report["operationalArchiveCheck"]
    if op.get("available"):
        print("\n=== Operational Archive Check (Recent 30d 00Z & 12Z) ===")
        for vk in ("t2m", "wind"):
            print(f"  -- {vk} ({op[vk]['validPeriod']}, runs={op[vk]['matchedRuns']}) --")
            for b, bdata in op[vk]["buckets"].items():
                bx = bdata["box"]
                boot = bx["bootstrapGfsMlVsGfs"]
                if boot and boot.get("nSamples", 0) > 0:
                    print(
                        f"    {b:30s}: GFS={bx['models']['gfs']['rmse']} GFS-ML={bx['models']['gfs_ml']['rmse']} "
                        f"diff={boot['diff']:+.4f} CI=[{boot['ciLow']:+.4f},{boot['ciHigh']:+.4f}] "
                        f"n={boot['nSamples']} worse={bx['gfsMlWorseThanRawGfs']}"
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
