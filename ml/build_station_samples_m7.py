from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    ECMWF_TEST_DIR,
    FEATHER_WIDTH_DEG,
    GFS_ERA5_DIR,
    ML_DATA_DIR,
    ML_MODELS_DIR,
    STATIC_FIELDS_PATH,
    WIND_STORM_GUARD_HIGH_MS,
    WIND_STORM_GUARD_LOW_MS,
    box_lats_deg,
    box_lons_deg,
)
from .dataset_io import load_static_fields
from .download_gfs_multicycle import (
    DEFAULT_TRAIN_STRIDE_DAYS,
    DEFAULT_VAL_STRIDE_DAYS,
    GFS_MULTICYCLE_DIR,
    GFS_MULTICYCLE_OPT_DIR,
    M7_STATION_CATALOG_PATH,
    crop_path,
    generate_m7_schedule,
    generate_opt_ablation_schedule,
    is_valid_crop,
)
from .features import (
    build_feature_cube,
    compute_feather_mask,
    diurnal_validity_weight,
    lead_coverage_weight,
    neighborhood_3x3_mean_std,
    wind_storm_guard_weight,
)
from .inference import resolve_production_model_paths
from .station_v2_features import (
    M7_CORE_FEATURE_NAMES,
    M7_EXTRA_GFS_VAR_FEATURES,
    assert_no_station_specific_features,
    compute_distance_to_coast_km,
    compute_station_t2m_target,
    compute_station_wind_target,
    local_solar_hour,
    local_solar_hour_bucket,
)
from .stations_io import (
    STATIONS_OBS_DIR,
    adjust_temperature_for_elevation,
    bilinear_sample_box,
    load_station_obs_arrays,
    match_nearest_within_window,
)

logger = logging.getLogger("ml.build_station_samples_m7")

STATION_SAMPLES_M7_DIR = ML_DATA_DIR / "station_samples_m7"


class ShippedV1InferenceHelper:
    """
    Fast GPU/CPU evaluator for the exact shipped GFS-ML v1 model (`ml/models/cnn_seasia.pt`)
    including `lead_coverage_weight`, `diurnal_validity_weight`, `14-20 m/s` storm guard,
    clipping to [-12, +12], and `5 deg` raised-cosine feather mask.
    """

    def __init__(self, *, elev_box: np.ndarray, lsm_box: np.ndarray) -> None:
        import torch
        from .train_cnn import BiasCorrectionUNet

        resolved_dir, _ = resolve_production_model_paths()
        weights_path = resolved_dir / "cnn_seasia.pt"
        if not weights_path.is_file():
            weights_path = ML_MODELS_DIR / "cnn_seasia.pt"
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = BiasCorrectionUNet(
            in_channels=int(ckpt["in_channels"]),
            base_ch=int(ckpt["base_ch"]),
            out_channels=2,
        )
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.to(self.device)
        self.net.eval()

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
        self.elev = elev_box
        self.lsm = lsm_box
        self.lat2d = np.broadcast_to(box_lats_deg()[:, None], (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32)
        self.lon2d = np.broadcast_to(box_lons_deg()[None, :], (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32)
        self.feather = compute_feather_mask(feather_deg=FEATHER_WIDTH_DEG)

    def predict_deltas(
        self,
        *,
        t2m_c: np.ndarray,
        u10: np.ndarray,
        v10: np.ndarray,
        mslp_hpa: np.ndarray,
        lead_hour: int,
        valid_time_utc: datetime,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (effective_delta_t2m_box, effective_delta_wind_box) matching shipped GFS-ML v1."""
        lead_w = lead_coverage_weight(lead_hour)
        diurnal_w = diurnal_validity_weight(valid_time_utc)
        temporal_w = lead_w * diurnal_w
        if temporal_w <= 0.0:
            z = np.zeros((BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
            return z, z

        import torch

        clamped_lh = max(12, min(120, int(lead_hour)))
        cube = build_feature_cube(
            gfs_t2m_c=t2m_c,
            gfs_u10=u10,
            gfs_v10=v10,
            gfs_mslp_hpa=mslp_hpa,
            lead_hour=clamped_lh,
            valid_time_utc=valid_time_utc,
            elevation_m=self.elev,
            land_sea_mask=self.lsm,
            lat2d=self.lat2d,
            lon2d=self.lon2d,
        )
        norm_x = (cube[None] - self.ch_mean[None, :, None, None]) / self.ch_std[None, :, None, None]
        with torch.no_grad():
            pred = self.net(torch.from_numpy(norm_x).to(self.device)).cpu().numpy()[0]

        ws = np.hypot(u10, v10).astype(np.float32)
        dt = np.clip(pred[0].astype(np.float32) * np.float32(temporal_w), np.float32(-12.0), np.float32(12.0))
        dw_raw = pred[1].astype(np.float32) * np.float32(temporal_w)
        dw_guard = dw_raw * wind_storm_guard_weight(
            ws,
            low_ms=WIND_STORM_GUARD_LOW_MS,
            high_ms=WIND_STORM_GUARD_HIGH_MS,
        )
        dw = np.clip(dw_guard, np.float32(-12.0), np.float32(12.0))

        # Apply exact 5-deg feathering + physical bounds identical to ProductionBiasCorrector
        corr_t = np.clip(t2m_c + dt * self.feather, np.float32(-93.15), np.float32(71.85))
        corr_w = np.clip(ws + dw * self.feather, np.float32(0.0), np.float32(100.0))
        return (corr_t - t2m_c).astype(np.float32), (corr_w - ws).astype(np.float32)


def _preload_station_obs_cache(
    stations: Sequence[dict[str, Any]],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for st in stations:
        sid = str(st["id"])
        p = STATIONS_OBS_DIR / f"{sid}.npz"
        if p.is_file():
            cache.append(load_station_obs_arrays(sid))
        else:
            cache.append((np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)))
    return cache


def _match_all_stations_for_timestamps(
    obs_cache: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    unique_valid_ts: np.ndarray,
    *,
    window_sec: int = 1800,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pre-matches every station across all unique valid timestamps in one pass:
    returns (obs_t2m[n_ts, n_st], obs_wind[n_ts, n_st]) in float32.
    For ~1,500 unique valid timestamps x 469 stations = ~2.8 MB! Fast & tiny RAM.
    """
    n_ts = len(unique_valid_ts)
    n_st = len(obs_cache)
    out_t = np.full((n_ts, n_st), np.nan, dtype=np.float32)
    out_w = np.full((n_ts, n_st), np.nan, dtype=np.float32)
    for si, (ts_s, t_c, w_ms) in enumerate(obs_cache):
        if len(ts_s) == 0:
            continue
        out_t[:, si] = match_nearest_within_window(ts_s, t_c, unique_valid_ts, window_sec=window_sec)
        out_w[:, si] = match_nearest_within_window(ts_s, w_ms, unique_valid_ts, window_sec=window_sec)
    return out_t, out_w


def _load_optional_ecmwf_and_era5_for_lead(
    init_date: date,
    cycle_utc: int,
    lead_hour: int,
    st_lats: np.ndarray,
    st_lons: np.ndarray,
    st_elevs: np.ndarray,
    cell_elevs: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Loads IFS, AIFS, and ERA5 at stations when available (00Z init, leads 12..120 in M5/M6 cache).
    Returns NaN arrays otherwise so common-sample comparisons are always exact.
    """
    n_st = len(st_lats)
    nan_arr = np.full(n_st, np.nan, dtype=np.float32)
    out = {
        "ifs_t2m_elev_adj": nan_arr.copy(),
        "ifs_wind_ms": nan_arr.copy(),
        "aifs_t2m_elev_adj": nan_arr.copy(),
        "aifs_wind_ms": nan_arr.copy(),
        "era5_t2m_elev_adj": nan_arr.copy(),
        "era5_wind_ms": nan_arr.copy(),
    }
    if cycle_utc != 0:
        return out

    dstr = init_date.strftime("%Y-%m-%d")
    era_p = GFS_ERA5_DIR / f"{dstr}.npz"
    if era_p.is_file():
        with np.load(era_p, allow_pickle=False) as d:
            leads = [int(x) for x in d["lead_hours"].tolist()]
            if lead_hour in leads:
                li = leads.index(lead_hour)
                et = bilinear_sample_box(d["era5_t2m_c"][li].astype(np.float32), st_lats, st_lons)
                ew = bilinear_sample_box(d["era5_wind_ms"][li].astype(np.float32), st_lats, st_lons)
                out["era5_t2m_elev_adj"] = adjust_temperature_for_elevation(et, cell_elevs, st_elevs).astype(np.float32)
                out["era5_wind_ms"] = ew.astype(np.float32)

    for model_key, prefix in (("ifs", "ifs"), ("aifs", "aifs")):
        ec_p = ECMWF_TEST_DIR / model_key / f"{dstr}.npz"
        if not ec_p.is_file():
            continue
        with np.load(ec_p, allow_pickle=False) as d:
            leads = [int(x) for x in d["lead_hours"].tolist()]
            if lead_hour in leads:
                li = leads.index(lead_hour)
                t_key = "t2m_c" if "t2m_c" in d else f"{model_key}_t2m_c"
                w_key = "wind_speed_ms" if "wind_speed_ms" in d else ("wind_ms" if "wind_ms" in d else f"{model_key}_wind_ms")
                if t_key in d and w_key in d:
                    mt = bilinear_sample_box(d[t_key][li].astype(np.float32), st_lats, st_lons)
                    mw = bilinear_sample_box(d[w_key][li].astype(np.float32), st_lats, st_lons)
                    out[f"{prefix}_t2m_elev_adj"] = adjust_temperature_for_elevation(mt, cell_elevs, st_elevs).astype(
                        np.float32
                    )
                    out[f"{prefix}_wind_ms"] = mw.astype(np.float32)

    return out


def build_split_samples(
    split_name: str,
    tasks: Sequence[tuple[date, int, int]],
    *,
    catalog: dict[str, Any],
    obs_cache: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    elev_box: np.ndarray,
    lsm_box: np.ndarray,
    dcoast_box: np.ndarray,
    v1_helper: ShippedV1InferenceHelper | None,
    include_ecmwf_era5: bool = False,
    include_opt_vars: bool = False,
    out_dir: Path = STATION_SAMPLES_M7_DIR,
) -> dict[str, Any]:
    """
    Streams through `(init_date, cycle_utc, lead_hour)` crops and writes one compact
    `<split_name>.npz` table with exact M7 grid-cell features, elevation-adjusted T2m
    targets, wind targets, shipped GFS-ML v1 deltas, and optional ECMWF/ERA5 references.
    Keeps peak RAM well under 500 MB.
    """
    t0 = time.perf_counter()
    stations = catalog["stations"]
    n_st = len(stations)
    st_lats = np.asarray([float(s["lat"]) for s in stations], dtype=np.float32)
    st_lons = np.asarray([float(s["lon"]) for s in stations], dtype=np.float32)
    st_elevs = np.asarray([float(s["elevationM"]) for s in stations], dtype=np.float32)

    # Bilinear static grid-cell features at each station (identical to map grid cell values!)
    cell_elevs = bilinear_sample_box(elev_box, st_lats, st_lons).astype(np.float32)
    cell_lsm = bilinear_sample_box(lsm_box, st_lats, st_lons).astype(np.float32)
    cell_dcoast = bilinear_sample_box(dcoast_box, st_lats, st_lons).astype(np.float32)

    # Filter tasks to those whose crop exists on disk
    valid_tasks: list[tuple[date, int, int, int]] = []
    for init_d, cyc, lh in tasks:
        p = crop_path(init_d, cyc, lh)
        if not p.is_file():
            continue
        if include_opt_vars:
            op = crop_path(init_d, cyc, lh, root=GFS_MULTICYCLE_OPT_DIR)
            if not op.is_file():
                continue
        vt = datetime(init_d.year, init_d.month, init_d.day, cyc, 0, tzinfo=timezone.utc) + timedelta(hours=lh)
        valid_tasks.append((init_d, cyc, lh, int(vt.timestamp())))

    if not valid_tasks:
        raise RuntimeError(f"No valid crops found on disk for split {split_name!r}")

    uniq_ts = np.asarray(sorted({t[3] for t in valid_tasks}), dtype=np.int64)
    ts_to_row = {int(ts): i for i, ts in enumerate(uniq_ts)}
    logger.info(
        "Split %s: pre-matching %d stations across %d unique valid timestamps (%d crops)...",
        split_name,
        n_st,
        len(uniq_ts),
        len(valid_tasks),
    )
    obs_t_mat, obs_w_mat = _match_all_stations_for_timestamps(obs_cache, uniq_ts, window_sec=1800)

    # Pre-count total matched rows (where at least one of T2m or wind is finite) so we
    # allocate exact contiguous arrays once (zero list-of-rows memory overhead!).
    total_rows = 0
    for _d, _c, _lh, vt_s in valid_tasks:
        r = ts_to_row[vt_s]
        m = np.isfinite(obs_t_mat[r]) | np.isfinite(obs_w_mat[r])
        total_rows += int(np.sum(m))

    n_feat = len(M7_CORE_FEATURE_NAMES) + (len(M7_EXTRA_GFS_VAR_FEATURES) if include_opt_vars else 1)
    feat_names = list(M7_CORE_FEATURE_NAMES) + (
        list(M7_EXTRA_GFS_VAR_FEATURES) if include_opt_vars else ["gfs_rh2m_pct"]
    )
    assert_no_station_specific_features(feat_names)

    logger.info("Split %s: allocating exact arrays for %d matched station-samples (%d features)...", split_name, total_rows, n_feat)

    X = np.empty((total_rows, n_feat), dtype=np.float32)
    y_t2m = np.full(total_rows, np.nan, dtype=np.float32)
    y_wind = np.full(total_rows, np.nan, dtype=np.float32)
    obs_t2m_c = np.full(total_rows, np.nan, dtype=np.float32)
    obs_wind_ms = np.full(total_rows, np.nan, dtype=np.float32)
    gfs_t2m_elev_adj = np.empty(total_rows, dtype=np.float32)
    gfs_wind_ms = np.empty(total_rows, dtype=np.float32)
    v1_delta_t2m = np.zeros(total_rows, dtype=np.float32)
    v1_delta_wind = np.zeros(total_rows, dtype=np.float32)

    station_idx = np.empty(total_rows, dtype=np.int16)
    init_day_id = np.empty(total_rows, dtype=np.int32)
    valid_day_id = np.empty(total_rows, dtype=np.int32)
    cycle_utc_arr = np.empty(total_rows, dtype=np.int8)
    lead_hour_arr = np.empty(total_rows, dtype=np.int16)
    valid_ts_arr = np.empty(total_rows, dtype=np.int64)
    month_arr = np.empty(total_rows, dtype=np.int8)
    lst_arr = np.empty(total_rows, dtype=np.float32)
    lh_bucket_arr = np.empty(total_rows, dtype=np.int8)

    if include_ecmwf_era5:
        ifs_t = np.full(total_rows, np.nan, dtype=np.float32)
        ifs_w = np.full(total_rows, np.nan, dtype=np.float32)
        aifs_t = np.full(total_rows, np.nan, dtype=np.float32)
        aifs_w = np.full(total_rows, np.nan, dtype=np.float32)
        era5_t = np.full(total_rows, np.nan, dtype=np.float32)
        era5_w = np.full(total_rows, np.nan, dtype=np.float32)

    cursor = 0
    for idx_t, (init_d, cyc, lh, vt_s) in enumerate(valid_tasks):
        r = ts_to_row[vt_s]
        ot_all = obs_t_mat[r]
        ow_all = obs_w_mat[r]
        valid_mask = np.isfinite(ot_all) | np.isfinite(ow_all)
        k = int(np.sum(valid_mask))
        if k == 0:
            continue
        s_idx = np.where(valid_mask)[0]

        with np.load(crop_path(init_d, cyc, lh), allow_pickle=False) as d:
            t2m_grid = d["t2m_c"].astype(np.float32)
            u10_grid = d["u10"].astype(np.float32)
            v10_grid = d["v10"].astype(np.float32)
            mslp_grid = d["mslp_hpa"].astype(np.float32)
            rh2m_grid = d["rh2m_pct"].astype(np.float32) if "rh2m_pct" in d else None

        ws_grid = np.hypot(u10_grid, v10_grid).astype(np.float32)
        t2m_m, t2m_s = neighborhood_3x3_mean_std(t2m_grid)
        ws_m, ws_s = neighborhood_3x3_mean_std(ws_grid)
        mslp_m, mslp_s = neighborhood_3x3_mean_std(mslp_grid)

        # Stack 11 dynamic grids and bilinearly sample all at once!
        dyn_stack = np.stack(
            [t2m_grid, u10_grid, v10_grid, ws_grid, mslp_grid, t2m_m, t2m_s, ws_m, ws_s, mslp_m, mslp_s],
            axis=0,
        )
        sampled_dyn = bilinear_sample_box(dyn_stack, st_lats[s_idx], st_lons[s_idx])  # (11, k)

        vt_dt = datetime.fromtimestamp(vt_s, tz=timezone.utc)
        doy = vt_dt.timetuple().tm_yday
        doy_ang = 2.0 * math.pi * (doy - 1) / 365.25
        lst = np.asarray(local_solar_hour(vt_dt, st_lons[s_idx]), dtype=np.float32)
        lst_ang = (2.0 * math.pi / 24.0) * lst

        sl = slice(cursor, cursor + k)
        X[sl, 0:11] = sampled_dyn.T
        X[sl, 11] = float(lh)
        X[sl, 12] = np.sin(lst_ang).astype(np.float32)
        X[sl, 13] = np.cos(lst_ang).astype(np.float32)
        X[sl, 14] = float(math.sin(doy_ang))
        X[sl, 15] = float(math.cos(doy_ang))
        X[sl, 16] = st_lats[s_idx]
        X[sl, 17] = st_lons[s_idx]
        X[sl, 18] = cell_elevs[s_idx]
        X[sl, 19] = cell_lsm[s_idx]
        X[sl, 20] = cell_dcoast[s_idx]

        if include_opt_vars:
            with np.load(crop_path(init_d, cyc, lh, root=GFS_MULTICYCLE_OPT_DIR), allow_pickle=False) as od:
                tcdc_g = od["tcdc_pct"].astype(np.float32)
                rh2m_g = od["rh2m_pct"].astype(np.float32)
                t850_g = od["t850_c"].astype(np.float32)
                w850_g = np.hypot(od["u850"].astype(np.float32), od["v850"].astype(np.float32))
            opt_stack = np.stack([tcdc_g, rh2m_g, t850_g, w850_g], axis=0)
            X[sl, 21:25] = bilinear_sample_box(opt_stack, st_lats[s_idx], st_lons[s_idx]).T
        else:
            if rh2m_grid is None:
                raise RuntimeError(f"Missing rh2m_pct in crop {init_d} {cyc:02d}Z f{lh:03d}")
            X[sl, 21] = bilinear_sample_box(rh2m_grid, st_lats[s_idx], st_lons[s_idx])

        gfs_t_raw = sampled_dyn[0]
        gfs_w_raw = sampled_dyn[3]
        gfs_t_adj = adjust_temperature_for_elevation(gfs_t_raw, cell_elevs[s_idx], st_elevs[s_idx]).astype(np.float32)

        ot_sel = ot_all[s_idx]
        ow_sel = ow_all[s_idx]
        obs_t2m_c[sl] = ot_sel
        obs_wind_ms[sl] = ow_sel
        gfs_t2m_elev_adj[sl] = gfs_t_adj
        gfs_wind_ms[sl] = gfs_w_raw
        y_t2m[sl] = compute_station_t2m_target(ot_sel, gfs_t_raw, st_elevs[s_idx], cell_elevs[s_idx])
        y_wind[sl] = compute_station_wind_target(ow_sel, gfs_w_raw)

        if v1_helper is not None:
            v1_dt_grid, v1_dw_grid = v1_helper.predict_deltas(
                t2m_c=t2m_grid,
                u10=u10_grid,
                v10=v10_grid,
                mslp_hpa=mslp_grid,
                lead_hour=lh,
                valid_time_utc=vt_dt,
            )
            if np.any(v1_dt_grid != 0.0) or np.any(v1_dw_grid != 0.0):
                v1_stack = np.stack([v1_dt_grid, v1_dw_grid], axis=0)
                v1_s = bilinear_sample_box(v1_stack, st_lats[s_idx], st_lons[s_idx])
                v1_delta_t2m[sl] = v1_s[0]
                v1_delta_wind[sl] = v1_s[1]

        if include_ecmwf_era5:
            refs = _load_optional_ecmwf_and_era5_for_lead(
                init_d, cyc, lh, st_lats[s_idx], st_lons[s_idx], st_elevs[s_idx], cell_elevs[s_idx]
            )
            ifs_t[sl] = refs["ifs_t2m_elev_adj"]
            ifs_w[sl] = refs["ifs_wind_ms"]
            aifs_t[sl] = refs["aifs_t2m_elev_adj"]
            aifs_w[sl] = refs["aifs_wind_ms"]
            era5_t[sl] = refs["era5_t2m_elev_adj"]
            era5_w[sl] = refs["era5_wind_ms"]

        station_idx[sl] = s_idx.astype(np.int16)
        init_day_id[sl] = int(init_d.strftime("%Y%m%d"))
        valid_day_id[sl] = int(vt_dt.strftime("%Y%m%d"))
        cycle_utc_arr[sl] = np.int8(cyc)
        lead_hour_arr[sl] = np.int16(lh)
        valid_ts_arr[sl] = np.int64(vt_s)
        month_arr[sl] = np.int8(vt_dt.month)
        lst_arr[sl] = lst
        lh_bucket_arr[sl] = local_solar_hour_bucket(lst)

        cursor += k
        if (idx_t + 1) % 400 == 0 or (idx_t + 1) == len(valid_tasks):
            logger.info("Split %s: processed %d/%d crops (%d rows)", split_name, idx_t + 1, len(valid_tasks), cursor)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split_name}.npz"
    tmp_path = out_dir / f".{split_name}.tmp.{os.getpid()}.npz"
    payload: dict[str, Any] = {
        "feature_names": np.asarray(feat_names),
        "X": X,
        "y_t2m": y_t2m,
        "y_wind": y_wind,
        "obs_t2m_c": obs_t2m_c,
        "obs_wind_ms": obs_wind_ms,
        "gfs_t2m_elev_adj": gfs_t2m_elev_adj,
        "gfs_wind_ms": gfs_wind_ms,
        "v1_delta_t2m": v1_delta_t2m,
        "v1_delta_wind": v1_delta_wind,
        "station_idx": station_idx,
        "init_day_id": init_day_id,
        "valid_day_id": valid_day_id,
        "cycle_utc": cycle_utc_arr,
        "lead_hour": lead_hour_arr,
        "valid_ts_s": valid_ts_arr,
        "month": month_arr,
        "lst_hour": lst_arr,
        "lh_bucket": lh_bucket_arr,
    }
    if include_ecmwf_era5:
        payload.update(
            {
                "ifs_t2m_elev_adj": ifs_t,
                "ifs_wind_ms": ifs_w,
                "aifs_t2m_elev_adj": aifs_t,
                "aifs_wind_ms": aifs_w,
                "era5_t2m_elev_adj": era5_t,
                "era5_wind_ms": era5_w,
            }
        )

    try:
        np.savez(tmp_path, **payload)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    summary = {
        "split": split_name,
        "cropsProcessed": len(valid_tasks),
        "totalRows": int(cursor),
        "validT2mRows": int(np.sum(np.isfinite(y_t2m))),
        "validWindRows": int(np.sum(np.isfinite(y_wind))),
        "uniqueInitDays": int(len(np.unique(init_day_id))),
        "uniqueValidDays": int(len(np.unique(valid_day_id))),
        "fileMB": round(out_path.stat().st_size / 1e6, 2),
        "elapsedSec": round(time.perf_counter() - t0, 1),
    }
    logger.info("Saved %s: %s", out_path, summary)
    del payload, X, y_t2m, y_wind
    gc.collect()
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build M7 station sample tables from multi-cycle GFS crops")
    parser.add_argument("--splits", default="train,val", help="Comma-separated: train,val,test,op30d,opt_ablation")
    parser.add_argument("--train-stride", type=int, default=DEFAULT_TRAIN_STRIDE_DAYS)
    parser.add_argument("--val-stride", type=int, default=DEFAULT_VAL_STRIDE_DAYS)
    parser.add_argument("--skip-v1", action="store_true", help="Skip computing shipped GFS-ML v1 deltas")
    args = parser.parse_args()

    catalog = json.loads(M7_STATION_CATALOG_PATH.read_text(encoding="utf-8"))
    static_path = STATIC_FIELDS_PATH if STATIC_FIELDS_PATH.is_file() else (ML_MODELS_DIR / "static_fields.npz")
    elev_box, lsm_box = load_static_fields(static_path)
    dcoast_box = compute_distance_to_coast_km(lsm_box)
    obs_cache = _preload_station_obs_cache(catalog["stations"])
    v1_helper = None if args.skip_v1 else ShippedV1InferenceHelper(elev_box=elev_box, lsm_box=lsm_box)

    schedule = generate_m7_schedule(train_stride=args.train_stride, val_stride=args.val_stride)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    summaries: list[dict[str, Any]] = []

    for sp in splits:
        if sp == "opt_ablation":
            opt_tasks = generate_opt_ablation_schedule(train_stride=args.train_stride, val_stride=args.val_stride)
            summaries.append(
                build_split_samples(
                    "opt_ablation",
                    opt_tasks,
                    catalog=catalog,
                    obs_cache=obs_cache,
                    elev_box=elev_box,
                    lsm_box=lsm_box,
                    dcoast_box=dcoast_box,
                    v1_helper=None,
                    include_ecmwf_era5=False,
                    include_opt_vars=True,
                )
            )
        else:
            summaries.append(
                build_split_samples(
                    sp,
                    schedule[sp],
                    catalog=catalog,
                    obs_cache=obs_cache,
                    elev_box=elev_box,
                    lsm_box=lsm_box,
                    dcoast_box=dcoast_box,
                    v1_helper=v1_helper if sp in ("val", "test", "op30d") else None,
                    include_ecmwf_era5=(sp == "test"),
                    include_opt_vars=False,
                )
            )

    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
