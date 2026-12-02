from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import (
    BOX_HEIGHT,
    BOX_LAT_MAX,
    BOX_LAT_MIN,
    BOX_LON_MAX,
    BOX_LON_MIN,
    BOX_WIDTH,
    ML_ARTIFACTS_DIR,
    ML_MODELS_DIR,
    STATIC_FIELDS_PATH,
    box_lats_deg,
    box_lons_deg,
)
from .dataset_io import load_static_fields
from .download_gfs_multicycle import (
    DEFAULT_TRAIN_STRIDE_DAYS,
    DEFAULT_VAL_STRIDE_DAYS,
    M7_STATION_CATALOG_PATH,
    crop_path,
    generate_m7_schedule,
)
from .station_v2_features import (
    LOCAL_HOUR_BUCKETS,
    M7_CORE_FEATURE_NAMES,
    assign_spatial_blocks,
    build_m7_grid_feature_cube,
    build_spatial_fold_split,
    combine_dual_bootstrap_ci,
    compute_distance_to_coast_km,
    compute_station_t2m_target,
    compute_station_wind_target,
    local_solar_hour,
    local_solar_hour_bucket,
    paired_block_bootstrap_rmse_diff,
)
from .stations_io import (
    STATIONS_OBS_DIR,
    adjust_temperature_for_elevation,
    bilinear_sample_box,
    load_station_obs_arrays,
    match_nearest_within_window,
)
from .train_eval_m7 import (
    M7_EVAL_MODELS_PATH,
    N_BOOT_REPLICATES,
    N_SPATIAL_BLOCKS,
    SPATIAL_BUFFER_KM,
    get_peak_rss_mb,
)

logger = logging.getLogger("ml.train_unet_m7")

M7_UNET_REPORT_PATH = ML_ARTIFACTS_DIR / "m7_unet_comparison.json"


def _station_norm_grid_coords(st_lats: np.ndarray, st_lons: np.ndarray) -> np.ndarray:
    """
    Maps station (lat, lon) in [0..30N] x [90..130E] to PyTorch `grid_sample(..., align_corners=True)`
    normalized coordinates (x, y) in [-1, +1] matching `bilinear_sample_box` identically:
      y = -1 at row 0 (+30N), y = +1 at row H-1 (0N)
      x = -1 at col 0 (+90E), x = +1 at col W-1 (+130E)
    """
    rf = (BOX_LAT_MAX - st_lats.astype(np.float64)) / (BOX_LAT_MAX - BOX_LAT_MIN)
    cf = (st_lons.astype(np.float64) - BOX_LON_MIN) / (BOX_LON_MAX - BOX_LON_MIN)
    y = 2.0 * rf - 1.0
    x = 2.0 * cf - 1.0
    return np.stack([x, y], axis=-1).astype(np.float32)  # (N_st, 2)


def _load_split_grid_package(
    split_name: str,
    tasks: Sequence[tuple[date, int, int]],
    *,
    stations: Sequence[dict[str, Any]],
    obs_cache: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    elev_box: np.ndarray,
    lsm_box: np.ndarray,
    dcoast_box: np.ndarray,
    max_crops: int | None = None,
) -> dict[str, Any]:
    """
    Loads compact float16 4-channel raw crops + matched station targets for sparse-supervision U-Net.
    Builds 21-channel normalized feature cubes on-the-fly per minibatch to keep RAM tiny (< 400 MB).
    """
    valid_tasks: list[tuple[date, int, int, int]] = []
    for d, cyc, lh in tasks:
        if crop_path(d, cyc, lh).is_file():
            vt = datetime(d.year, d.month, d.day, cyc, 0, tzinfo=timezone.utc) + timedelta(hours=lh)
            valid_tasks.append((d, cyc, lh, int(vt.timestamp())))
    if max_crops is not None and len(valid_tasks) > max_crops:
        valid_tasks = valid_tasks[:max_crops]

    n_crops = len(valid_tasks)
    n_st = len(stations)
    st_lats = np.asarray([float(s["lat"]) for s in stations], dtype=np.float32)
    st_lons = np.asarray([float(s["lon"]) for s in stations], dtype=np.float32)
    st_elevs = np.asarray([float(s["elevationM"]) for s in stations], dtype=np.float32)
    cell_elevs = bilinear_sample_box(elev_box, st_lats, st_lons).astype(np.float32)

    uniq_ts = np.asarray(sorted({t[3] for t in valid_tasks}), dtype=np.int64)
    ts_map = {int(ts): i for i, ts in enumerate(uniq_ts)}
    obs_t_all = np.full((len(uniq_ts), n_st), np.nan, dtype=np.float32)
    obs_w_all = np.full((len(uniq_ts), n_st), np.nan, dtype=np.float32)
    for si, (ts_s, tc, wm) in enumerate(obs_cache):
        if len(ts_s):
            obs_t_all[:, si] = match_nearest_within_window(ts_s, tc, uniq_ts, window_sec=1800)
            obs_w_all[:, si] = match_nearest_within_window(ts_s, wm, uniq_ts, window_sec=1800)

    # Compact float16 raw 5-var crops (t2m, u10, v10, mslp, rh2m): n_crops x 5 x 61 x 81 (~49 KB each)
    raw4 = np.empty((n_crops, 5, BOX_HEIGHT, BOX_WIDTH), dtype=np.float16)
    y_t2m = np.full((n_crops, n_st), np.nan, dtype=np.float32)
    y_wind = np.full((n_crops, n_st), np.nan, dtype=np.float32)
    obs_t = np.full((n_crops, n_st), np.nan, dtype=np.float32)
    obs_w = np.full((n_crops, n_st), np.nan, dtype=np.float32)
    base_t = np.empty((n_crops, n_st), dtype=np.float32)
    base_w = np.empty((n_crops, n_st), dtype=np.float32)
    lead_arr = np.empty(n_crops, dtype=np.int16)
    valid_ts = np.empty(n_crops, dtype=np.int64)
    init_day = np.empty(n_crops, dtype=np.int32)

    for i, (d, cyc, lh, vt_s) in enumerate(valid_tasks):
        with np.load(crop_path(d, cyc, lh), allow_pickle=False) as f:
            t2m = f["t2m_c"].astype(np.float32)
            u10 = f["u10"].astype(np.float32)
            v10 = f["v10"].astype(np.float32)
            mslp = f["mslp_hpa"].astype(np.float32)
            rh2m = f["rh2m_pct"].astype(np.float32) if "rh2m_pct" in f else np.full_like(t2m, 75.0)
        raw4[i, 0] = t2m.astype(np.float16)
        raw4[i, 1] = u10.astype(np.float16)
        raw4[i, 2] = v10.astype(np.float16)
        raw4[i, 3] = mslp.astype(np.float16)
        raw4[i, 4] = rh2m.astype(np.float16)
        ws = np.hypot(u10, v10).astype(np.float32)

        gfs_t_st = bilinear_sample_box(t2m, st_lats, st_lons)
        gfs_w_st = bilinear_sample_box(ws, st_lats, st_lons)
        ot = obs_t_all[ts_map[vt_s]]
        ow = obs_w_all[ts_map[vt_s]]
        obs_t[i] = ot
        obs_w[i] = ow
        base_t[i] = adjust_temperature_for_elevation(gfs_t_st, cell_elevs, st_elevs).astype(np.float32)
        base_w[i] = gfs_w_st
        y_t2m[i] = compute_station_t2m_target(ot, gfs_t_st, st_elevs, cell_elevs)
        y_wind[i] = compute_station_wind_target(ow, gfs_w_st)
        lead_arr[i] = lh
        valid_ts[i] = vt_s
        init_day[i] = int(d.strftime("%Y%m%d"))

    logger.info("Loaded U-Net %s grid package: %d crops (raw4=%.1f MB)", split_name, n_crops, raw4.nbytes / 1e6)
    return {
        "raw4": raw4,
        "y_t2m": y_t2m,
        "y_wind": y_wind,
        "obs_t": obs_t,
        "obs_w": obs_w,
        "base_t": base_t,
        "base_w": base_w,
        "lead_hour": lead_arr,
        "valid_ts": valid_ts,
        "init_day": init_day,
    }


def _build_batch_cubes(
    pkg: dict[str, Any],
    indices: np.ndarray,
    *,
    elev_box: np.ndarray,
    lsm_box: np.ndarray,
    dcoast_box: np.ndarray,
    lat2d: np.ndarray,
    lon2d: np.ndarray,
) -> np.ndarray:
    bs = len(indices)
    out = np.empty((bs, len(M7_CORE_FEATURE_NAMES) + 1, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    for j, idx in enumerate(indices):
        r4 = pkg["raw4"][idx].astype(np.float32)
        vt = datetime.fromtimestamp(int(pkg["valid_ts"][idx]), tz=timezone.utc)
        cube, _ = build_m7_grid_feature_cube(
            gfs_t2m_c=r4[0],
            gfs_u10=r4[1],
            gfs_v10=r4[2],
            gfs_mslp_hpa=r4[3],
            lead_hour=int(pkg["lead_hour"][idx]),
            valid_time_utc=vt,
            elevation_m=elev_box,
            land_sea_mask=lsm_box,
            dist_to_coast_km=dcoast_box,
            lat2d=lat2d,
            lon2d=lon2d,
            extra_fields={"gfs_rh2m_pct": r4[4]},
        )
        out[j] = cube
    return out


def run_sparse_unet_comparison(
    *,
    epochs: int = 24,
    batch_size: int = 32,
    base_ch: int = 24,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    """
    Part C (Step 11): Sparse-supervision U-Net on GPU (4 GB VRAM, AMP float16 mixed precision).
    Loss computed ONLY at station pixels with valid observations via differentiable bilinear
    grid_sample; strict 100 km spatial-CV exclusion buffer identical to LightGBM S2.
    """
    import torch
    import torch.nn.functional as F
    from .train_cnn import BiasCorrectionUNet

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    catalog = json.loads(M7_STATION_CATALOG_PATH.read_text(encoding="utf-8"))
    stations = catalog["stations"]
    n_st = len(stations)
    st_lats = np.asarray([float(s["lat"]) for s in stations], dtype=np.float64)
    st_lons = np.asarray([float(s["lon"]) for s in stations], dtype=np.float64)
    is_vn = np.asarray([bool(s["isVietnam"]) for s in stations], dtype=bool)
    in_m6_t = np.asarray([bool(s["quality"]["inM6EvalT2m"]) for s in stations], dtype=bool)
    in_m6_w = np.asarray([bool(s["quality"]["inM6EvalWind"]) for s in stations], dtype=bool)
    in_tr_t = np.asarray([bool(s["quality"]["inM7TrainT2m"]) for s in stations], dtype=bool)
    in_tr_w = np.asarray([bool(s["quality"]["inM7TrainWind"]) for s in stations], dtype=bool)
    blocks = assign_spatial_blocks(st_lats, st_lons, n_blocks=N_SPATIAL_BLOCKS, seed=42)

    static_path = STATIC_FIELDS_PATH if STATIC_FIELDS_PATH.is_file() else (ML_MODELS_DIR / "static_fields.npz")
    elev_box, lsm_box = load_static_fields(static_path)
    dcoast_box = compute_distance_to_coast_km(lsm_box)
    lat2d = np.broadcast_to(box_lats_deg()[:, None], (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32)
    lon2d = np.broadcast_to(box_lons_deg()[None, :], (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32)

    obs_cache = [
        load_station_obs_arrays(str(s["id"]))
        if (STATIONS_OBS_DIR / f"{s['id']}.npz").is_file()
        else (np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32))
        for s in stations
    ]
    schedule = generate_m7_schedule(train_stride=DEFAULT_TRAIN_STRIDE_DAYS, val_stride=DEFAULT_VAL_STRIDE_DAYS)
    tr_pkg = _load_split_grid_package("train", schedule["train"], stations=stations, obs_cache=obs_cache, elev_box=elev_box, lsm_box=lsm_box, dcoast_box=dcoast_box)
    va_pkg = _load_split_grid_package("val", schedule["val"], stations=stations, obs_cache=obs_cache, elev_box=elev_box, lsm_box=lsm_box, dcoast_box=dcoast_box)
    te_pkg = _load_split_grid_package("test", schedule["test"], stations=stations, obs_cache=obs_cache, elev_box=elev_box, lsm_box=lsm_box, dcoast_box=dcoast_box)

    # Channel normalization stats computed strictly on train subset
    sample_idx = np.linspace(0, len(tr_pkg["lead_hour"]) - 1, min(200, len(tr_pkg["lead_hour"])), dtype=np.int32)
    sample_cubes = _build_batch_cubes(tr_pkg, sample_idx, elev_box=elev_box, lsm_box=lsm_box, dcoast_box=dcoast_box, lat2d=lat2d, lon2d=lon2d)
    ch_mean = np.mean(sample_cubes, axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    ch_std = np.maximum(np.std(sample_cubes, axis=(0, 2, 3), dtype=np.float64), 1e-4).astype(np.float32)
    del sample_cubes
    ch_mean_t = torch.from_numpy(ch_mean[None, :, None, None]).to(device)
    ch_std_t = torch.from_numpy(ch_std[None, :, None, None]).to(device)

    st_grid_xy = torch.from_numpy(_station_norm_grid_coords(st_lats, st_lons)).to(device)  # (N_st, 2)

    n_te = len(te_pkg["lead_hour"])
    oof_dt = np.full((n_te, n_st), np.nan, dtype=np.float32)
    oof_dw = np.full((n_te, n_st), np.nan, dtype=np.float32)
    fold_times: list[float] = []

    for b in folds:
        tf = time.perf_counter()
        sp = build_spatial_fold_split(st_lats, st_lons, blocks, b, buffer_km=SPATIAL_BUFFER_KM)
        tr_mask_t = torch.from_numpy(sp.train_mask & in_tr_t).to(device)
        tr_mask_w = torch.from_numpy(sp.train_mask & in_tr_w).to(device)
        te_st_mask = sp.test_mask

        torch.manual_seed(300 + b)
        net = BiasCorrectionUNet(in_channels=len(M7_CORE_FEATURE_NAMES) + 1, base_ch=base_ch, out_channels=2).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_loss = float("inf")
        best_state = None
        patience_left = 6
        rng = np.random.default_rng(300 + b)
        n_tr = len(tr_pkg["lead_hour"])
        n_va = len(va_pkg["lead_hour"])

        for ep in range(epochs):
            net.train()
            order = rng.permutation(n_tr)
            for i0 in range(0, n_tr, batch_size):
                bidx = order[i0 : i0 + batch_size]
                xc = _build_batch_cubes(tr_pkg, bidx, elev_box=elev_box, lsm_box=lsm_box, dcoast_box=dcoast_box, lat2d=lat2d, lon2d=lon2d)
                x_t = (torch.from_numpy(xc).to(device) - ch_mean_t) / ch_std_t
                yt = torch.from_numpy(tr_pkg["y_t2m"][bidx]).to(device)
                yw = torch.from_numpy(tr_pkg["y_wind"][bidx]).to(device)
                grid_b = st_grid_xy.view(1, 1, n_st, 2).expand(len(bidx), -1, -1, -1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out_2 = net(x_t)  # (B, 2, H, W)
                    sampled = F.grid_sample(out_2, grid_b, mode="bilinear", align_corners=True).squeeze(2)  # (B, 2, N_st)
                    mt = torch.isfinite(yt) & tr_mask_t.unsqueeze(0)
                    mw = torch.isfinite(yw) & tr_mask_w.unsqueeze(0)
                    loss_t = F.huber_loss(sampled[:, 0][mt], yt[mt], delta=2.0) if mt.any() else sampled.sum() * 0.0
                    loss_w = F.huber_loss(sampled[:, 1][mw], yw[mw], delta=1.5) if mw.any() else sampled.sum() * 0.0
                    loss = loss_t + loss_w
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

            # Validation loss strictly on training stations (held-out block untouched!)
            net.eval()
            val_sum = 0.0
            val_cnt = 0
            with torch.no_grad():
                for i0 in range(0, n_va, batch_size):
                    bidx = np.arange(i0, min(i0 + batch_size, n_va))
                    xc = _build_batch_cubes(va_pkg, bidx, elev_box=elev_box, lsm_box=lsm_box, dcoast_box=dcoast_box, lat2d=lat2d, lon2d=lon2d)
                    x_t = (torch.from_numpy(xc).to(device) - ch_mean_t) / ch_std_t
                    yt = torch.from_numpy(va_pkg["y_t2m"][bidx]).to(device)
                    yw = torch.from_numpy(va_pkg["y_wind"][bidx]).to(device)
                    grid_b = st_grid_xy.view(1, 1, n_st, 2).expand(len(bidx), -1, -1, -1)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        sampled = F.grid_sample(net(x_t), grid_b, mode="bilinear", align_corners=True).squeeze(2)
                        mt = torch.isfinite(yt) & tr_mask_t.unsqueeze(0)
                        mw = torch.isfinite(yw) & tr_mask_w.unsqueeze(0)
                        lt = F.huber_loss(sampled[:, 0][mt], yt[mt], delta=2.0) if mt.any() else torch.tensor(0.0, device=device)
                        lw = F.huber_loss(sampled[:, 1][mw], yw[mw], delta=1.5) if mw.any() else torch.tensor(0.0, device=device)
                    val_sum += float((lt + lw).item()) * len(bidx)
                    val_cnt += len(bidx)
            val_loss = val_sum / max(val_cnt, 1)
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                patience_left = 6
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            for i0 in range(0, n_te, batch_size):
                bidx = np.arange(i0, min(i0 + batch_size, n_te))
                xc = _build_batch_cubes(te_pkg, bidx, elev_box=elev_box, lsm_box=lsm_box, dcoast_box=dcoast_box, lat2d=lat2d, lon2d=lon2d)
                x_t = (torch.from_numpy(xc).to(device) - ch_mean_t) / ch_std_t
                grid_b = st_grid_xy.view(1, 1, n_st, 2).expand(len(bidx), -1, -1, -1)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    sampled = F.grid_sample(net(x_t), grid_b, mode="bilinear", align_corners=True).squeeze(2)
                s_np = sampled.float().cpu().numpy()
                oof_dt[bidx[:, None], np.where(te_st_mask)[0][None, :]] = s_np[:, 0, te_st_mask]
                oof_dw[bidx[:, None], np.where(te_st_mask)[0][None, :]] = s_np[:, 1, te_st_mask]

        fold_sec = round(time.perf_counter() - tf, 1)
        fold_times.append(fold_sec)
        logger.info("Sparse U-Net fold %d complete in %.1fs (bestValHuber=%.4f)", b, fold_sec, best_val_loss)
        del net, opt, best_state
        if use_amp:
            torch.cuda.empty_cache()

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024 * 1024), 1) if use_amp else 0.0

    # Score S2 Box and Vietnam vs Raw GFS (and compare against LightGBM M7 report if present)
    lgb_eval = json.loads(M7_EVAL_MODELS_PATH.read_text(encoding="utf-8")) if M7_EVAL_MODELS_PATH.is_file() else None
    day_grid = np.broadcast_to(te_pkg["init_day"][:, None], (n_te, n_st))
    blk_grid = np.broadcast_to(blocks[None, :], (n_te, n_st))
    vn_grid = np.broadcast_to(is_vn[None, :], (n_te, n_st))

    summary_vars: dict[str, Any] = {}
    for var, oof_d, base_arr, obs_arr, m6_flag in (
        ("t2m", oof_dt, te_pkg["base_t"], te_pkg["obs_t"], in_m6_t),
        ("wind", oof_dw, te_pkg["base_w"], te_pkg["obs_w"], in_m6_w),
    ):
        m6_grid = np.broadcast_to(m6_flag[None, :], (n_te, n_st))
        pred = base_arr + oof_d
        if var == "wind":
            pred = np.clip(pred, 0.0, None)
        ok_box = m6_grid & np.isfinite(pred) & np.isfinite(obs_arr)
        ok_vn = ok_box & vn_grid

        box_rmse = round(math.sqrt(float(np.mean((pred[ok_box] - obs_arr[ok_box]) ** 2))), 4)
        vn_rmse = round(math.sqrt(float(np.mean((pred[ok_vn] - obs_arr[ok_vn]) ** 2))), 4)
        raw_box_rmse = round(math.sqrt(float(np.mean((base_arr[ok_box] - obs_arr[ok_box]) ** 2))), 4)
        raw_vn_rmse = round(math.sqrt(float(np.mean((base_arr[ok_vn] - obs_arr[ok_vn]) ** 2))), 4)

        ci_box_raw = combine_dual_bootstrap_ci(
            paired_block_bootstrap_rmse_diff(pred[ok_box] - obs_arr[ok_box], base_arr[ok_box] - obs_arr[ok_box], day_grid[ok_box], n_boot=N_BOOT_REPLICATES, seed=701),
            paired_block_bootstrap_rmse_diff(pred[ok_box] - obs_arr[ok_box], base_arr[ok_box] - obs_arr[ok_box], blk_grid[ok_box], n_boot=N_BOOT_REPLICATES, seed=702),
        )
        ci_vn_raw = combine_dual_bootstrap_ci(
            paired_block_bootstrap_rmse_diff(pred[ok_vn] - obs_arr[ok_vn], base_arr[ok_vn] - obs_arr[ok_vn], day_grid[ok_vn], n_boot=N_BOOT_REPLICATES, seed=703),
            paired_block_bootstrap_rmse_diff(pred[ok_vn] - obs_arr[ok_vn], base_arr[ok_vn] - obs_arr[ok_vn], blk_grid[ok_vn], n_boot=N_BOOT_REPLICATES, seed=704),
        )
        lgb_box = lgb_eval["variables"][var]["s2"]["box"]["models"]["m7_lgbm"]["rmse"] if lgb_eval else None
        lgb_vn = lgb_eval["variables"][var]["s2"]["vietnam"]["models"]["m7_lgbm"]["rmse"] if lgb_eval else None
        summary_vars[var] = {
            "s2BoxRawRmse": raw_box_rmse,
            "s2BoxUnetRmse": box_rmse,
            "s2BoxLgbmRmse": lgb_box,
            "s2BoxUnetMinusRawCi": ci_box_raw,
            "s2VietnamRawRmse": raw_vn_rmse,
            "s2VietnamUnetRmse": vn_rmse,
            "s2VietnamLgbmRmse": lgb_vn,
            "s2VietnamUnetMinusRawCi": ci_vn_raw,
            "betterThanLgbmBoxAndVn": bool(lgb_box is not None and lgb_vn is not None and box_rmse < lgb_box and vn_rmse < lgb_vn),
        }

    out = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "mixedPrecisionAmp": use_amp,
        "baseChannels": base_ch,
        "foldsEvaluated": list(folds),
        "peakVramMB": peak_vram_mb,
        "peakRssMB": get_peak_rss_mb(),
        "foldTrainSec": fold_times,
        "totalSec": round(time.perf_counter() - t0, 1),
        "variables": summary_vars,
    }
    ML_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    M7_UNET_REPORT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Sparse U-Net comparison done in %.1fs | peakVRAM=%.1f MB | %s", out["totalSec"], peak_vram_mb, summary_vars)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Milestone 7 Part C: sparse-supervision GPU U-Net comparison")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--base-ch", type=int, default=24)
    args = parser.parse_args()
    res = run_sparse_unet_comparison(epochs=args.epochs, batch_size=args.batch_size, base_ch=args.base_ch)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
