from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    GFS_DRIFT_NOTES,
    GFS_ERA5_DIR,
    INIT_CYCLE_UTC,
    LEAD_HOURS,
    ML_ARTIFACTS_DIR,
    STATIC_FIELDS_PATH,
    box_area_weights,
    box_lats_deg,
    box_lons_deg,
)
from .dataset_io import list_available_dates, load_date_sample, load_static_fields
from .features import FEATURE_NAMES, NUM_FEATURES, build_feature_cube, compute_error_targets, forecast_valid_time

logger = logging.getLogger("ml.train_cnn")

DEFAULT_SEED = 42


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        groups = 8 if out_ch % 8 == 0 else 4
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.skip(x)


class BiasCorrectionUNet(nn.Module):
    """
    Compact 3-level residual U-Net (~1.35M params) designed for 4 GB VRAM GPUs
    with mixed precision (AMP fp16).
    Input:  (B, NUM_FEATURES=18, 61, 81) normalized regional forecast + static + lead channels.
    Output: (B, 2, 61, 81) predicted additive errors [t2m_err_C, wind_err_ms].
    """

    def __init__(self, in_channels: int = NUM_FEATURES, base_ch: int = 48, out_channels: int = 2) -> None:
        super().__init__()
        self.enc1 = _ConvBlock(in_channels, base_ch)
        self.enc2 = _ConvBlock(base_ch, base_ch * 2, dropout=0.05)
        self.enc3 = _ConvBlock(base_ch * 2, base_ch * 4, dropout=0.10)
        self.bottleneck = _ConvBlock(base_ch * 4, base_ch * 4, dropout=0.10)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad (61, 81) -> (64, 84) so two 2x downsamples divide evenly
        h, w = x.shape[-2], x.shape[-1]
        pad_h = (4 - (h % 4)) % 4
        pad_w = (4 - (w % 4)) % 4
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bottleneck(e3)

        d2 = self.up2(b)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out = self.head(d1)
        return out[:, :, :h, :w]


def _load_field_split(
    dates: list[date],
    *,
    elevation_m: np.ndarray,
    land_sea_mask: np.ndarray,
    data_dir: Path = GFS_ERA5_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Loads full regional 2D feature cubes and target cubes for all (date, lead) pairs.
    Shape X: (N, 18, 61, 81) float32 (~580 MB for 273x6=1,638 samples; fits cleanly inside RAM budget).
    Shape Y: (N, 2, 61, 81) float32 (~65 MB).
    """
    n_samples = len(dates) * len(LEAD_HOURS)
    X = np.empty((n_samples, NUM_FEATURES, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
    Y = np.empty((n_samples, 2, BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)

    lat2d = np.broadcast_to(box_lats_deg()[:, None], (BOX_HEIGHT, BOX_WIDTH))
    lon2d = np.broadcast_to(box_lons_deg()[None, :], (BOX_HEIGHT, BOX_WIDTH))

    cursor = 0
    for d in dates:
        sample = load_date_sample(d, data_dir=data_dir)
        d_str = d.isoformat()
        for l_idx, lh in enumerate(sample.lead_hours):
            if lh not in LEAD_HOURS:
                continue
            vt = forecast_valid_time(d_str, lh, INIT_CYCLE_UTC)
            X[cursor] = build_feature_cube(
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
            tgts = compute_error_targets(
                era5_t2m_c=sample.era5_t2m_c[l_idx],
                era5_wind_ms=sample.era5_wind_ms[l_idx],
                gfs_t2m_c=sample.gfs_t2m_c[l_idx],
                gfs_wind_ms=sample.gfs_wind_ms[l_idx],
            )
            Y[cursor, 0] = tgts["t2m"]
            Y[cursor, 1] = tgts["wind"]
            cursor += 1

    return X[:cursor], Y[:cursor]


def train_cnn_model(
    *,
    epochs: int = 45,
    batch_size: int = 16,
    base_ch: int = 48,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = DEFAULT_SEED,
    data_dir: Path = GFS_ERA5_DIR,
    artifacts_dir: Path = ML_ARTIFACTS_DIR,
) -> dict[str, Any]:
    started = time.perf_counter()
    _seed_everything(seed)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    splits = list_available_dates(data_dir=data_dir)
    train_dates, val_dates, test_dates = splits["train"], splits["val"], splits["test"]
    if not train_dates or not val_dates:
        raise RuntimeError(f"Insufficient dataset splits: train={len(train_dates)}, val={len(val_dates)}")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    elev, lsm = load_static_fields(STATIC_FIELDS_PATH)

    logger.info("Loading 2D field tensors for CNN on %s (train=%d dates, val=%d dates)...", device_name, len(train_dates), len(val_dates))
    X_tr, Y_tr = _load_field_split(train_dates, elevation_m=elev, land_sea_mask=lsm, data_dir=data_dir)
    X_va, Y_va = _load_field_split(val_dates, elevation_m=elev, land_sea_mask=lsm, data_dir=data_dir)

    # Channel-wise standardization fit STRICTLY on training data only (in-place to save RAM!)
    ch_mean = X_tr.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    ch_std = X_tr.std(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    ch_std = np.where(ch_std < 1e-5, np.float32(1.0), ch_std)

    X_tr -= ch_mean[None, :, None, None]
    X_tr /= ch_std[None, :, None, None]
    X_va -= ch_mean[None, :, None, None]
    X_va /= ch_std[None, :, None, None]

    # Target variance scaling (from train only) so t2m and wind gradients are balanced
    tgt_scale = np.array(
        [
            max(0.5, float(np.std(Y_tr[:, 0]))),
            max(0.5, float(np.std(Y_tr[:, 1]))),
        ],
        dtype=np.float32,
    )

    area_w_np = box_area_weights().astype(np.float32)
    area_w_np /= float(np.mean(area_w_np))
    area_w_t = torch.from_numpy(area_w_np).to(device).view(1, 1, BOX_HEIGHT, BOX_WIDTH)
    inv_var_t = torch.from_numpy((1.0 / (tgt_scale * tgt_scale)).astype(np.float32)).to(device).view(1, 2, 1, 1)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
    val_ds = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(Y_va))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=use_cuda)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=use_cuda)

    model = BiasCorrectionUNet(in_channels=NUM_FEATURES, base_ch=base_ch, out_channels=2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("BiasCorrectionUNet initialized: %s trainable params on %s (batch=%d, AMP=%s)", f"{n_params:,}", device_name, batch_size, use_cuda)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    ckpt_path = artifacts_dir / "cnn_seasia.pt"
    history: list[dict[str, float]] = []

    raw_val_t2m_rmse = float(np.sqrt(np.mean((Y_va[:, 0] ** 2) * area_w_np[None, :, :])))
    raw_val_wind_rmse = float(np.sqrt(np.mean((Y_va[:, 1] ** 2) * area_w_np[None, :, :])))

    for ep in range(1, epochs + 1):
        model.train()
        tr_sq = np.zeros(2, dtype=np.float64)
        tr_n = 0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                pred = model(xb)
                sq_err = (pred - yb) ** 2
                loss = torch.mean(sq_err * area_w_t * inv_var_t)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                w_sq = (sq_err.float() * area_w_t).mean(dim=(2, 3)).sum(dim=0).cpu().numpy()
                tr_sq += w_sq
                tr_n += xb.shape[0]

        scheduler.step()

        model.eval()
        va_sq = np.zeros(2, dtype=np.float64)
        va_loss_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    pred = model(xb)
                    sq_err = (pred - yb) ** 2
                    vloss = torch.mean(sq_err * area_w_t * inv_var_t)
                va_loss_sum += float(vloss.item()) * xb.shape[0]
                va_sq += (sq_err.float() * area_w_t).mean(dim=(2, 3)).sum(dim=0).cpu().numpy()
                va_n += xb.shape[0]

        tr_t2m_rmse = float(np.sqrt(tr_sq[0] / max(1, tr_n)))
        tr_wind_rmse = float(np.sqrt(tr_sq[1] / max(1, tr_n)))
        va_t2m_rmse = float(np.sqrt(va_sq[0] / max(1, va_n)))
        va_wind_rmse = float(np.sqrt(va_sq[1] / max(1, va_n)))
        val_loss = va_loss_sum / max(1, va_n)

        history.append(
            {
                "epoch": ep,
                "trainT2mRmse": round(tr_t2m_rmse, 4),
                "valT2mRmse": round(va_t2m_rmse, 4),
                "trainWindRmse": round(tr_wind_rmse, 4),
                "valWindRmse": round(va_wind_rmse, 4),
                "valCombinedLoss": round(val_loss, 5),
            }
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = ep
            no_improve = 0
            tmp_ckpt = ckpt_path.with_name(f".{ckpt_path.stem}.tmp.{os.getpid()}.pt")
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "in_channels": int(NUM_FEATURES),
                    "base_ch": int(base_ch),
                    "ch_mean": torch.as_tensor(ch_mean, dtype=torch.float32).cpu(),
                    "ch_std": torch.as_tensor(ch_std, dtype=torch.float32).cpu(),
                    "feature_names": list(FEATURE_NAMES),
                    "best_epoch": int(best_epoch),
                    "val_t2m_rmse": float(va_t2m_rmse),
                    "val_wind_rmse": float(va_wind_rmse),
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, ckpt_path)
        else:
            no_improve += 1

        if ep % 5 == 0 or ep == 1 or no_improve == 0:
            logger.info(
                "Epoch %02d/%02d: val_t2m=%.4f (tr %.4f) | val_wind=%.4f (tr %.4f) | loss=%.5f%s",
                ep,
                epochs,
                va_t2m_rmse,
                tr_t2m_rmse,
                va_wind_rmse,
                tr_wind_rmse,
                val_loss,
                " *" if no_improve == 0 else "",
            )

        if no_improve >= patience:
            logger.info("Early stopping at epoch %d (best epoch %d)", ep, best_epoch)
            break

    peak_vram_bytes = int(torch.cuda.max_memory_allocated()) if use_cuda else 0
    peak_vram_mb = round(peak_vram_bytes / (1024 * 1024), 2)
    best_row = next((r for r in history if r["epoch"] == best_epoch), history[-1])
    total_sec = time.perf_counter() - started

    card = {
        "model": "unet_cnn",
        "modelType": "3-level Residual U-Net CNN (PyTorch AMP fp16)",
        "createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device_name,
        "cudaUsed": use_cuda,
        "mixedPrecisionFp16": use_cuda,
        "paramCount": int(n_params),
        "peakVramBytes": peak_vram_bytes,
        "peakVramMB": peak_vram_mb,
        "trainingPeriod": [train_dates[0].isoformat(), train_dates[-1].isoformat()],
        "validationPeriod": [val_dates[0].isoformat(), val_dates[-1].isoformat()],
        "testPeriodUntouched": [test_dates[0].isoformat(), test_dates[-1].isoformat()] if test_dates else None,
        "splitDateCounts": {"train": len(train_dates), "val": len(val_dates), "test": len(test_dates)},
        "trainFieldSamples": int(X_tr.shape[0]),
        "valFieldSamples": int(X_va.shape[0]),
        "features": list(FEATURE_NAMES),
        "dataSources": ["NOAA GFS 0.5° (00Z)", "ERA5 Reanalysis (Earthmover AWS / Google ARCO-ERA5)"],
        "gfsDriftNotes": list(GFS_DRIFT_NOTES),
        "hyperparameters": {
            "epochsMax": epochs,
            "bestEpoch": best_epoch,
            "epochsRan": len(history),
            "batchSize": batch_size,
            "baseChannels": base_ch,
            "lr": lr,
            "weightDecay": weight_decay,
            "patience": patience,
            "seed": seed,
        },
        "seed": seed,
        "totalTrainTimeSec": round(total_sec, 1),
        "valMetrics": {
            "t2m": {
                "rawGfsValRmse": round(raw_val_t2m_rmse, 4),
                "valRmse": best_row["valT2mRmse"],
                "valRmseGainPct": round(100.0 * (raw_val_t2m_rmse - best_row["valT2mRmse"]) / max(raw_val_t2m_rmse, 1e-6), 2),
            },
            "wind": {
                "rawGfsValRmse": round(raw_val_wind_rmse, 4),
                "valRmse": best_row["valWindRmse"],
                "valRmseGainPct": round(100.0 * (raw_val_wind_rmse - best_row["valWindRmse"]) / max(raw_val_wind_rmse, 1e-6), 2),
            },
        },
        "learningCurve": history,
    }

    card_path = artifacts_dir / "cnn_card.json"
    tmp_card = card_path.with_name(f".{card_path.stem}.tmp.{os.getpid()}.json")
    tmp_card.write_text(json.dumps(card, indent=2), encoding="utf-8")
    os.replace(tmp_card, card_path)

    logger.info(
        "CNN finished in %.1fs on %s (peak VRAM=%.1f MB): best_ep=%d, val_t2m=%.4f (raw %.4f), val_wind=%.4f (raw %.4f)",
        total_sec,
        device_name,
        peak_vram_mb,
        best_epoch,
        best_row["valT2mRmse"],
        raw_val_t2m_rmse,
        best_row["valWindRmse"],
        raw_val_wind_rmse,
    )

    del X_tr, Y_tr, X_va, Y_va, model, optimizer
    if use_cuda:
        torch.cuda.empty_cache()
    gc.collect()
    return card


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="Train GPU U-Net/CNN bias-correction model for SE Asia")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base-ch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    card = train_cnn_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        base_ch=args.base_ch,
        lr=args.lr,
        seed=args.seed,
    )
    print(json.dumps({k: v for k, v in card.items() if k != "learningCurve"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
