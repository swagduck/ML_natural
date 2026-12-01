from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from .config import ALL_MODEL_IDS, normalize_model_id
from .regrid import (
    ARCHIVE_HEIGHT,
    ARCHIVE_WIDTH,
    ScalarQuantization,
    WindQuantization,
    decode_scalar_u8,
    decode_wind_rgb_u8,
    regrid_to_one_degree,
)

logger = logging.getLogger(__name__)

# Lead hours archived for every model run: 0..120h every 6h (21 leads)
ARCHIVE_LEAD_HOURS: tuple[int, ...] = tuple(range(0, 121, 6))

# Offset/scale constants keep float16 well within finite dynamic range (max 65504)
# while achieving ~0.03 K and ~0.03 hPa precision (instead of overflowing Pa > 65504).
_T2M_BASE_K = 273.15
_MSLP_BASE_PA = 100_000.0
_MSLP_SCALE_PA = 100.0


def archive_lats_deg() -> np.ndarray:
    """1.0-degree latitude grid: +90.0 down to -90.0 (181 rows)."""
    return np.linspace(90.0, -90.0, ARCHIVE_HEIGHT, dtype=np.float64)


def archive_lons_deg() -> np.ndarray:
    """1.0-degree longitude grid: -180.0 up to +179.0 (360 cols)."""
    return np.arange(-180.0, 180.0, 1.0, dtype=np.float64)


@dataclass(frozen=True)
class ArchivedRun:
    model: str
    run_id: str
    run_time: datetime
    lead_hours: tuple[int, ...]
    # Shapes: (num_leads, 181, 360) float32 in SI units (K, m/s, Pa)
    t2m_k: np.ndarray
    wind_speed_ms: np.ndarray
    mslp_pa: np.ndarray

    def index_of_lead(self, lead_hour: int) -> int | None:
        try:
            return self.lead_hours.index(lead_hour)
        except ValueError:
            return None

    def field_at_lead(self, variable: str, lead_hour: int) -> np.ndarray | None:
        idx = self.index_of_lead(lead_hour)
        if idx is None:
            return None
        if variable == "temp":
            return self.t2m_k[idx]
        if variable == "wind":
            return self.wind_speed_ms[idx]
        if variable == "pressure":
            return self.mslp_pa[idx] / np.float32(100.0)  # hPa for readable verification metrics
        raise ValueError(f"Unsupported verification variable: {variable!r}")


def parse_run_id_to_utc(run_id: str) -> datetime:
    return datetime.strptime(run_id, "%Y-%m-%dT%H-%M-%SZ").replace(tzinfo=timezone.utc)


def format_utc_to_run_id(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def archive_file_path(archive_dir: Path, model_id: str, run_id: str) -> Path:
    canonical = normalize_model_id(model_id)
    return archive_dir / canonical / f"{run_id}.npz"


def save_archive_run(
    *,
    archive_dir: Path,
    model_id: str,
    run_time: datetime,
    fields_by_lead: Mapping[int, Mapping[str, np.ndarray]],
) -> Path:
    """
    Saves T2m (K), 10m wind speed (m/s), and MSLP (Pa) at 1.0-degree resolution
    into a compressed float16 .npz archive atomically (temp file -> os.replace).
    Each lead entry in fields_by_lead must contain 'temp_k', 'wind_speed_ms' (or 'u10'+'v10'),
    and 'pressure_pa' on a (-180..180, +90..-90) global grid.
    """
    canonical = normalize_model_id(model_id)
    run_id = format_utc_to_run_id(run_time)
    target = archive_file_path(archive_dir, canonical, run_id)
    target.parent.mkdir(parents=True, exist_ok=True)

    sorted_leads = sorted(int(lh) for lh in fields_by_lead.keys() if int(lh) % 6 == 0 and 0 <= int(lh) <= 120)
    if not sorted_leads:
        raise ValueError(f"No 6-hourly leads (0..120h) provided to archive for {canonical} {run_id}")

    t2m_stack = np.empty((len(sorted_leads), ARCHIVE_HEIGHT, ARCHIVE_WIDTH), dtype=np.float16)
    wind_stack = np.empty((len(sorted_leads), ARCHIVE_HEIGHT, ARCHIVE_WIDTH), dtype=np.float16)
    mslp_stack = np.empty((len(sorted_leads), ARCHIVE_HEIGHT, ARCHIVE_WIDTH), dtype=np.float16)

    for idx, lh in enumerate(sorted_leads):
        bundle = fields_by_lead[lh]
        t2m_1deg = regrid_to_one_degree(bundle["temp_k"])
        if "wind_speed_ms" in bundle:
            ws_1deg = regrid_to_one_degree(bundle["wind_speed_ms"])
        else:
            u_1deg = regrid_to_one_degree(bundle["u10"])
            v_1deg = regrid_to_one_degree(bundle["v10"])
            ws_1deg = np.hypot(u_1deg, v_1deg)
        mslp_1deg = regrid_to_one_degree(bundle["pressure_pa"])

        t2m_stack[idx] = np.clip(t2m_1deg - np.float32(_T2M_BASE_K), -150.0, 120.0).astype(np.float16)
        wind_stack[idx] = np.clip(ws_1deg, 0.0, 200.0).astype(np.float16)
        mslp_stack[idx] = np.clip(
            (mslp_1deg - np.float32(_MSLP_BASE_PA)) / np.float32(_MSLP_SCALE_PA),
            -250.0,
            250.0,
        ).astype(np.float16)

    tmp_path = target.with_name(f".{target.stem}.tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(
            tmp_path,
            model=np.array(canonical),
            run_id=np.array(run_id),
            run_iso=np.array(run_time.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
            lead_hours=np.array(sorted_leads, dtype=np.int16),
            t2m_c_f16=t2m_stack,
            wind_speed_ms_f16=wind_stack,
            mslp_anom_hpa_f16=mslp_stack,
            t2m_base_k=np.float32(_T2M_BASE_K),
            mslp_base_pa=np.float32(_MSLP_BASE_PA),
            mslp_scale_pa=np.float32(_MSLP_SCALE_PA),
        )
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return target


def load_archive_run(npz_path: Path) -> ArchivedRun:
    with np.load(npz_path, allow_pickle=False) as data:
        model = str(data["model"].item())
        run_id = str(data["run_id"].item())
        run_time = parse_run_id_to_utc(run_id)
        lead_hours = tuple(int(x) for x in data["lead_hours"].tolist())

        t2m_base = float(data["t2m_base_k"]) if "t2m_base_k" in data else _T2M_BASE_K
        mslp_base = float(data["mslp_base_pa"]) if "mslp_base_pa" in data else _MSLP_BASE_PA
        mslp_scale = float(data["mslp_scale_pa"]) if "mslp_scale_pa" in data else _MSLP_SCALE_PA

        t2m_k = data["t2m_c_f16"].astype(np.float32) + np.float32(t2m_base)
        wind_ms = data["wind_speed_ms_f16"].astype(np.float32)
        mslp_pa = data["mslp_anom_hpa_f16"].astype(np.float32) * np.float32(mslp_scale) + np.float32(mslp_base)

    return ArchivedRun(
        model=normalize_model_id(model),
        run_id=run_id,
        run_time=run_time,
        lead_hours=lead_hours,
        t2m_k=t2m_k,
        wind_speed_ms=wind_ms,
        mslp_pa=mslp_pa,
    )


def build_archive_from_run_dir(
    *,
    run_dir: Path,
    archive_dir: Path,
    model_id: str,
    run_time: datetime,
    forecast_hours: Sequence[int] | None = None,
) -> Path | None:
    """
    Reconstructs a 1-degree float16 archive directly from existing 0.5-degree PNG + JSON
    sidecars on disk without re-downloading GRIB2 files (keeps re-runs 100% network-free).
    """
    target_leads = [
        lh for lh in (forecast_hours if forecast_hours is not None else ARCHIVE_LEAD_HOURS)
        if lh % 6 == 0 and 0 <= lh <= 120
    ]
    fields_by_lead: dict[int, dict[str, np.ndarray]] = {}

    for lh in target_leads:
        temp_png = run_dir / f"temp_f{lh:03d}.png"
        temp_json = run_dir / f"temp_f{lh:03d}.json"
        wind_png = run_dir / f"wind_f{lh:03d}.png"
        wind_json = run_dir / f"wind_f{lh:03d}.json"
        pres_png = run_dir / f"pressure_f{lh:03d}.png"
        pres_json = run_dir / f"pressure_f{lh:03d}.json"

        if not all(p.is_file() for p in (temp_png, temp_json, wind_png, wind_json, pres_png, pres_json)):
            continue

        try:
            t_meta = json.loads(temp_json.read_text(encoding="utf-8"))["quantization"]
            w_meta = json.loads(wind_json.read_text(encoding="utf-8"))["quantization"]
            p_meta = json.loads(pres_json.read_text(encoding="utf-8"))["quantization"]

            with Image.open(temp_png) as im:
                t_u8 = np.asarray(im.convert("L"), dtype=np.uint8)
            temp_c = decode_scalar_u8(t_u8, ScalarQuantization(float(t_meta["min"]), float(t_meta["max"])))

            with Image.open(wind_png) as im:
                w_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            u_grid, v_grid = decode_wind_rgb_u8(
                w_rgb,
                WindQuantization(
                    u_min=float(w_meta["uMin"]),
                    u_max=float(w_meta["uMax"]),
                    v_min=float(w_meta["vMin"]),
                    v_max=float(w_meta["vMax"]),
                    speed_max=float(w_meta["speedMax"]),
                ),
            )

            with Image.open(pres_png) as im:
                p_u8 = np.asarray(im.convert("L"), dtype=np.uint8)
            pres_hpa = decode_scalar_u8(p_u8, ScalarQuantization(float(p_meta["min"]), float(p_meta["max"])))

            fields_by_lead[lh] = {
                "temp_k": temp_c + np.float32(_T2M_BASE_K),
                "wind_speed_ms": np.hypot(u_grid, v_grid).astype(np.float32),
                "pressure_pa": pres_hpa * np.float32(100.0),
            }
        except Exception as exc:
            logger.warning("Failed reconstructing archive lead +%dh from %s: %s", lh, run_dir, exc)

    if not fields_by_lead:
        return None

    return save_archive_run(
        archive_dir=archive_dir,
        model_id=model_id,
        run_time=run_time,
        fields_by_lead=fields_by_lead,
    )


def list_archived_runs(
    archive_dir: Path,
    *,
    models: Sequence[str] | None = None,
) -> list[Path]:
    """Lists all .npz archive files sorted oldest -> newest across requested models."""
    if not archive_dir.exists():
        return []
    target_models = tuple(normalize_model_id(m) for m in models) if models else ALL_MODEL_IDS
    paths: list[Path] = []
    for m in target_models:
        mdir = archive_dir / m
        if not mdir.is_dir():
            continue
        for p in sorted(mdir.glob("*.npz")):
            if not p.name.startswith("."):
                paths.append(p)
    return paths


def prune_old_archives(
    archive_dir: Path,
    *,
    keep_days: int = 45,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Deletes verification archive .npz files older than `keep_days` and reports disk usage."""
    cutoff = (now_utc or datetime.now(timezone.utc)) - timedelta(days=keep_days)
    deleted: list[str] = []

    if archive_dir.exists():
        for m in ALL_MODEL_IDS:
            mdir = archive_dir / m
            if not mdir.is_dir():
                continue
            for npz_file in sorted(mdir.glob("*.npz")):
                if npz_file.name.startswith("."):
                    continue
                try:
                    run_dt = parse_run_id_to_utc(npz_file.stem)
                except ValueError:
                    continue
                if run_dt < cutoff:
                    npz_file.unlink(missing_ok=True)
                    deleted.append(f"{m}/{npz_file.name}")

        # Also prune old cached ERA5 truth slices beyond keep_days + 10 days buffer
        era5_dir = archive_dir / "_era5_truth"
        if era5_dir.is_dir():
            era5_cutoff = cutoff - timedelta(days=10)
            for npz_file in sorted(era5_dir.glob("*.npz")):
                try:
                    vt = parse_run_id_to_utc(npz_file.stem)
                except ValueError:
                    continue
                if vt < era5_cutoff:
                    npz_file.unlink(missing_ok=True)
                    deleted.append(f"_era5_truth/{npz_file.name}")

    total_bytes = sum(p.stat().st_size for p in archive_dir.rglob("*") if p.is_file()) if archive_dir.exists() else 0
    file_count = sum(1 for p in archive_dir.rglob("*.npz") if p.is_file() and not p.name.startswith(".")) if archive_dir.exists() else 0
    return {
        "deleted": deleted,
        "deletedCount": len(deleted),
        "fileCount": file_count,
        "totalBytes": total_bytes,
        "totalMB": round(total_bytes / (1024 * 1024), 2),
    }
