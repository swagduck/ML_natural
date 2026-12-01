from __future__ import annotations

import json
import logging
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..archive import archive_file_path, save_archive_run
from ..config import PipelineConfig
from ..regrid import (
    GRID_METADATA,
    ScalarQuantization,
    WindQuantization,
    build_sidecar_metadata,
    decode_scalar_u8,
    decode_wind_rgb_u8,
    encode_scalar_u8,
    encode_wind_rgb_u8,
    scalar_u8_to_png_image,
    wind_rgb_u8_to_png_image,
)
from ..storage import (
    atomic_write_json,
    atomic_write_png,
    compute_directory_size_bytes,
    load_valid_sidecar,
    prune_old_runs,
    upsert_weather_run_manifest,
)

logger = logging.getLogger("pipeline.gfs_ml")

WEATHER_VARIABLES = ("wind", "temp", "clouds", "precip", "pressure")
PASSTHROUGH_VARIABLES = ("clouds", "precip", "pressure")
VARIABLE_UNITS: dict[str, str] = {
    "wind": "m/s",
    "temp": "°C",
    "clouds": "%",
    "precip": "mm/h",
    "pressure": "hPa",
}


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.tmp.{os.getpid()}{dst.suffix}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _find_latest_gfs_run_dir(output_dir: Path, preferred_run_id: str | None = None) -> Path:
    gfs_root = output_dir / "gfs"
    if preferred_run_id:
        cand = gfs_root / preferred_run_id
        if (cand / "manifest.json").is_file():
            return cand
    if not gfs_root.is_dir():
        raise FileNotFoundError(f"No GFS runs found under {gfs_root}; run GFS pipeline first")
    candidates = sorted(
        [d for d in gfs_root.iterdir() if d.is_dir() and (d / "manifest.json").is_file()],
        key=lambda p: p.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No complete GFS manifest found under {gfs_root}")
    return candidates[0]


def _frame_file_entry(run_id: str, variable: str, forecast_hour: int, sidecar: dict[str, Any]) -> dict[str, Any]:
    stem = f"{variable}_f{forecast_hour:03d}"
    quant = sidecar.get("quantization", {})
    entry: dict[str, Any] = {
        "texture": f"/weather/gfs_ml/{run_id}/{stem}.png",
        "meta": f"/weather/gfs_ml/{run_id}/{stem}.json",
        "unit": sidecar.get("unit", VARIABLE_UNITS[variable]),
    }
    entry.update(quant)
    return entry


def run_gfs_ml_pipeline(
    config: PipelineConfig,
    *,
    gfs_run_id: str | None = None,
    skip_db: bool = False,
    force_overwrite: bool = False,
    artifacts_dir: Path | None = None,
    static_path: Path | None = None,
) -> dict[str, Any]:
    """
    Post-GFS regional ML bias-correction step (only runs when the Milestone 5 gate passed):
      - Reads the latest complete GFS 0.5° run on disk (zero extra NOAA downloads).
      - Applies `ProductionBiasCorrector` (CPU-only) to 2m Temp and 10m Wind inside
        0-30N, 90-130E with a smooth 5° raised-cosine feather to unmodified global GFS.
      - Copies Clouds, Precip, and Pressure unchanged from GFS.
      - Quantizes Temp and Wind using GFS's bounds (widened only if exceeded) so every
        pixel outside Southeast Asia is bit-for-bit identical to GFS.
      - Archives 1° fields to `pipeline/archive/gfs_ml/` and upserts unique (model, runTime).
      - Degrades gracefully (logs warning and returns status="disabled") if model weights
        or optional PyTorch runtime dependencies are absent.
    """
    started = time.perf_counter()

    # Load gate-approved corrector and validation-tuned wind storm guard thresholds
    try:
        from ml.config import WIND_STORM_GUARD_HIGH_MS, WIND_STORM_GUARD_LOW_MS
        from ml.inference import ModelWeightsUnavailableError, ProductionBiasCorrector

        corrector = ProductionBiasCorrector(
            artifacts_dir=artifacts_dir,
            static_path=static_path,
        )
    except (ModelWeightsUnavailableError, ImportError) as exc:
        logger.warning(
            "GFS-ML disabled: %s Continuing cleanly without gfs_ml.",
            exc,
        )
        return {
            "model": "gfs_ml",
            "modelLabel": "GFS-ML (SE Asia)",
            "modelKind": "hybrid",
            "status": "disabled",
            "reason": str(exc),
            "elapsedSec": round(time.perf_counter() - started, 2),
        }

    gfs_dir = _find_latest_gfs_run_dir(config.output_dir, preferred_run_id=gfs_run_id)
    gfs_manifest = json.loads((gfs_dir / "manifest.json").read_text(encoding="utf-8"))
    run_id = str(gfs_manifest["runId"])
    run_iso = str(gfs_manifest["runTime"])
    run_dt = datetime.fromisoformat(run_iso.replace("Z", "+00:00")).astimezone(timezone.utc)
    step_hours = int(gfs_manifest.get("stepHours", 3))
    cycle_str = str(gfs_manifest.get("cycle", run_dt.strftime("%HZ")))

    model_output_root = config.output_dir / "gfs_ml"
    out_dir = model_output_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Generating GFS-ML (SE Asia) [%s] from GFS run %s (%d frames, vars=%s, wind_storm_guard=%.1f..%.1f m/s)...",
        corrector.model_kind,
        run_id,
        len(gfs_manifest.get("frames", [])),
        sorted(corrector.corrected_vars),
        WIND_STORM_GUARD_LOW_MS,
        WIND_STORM_GUARD_HIGH_MS,
    )

    ordered_frames: list[dict[str, Any]] = []
    archive_fields: dict[int, dict[str, np.ndarray]] = {}
    generated_vars = 0
    skipped_vars = 0

    for gfs_frame in gfs_manifest.get("frames", []):
        fh = int(gfs_frame["forecastHour"])
        valid_iso = str(gfs_frame["validTime"])
        valid_dt = datetime.fromisoformat(valid_iso.replace("Z", "+00:00")).astimezone(timezone.utc)

        existing_sidecars: dict[str, dict[str, Any]] = {}
        need_compute = force_overwrite
        for var in WEATHER_VARIABLES:
            stem = f"{var}_f{fh:03d}"
            loaded = None if force_overwrite else load_valid_sidecar(out_dir / f"{stem}.png", out_dir / f"{stem}.json")
            if loaded is not None:
                existing_sidecars[var] = loaded
            else:
                need_compute = True

        # Check if we also need archive fields at 6h leads
        arch_path = archive_file_path(config.archive_dir, "gfs_ml", run_id)
        need_arch = (force_overwrite or not arch_path.is_file()) and (fh % 6 == 0) and (0 <= fh <= 120)

        if not need_compute and not need_arch:
            skipped_vars += len(WEATHER_VARIABLES)
        else:
            # Read GFS inputs from disk
            gfs_temp_sc = json.loads((gfs_dir / f"temp_f{fh:03d}.json").read_text(encoding="utf-8"))
            gfs_wind_sc = json.loads((gfs_dir / f"wind_f{fh:03d}.json").read_text(encoding="utf-8"))
            gfs_pres_sc = json.loads((gfs_dir / f"pressure_f{fh:03d}.json").read_text(encoding="utf-8"))

            tq = gfs_temp_sc["quantization"]
            wq = gfs_wind_sc["quantization"]
            pq = gfs_pres_sc["quantization"]

            with Image.open(gfs_dir / f"temp_f{fh:03d}.png") as im_t:
                temp_c_gfs = decode_scalar_u8(np.asarray(im_t, dtype=np.uint8), ScalarQuantization(tq["min"], tq["max"]))
            with Image.open(gfs_dir / f"wind_f{fh:03d}.png") as im_w:
                u_gfs, v_gfs = decode_wind_rgb_u8(
                    np.asarray(im_w.convert("RGB"), dtype=np.uint8),
                    WindQuantization(wq["uMin"], wq["uMax"], wq["vMin"], wq["vMax"], wq["speedMax"]),
                )
            with Image.open(gfs_dir / f"pressure_f{fh:03d}.png") as im_p:
                pres_hpa_gfs = decode_scalar_u8(np.asarray(im_p, dtype=np.uint8), ScalarQuantization(pq["min"], pq["max"]))

            # Apply regional ML correction with smooth high-wind storm guard w(GFS wind speed):
            # w = 1 below WIND_STORM_GUARD_LOW_MS, ramping smoothly to 0 at WIND_STORM_GUARD_HIGH_MS.
            # Temperature correction is unchanged.
            corr = corrector.apply_to_global_gfs(
                temp_k=temp_c_gfs + np.float32(273.15),
                u10=u_gfs,
                v10=v_gfs,
                pressure_pa=pres_hpa_gfs * np.float32(100.0),
                lead_hour=fh,
                valid_time_utc=valid_dt,
                wind_guard_low_ms=WIND_STORM_GUARD_LOW_MS,
                wind_guard_high_ms=WIND_STORM_GUARD_HIGH_MS,
            )

            temp_c_ml = corr["temp_k"] - np.float32(273.15)
            u_ml = corr["u10"]
            v_ml = corr["v10"]

            if need_compute:
                # 1. Passthrough variables: copy PNG directly, rewrite model tag in sidecar
                for pvar in PASSTHROUGH_VARIABLES:
                    stem = f"{pvar}_f{fh:03d}"
                    _atomic_copy_file(gfs_dir / f"{stem}.png", out_dir / f"{stem}.png")
                    sc = json.loads((gfs_dir / f"{stem}.json").read_text(encoding="utf-8"))
                    sc["model"] = "gfs_ml"
                    atomic_write_json(out_dir / f"{stem}.json", sc)
                    existing_sidecars[pvar] = sc
                    generated_vars += 1

                # 2. Corrected Temp: preserve GFS bounds unless corrected min/max exceeds them
                t_min = min(float(tq["min"]), float(np.min(temp_c_ml)))
                t_max = max(float(tq["max"]), float(np.max(temp_c_ml)))
                u8_t, q_t = encode_scalar_u8(temp_c_ml, fixed_min=t_min, fixed_max=t_max)
                sc_t = build_sidecar_metadata(
                    model="gfs_ml",
                    variable="temp",
                    unit=VARIABLE_UNITS["temp"],
                    run_iso=run_iso,
                    valid_iso=valid_iso,
                    forecast_hour=fh,
                    quant=q_t,
                )
                atomic_write_png(out_dir / f"temp_f{fh:03d}.png", scalar_u8_to_png_image(u8_t))
                atomic_write_json(out_dir / f"temp_f{fh:03d}.json", sc_t)
                existing_sidecars["temp"] = sc_t
                generated_vars += 1

                # 3. Corrected Wind: preserve GFS u/v/speed bounds unless exceeded
                spd_ml = np.hypot(u_ml, v_ml)
                u_bounds = (min(float(wq["uMin"]), float(np.min(u_ml))), max(float(wq["uMax"]), float(np.max(u_ml))))
                v_bounds = (min(float(wq["vMin"]), float(np.min(v_ml))), max(float(wq["vMax"]), float(np.max(v_ml))))
                spd_max = max(float(wq["speedMax"]), float(np.max(spd_ml)))
                rgb_w, q_w = encode_wind_rgb_u8(
                    u_ml,
                    v_ml,
                    fixed_u_bounds=u_bounds,
                    fixed_v_bounds=v_bounds,
                    fixed_speed_max=spd_max,
                )
                sc_w = build_sidecar_metadata(
                    model="gfs_ml",
                    variable="wind",
                    unit=VARIABLE_UNITS["wind"],
                    run_iso=run_iso,
                    valid_iso=valid_iso,
                    forecast_hour=fh,
                    quant=q_w,
                )
                atomic_write_png(out_dir / f"wind_f{fh:03d}.png", wind_rgb_u8_to_png_image(rgb_w))
                atomic_write_json(out_dir / f"wind_f{fh:03d}.json", sc_w)
                existing_sidecars["wind"] = sc_w
                generated_vars += 1

            if need_arch:
                archive_fields[fh] = {
                    "temp_k": corr["temp_k"],
                    "wind_speed_ms": np.hypot(u_ml, v_ml).astype(np.float32),
                    "pressure_pa": pres_hpa_gfs * np.float32(100.0),
                }

        frame_files = {
            var: _frame_file_entry(run_id, var, fh, existing_sidecars[var])
            for var in WEATHER_VARIABLES
        }
        ordered_frames.append({"forecastHour": fh, "validTime": valid_dt, "files": frame_files})

    if archive_fields:
        save_archive_run(
            archive_dir=config.archive_dir,
            model_id="gfs_ml",
            run_time=run_dt,
            fields_by_lead=archive_fields,
        )

    disk_manifest = {
        "runId": run_id,
        "runTime": run_iso,
        "model": "gfs_ml",
        "modelLabel": "GFS-ML (SE Asia)",
        "modelKind": "hybrid",
        "provider": f"NOAA GFS + SE Asia ML ({corrector.model_kind.upper()})",
        "cycle": cycle_str,
        "status": "complete",
        "resolutionDeg": GRID_METADATA["resolutionDeg"],
        "grid": dict(GRID_METADATA),
        "variables": list(WEATHER_VARIABLES),
        "stepHours": step_hours,
        "frames": [
            {
                "forecastHour": f["forecastHour"],
                "validTime": f["validTime"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "files": f["files"],
            }
            for f in ordered_frames
        ],
    }
    atomic_write_json(out_dir / "manifest.json", disk_manifest)

    pruned = prune_old_runs(
        model_output_root,
        keep_runs=config.keep_runs,
        keep_run_ids={run_id},
    )

    mongo_doc = {
        "runId": run_id,
        "runTime": run_dt,
        "model": "gfs_ml",
        "modelLabel": "GFS-ML (SE Asia)",
        "modelKind": "hybrid",
        "provider": f"NOAA GFS + SE Asia ML ({corrector.model_kind.upper()})",
        "cycle": cycle_str,
        "status": "complete",
        "resolutionDeg": GRID_METADATA["resolutionDeg"],
        "grid": dict(GRID_METADATA),
        "variables": list(WEATHER_VARIABLES),
        "stepHours": step_hours,
        "frames": ordered_frames,
    }

    if not skip_db:
        assert config.mongodb_uri is not None and config.mongodb_db is not None
        upsert_weather_run_manifest(
            mongodb_uri=config.mongodb_uri,
            mongodb_db=config.mongodb_db,
            manifest_doc=mongo_doc,
            keep_runs=config.keep_runs,
        )

    size_bytes = compute_directory_size_bytes(out_dir)
    elapsed = time.perf_counter() - started
    summary = {
        "model": "gfs_ml",
        "modelLabel": "GFS-ML (SE Asia)",
        "modelKind": "hybrid",
        "mlBackend": corrector.model_kind,
        "correctedVariables": sorted(corrector.corrected_vars),
        "windStormGuard": {"lowMs": WIND_STORM_GUARD_LOW_MS, "highMs": WIND_STORM_GUARD_HIGH_MS},
        "runId": run_id,
        "runTime": run_iso,
        "stepHours": step_hours,
        "frames": len(ordered_frames),
        "variablesGenerated": generated_vars,
        "variablesSkipped": skipped_vars,
        "prunedRuns": pruned,
        "runSizeBytes": size_bytes,
        "runSizeMB": round(size_bytes / (1024 * 1024), 2),
        "elapsedSec": round(elapsed, 2),
    }
    logger.info(
        "GFS-ML pipeline complete: run=%s backend=%s frames=%d generated=%d skipped=%d size=%.2f MB elapsed=%.1fs",
        run_id,
        corrector.model_kind,
        summary["frames"],
        generated_vars,
        skipped_vars,
        summary["runSizeMB"],
        summary["elapsedSec"],
    )
    return summary
