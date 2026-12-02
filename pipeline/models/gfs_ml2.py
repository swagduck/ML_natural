from __future__ import annotations

import json
import logging
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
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
    regrid_to_half_degree,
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
from .base import decode_grib2_with_coords, request_with_retry
from .gfs import parse_gfs_idx

logger = logging.getLogger("pipeline.gfs_ml2")

WEATHER_VARIABLES = ("wind", "temp", "clouds", "precip", "pressure")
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
        "texture": f"/weather/gfs_ml2/{run_id}/{stem}.png",
        "meta": f"/weather/gfs_ml2/{run_id}/{stem}.json",
        "unit": sidecar.get("unit", VARIABLE_UNITS[variable]),
    }
    entry.update(quant)
    return entry


def _fetch_or_load_rh2m_box(
    *,
    gfs_dir: Path,
    run_dt: datetime,
    forecast_hour: int,
    gfs_base_url: str,
    session: requests.Session,
    allow_network: bool = True,
) -> np.ndarray | None:
    """
    Loads cached 0.5-deg SE Asia RH 2m box (61x81 float16) or fetches the single ~230 KB
    `RH:2 m above ground` GRIB2 message from NOAA GFS S3. Returns None cleanly if offline.
    """
    from ml.config import (
        BOX_HEIGHT,
        BOX_WIDTH,
        GLOBAL_COL_END,
        GLOBAL_COL_START,
        GLOBAL_ROW_END,
        GLOBAL_ROW_START,
    )

    cache_path = gfs_dir / "_rh2m_cache" / f"f{forecast_hour:03d}.npy"
    if cache_path.is_file():
        try:
            arr = np.load(cache_path, allow_pickle=False).astype(np.float32)
            if arr.shape == (BOX_HEIGHT, BOX_WIDTH) and np.all(np.isfinite(arr)):
                return arr
        except Exception:
            pass

    if not allow_network:
        return None

    dstr = run_dt.strftime("%Y%m%d")
    cyc = run_dt.strftime("%H")
    stem = f"{gfs_base_url}/gfs.{dstr}/{cyc}/atmos/gfs.t{cyc}z.pgrb2.0p50.f{forecast_hour:03d}"
    try:
        idx_resp = request_with_retry(session, "GET", f"{stem}.idx", timeout=20.0)
        if idx_resp.status_code != 200:
            return None
        entries = parse_gfs_idx(idx_resp.text)
        matches = [e for e in entries if e.var == "RH" and e.level == "2 m above ground"]
        if not matches:
            return None
        inst = [e for e in matches if "ave" not in e.forecast_desc.lower()]
        entry = inst[0] if inst else matches[0]
        rng = f"bytes={entry.start_byte}-{entry.end_byte}" if entry.end_byte is not None else f"bytes={entry.start_byte}-"
        resp = request_with_retry(session, "GET", stem, headers={"Range": rng}, timeout=30.0)
        if resp.status_code not in (200, 206):
            return None
        arr, lats, lons = decode_grib2_with_coords(resp.content)
        half = regrid_to_half_degree(arr, lats=lats, lons=lons)
        box = np.clip(
            half[GLOBAL_ROW_START:GLOBAL_ROW_END, GLOBAL_COL_START:GLOBAL_COL_END],
            0.0,
            100.0,
        ).astype(np.float32)
        if box.shape == (BOX_HEIGHT, BOX_WIDTH) and np.all(np.isfinite(box)):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(f".f{forecast_hour:03d}.tmp.{os.getpid()}.npy")
            np.save(tmp, box.astype(np.float16))
            os.replace(tmp, cache_path)
            return box
    except Exception as exc:
        logger.warning("gfs_ml2: could not fetch RH 2m for %s f%03d (%s)", run_dt.strftime("%Y%m%d%H"), forecast_hour, exc)
    return None


def run_gfs_ml2_pipeline(
    config: PipelineConfig,
    *,
    gfs_run_id: str | None = None,
    skip_db: bool = False,
    force_overwrite: bool = False,
    models_dir: Path | None = None,
    static_path: Path | None = None,
    allow_rh2m_network: bool = True,
) -> dict[str, Any]:
    """
    Post-GFS Milestone 7 station-trained regional ML bias-correction step (`gfs_ml2`):
      - Reads the latest complete GFS 0.5-deg run on disk.
      - Applies `StationV2BiasCorrector` ONLY to gate-approved variables (`t2m` only;
        wind, clouds, precip, and pressure remain bit-for-bit identical to GFS).
      - Land-only + verified support-radius (300..500 km) + 5-deg border feathering;
        active across all 4 cycles and all 3-hourly valid hours.
      - Archives 1-deg fields to `pipeline/archive/gfs_ml2/` and upserts MongoDB manifest.
      - Degrades gracefully (`status="disabled"`, clear warning log, zero crash) when
        model files or optional `lightgbm` dependency are absent.
    """
    started = time.perf_counter()

    try:
        from ml.inference import ModelWeightsUnavailableError
        from ml.inference_v2 import StationV2BiasCorrector

        corrector = StationV2BiasCorrector(models_dir=models_dir, static_path=static_path)
    except (ModelWeightsUnavailableError, ImportError) as exc:
        logger.warning("GFS-ML v2 disabled: %s Continuing cleanly without gfs_ml2.", exc)
        return {
            "model": "gfs_ml2",
            "modelLabel": "GFS-ML v2 (Station)",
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

    model_output_root = config.output_dir / "gfs_ml2"
    out_dir = model_output_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    correct_temp = "t2m" in corrector.passed_vars
    correct_wind = "wind" in corrector.passed_vars
    passthrough_vars = [v for v in WEATHER_VARIABLES if (v != "temp" or not correct_temp) and (v != "wind" or not correct_wind)]

    logger.info(
        "Generating GFS-ML v2 (Station-Trained) from GFS run %s (%d frames, corrected=%s, passthrough=%s)...",
        run_id,
        len(gfs_manifest.get("frames", [])),
        sorted(corrector.passed_vars),
        passthrough_vars,
    )

    ordered_frames: list[dict[str, Any]] = []
    archive_fields: dict[int, dict[str, np.ndarray]] = {}
    generated_vars = 0
    skipped_vars = 0

    with requests.Session() as sess:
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

            arch_path = archive_file_path(config.archive_dir, "gfs_ml2", run_id)
            need_arch = (force_overwrite or not arch_path.is_file()) and (fh % 6 == 0) and (0 <= fh <= 120)

            if not need_compute and not need_arch:
                skipped_vars += len(WEATHER_VARIABLES)
            else:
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

                rh2m_box = _fetch_or_load_rh2m_box(
                    gfs_dir=gfs_dir,
                    run_dt=run_dt,
                    forecast_hour=fh,
                    gfs_base_url=config.gfs_base_url,
                    session=sess,
                    allow_network=allow_rh2m_network,
                )

                corr = corrector.apply_to_global_gfs(
                    temp_k=temp_c_gfs + np.float32(273.15),
                    u10=u_gfs,
                    v10=v_gfs,
                    pressure_pa=pres_hpa_gfs * np.float32(100.0),
                    lead_hour=fh,
                    valid_time_utc=valid_dt,
                    rh2m_pct=rh2m_box,
                )
                temp_c_ml = corr["temp_k"] - np.float32(273.15)
                u_ml = corr["u10"]
                v_ml = corr["v10"]

                if need_compute:
                    for pvar in passthrough_vars:
                        stem = f"{pvar}_f{fh:03d}"
                        _atomic_copy_file(gfs_dir / f"{stem}.png", out_dir / f"{stem}.png")
                        sc = json.loads((gfs_dir / f"{stem}.json").read_text(encoding="utf-8"))
                        sc["model"] = "gfs_ml2"
                        atomic_write_json(out_dir / f"{stem}.json", sc)
                        existing_sidecars[pvar] = sc
                        generated_vars += 1

                    if correct_temp:
                        t_min = min(float(tq["min"]), float(np.min(temp_c_ml)))
                        t_max = max(float(tq["max"]), float(np.max(temp_c_ml)))
                        u8_t, q_t = encode_scalar_u8(temp_c_ml, fixed_min=t_min, fixed_max=t_max)
                        sc_t = build_sidecar_metadata(
                            model="gfs_ml2",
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

                    if correct_wind:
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
                            model="gfs_ml2",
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
            model_id="gfs_ml2",
            run_time=run_dt,
            fields_by_lead=archive_fields,
        )

    disk_manifest = {
        "runId": run_id,
        "runTime": run_iso,
        "model": "gfs_ml2",
        "modelLabel": "GFS-ML v2 (Station)",
        "modelKind": "hybrid",
        "provider": "NOAA GFS + Station-Trained LightGBM (T2m land-only)",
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

    pruned = prune_old_runs(model_output_root, keep_runs=config.keep_runs, keep_run_ids={run_id})

    mongo_doc = {
        "runId": run_id,
        "runTime": run_dt,
        "model": "gfs_ml2",
        "modelLabel": "GFS-ML v2 (Station)",
        "modelKind": "hybrid",
        "provider": "NOAA GFS + Station-Trained LightGBM (T2m land-only)",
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
        "model": "gfs_ml2",
        "modelLabel": "GFS-ML v2 (Station)",
        "modelKind": "hybrid",
        "correctedVariables": sorted(corrector.passed_vars),
        "passthroughVariables": passthrough_vars,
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
        "GFS-ML v2 pipeline complete: run=%s corrected=%s frames=%d size=%.2f MB elapsed=%.1fs",
        run_id,
        sorted(corrector.passed_vars),
        summary["frames"],
        summary["runSizeMB"],
        summary["elapsedSec"],
    )
    return summary
