from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import requests

from .archive import (
    archive_file_path,
    build_archive_from_run_dir,
    prune_old_archives,
    save_archive_run,
)
from .config import ALL_MODEL_IDS, PipelineConfig, load_pipeline_config, normalize_model_id
from .cyclone_tracker import run_cyclone_tracker_for_model
from .cyclone_verify import run_cyclone_verification
from .models import ModelAdapter, ModelCycle, RunFetchContext, create_model_adapter
from .models.gfs_ml import run_gfs_ml_pipeline
from .models.gfs_ml2 import run_gfs_ml2_pipeline
from .regrid import (
    GRID_METADATA,
    build_sidecar_metadata,
    encode_scalar_u8,
    encode_wind_rgb_u8,
    scalar_u8_to_png_image,
    wind_rgb_u8_to_png_image,
)
from .storage import (
    atomic_write_json,
    atomic_write_png,
    compute_directory_size_bytes,
    load_valid_sidecar,
    migrate_legacy_gfs_layout,
    prune_old_runs,
    upsert_weather_run_manifest,
)
from .verify import run_verification

logger = logging.getLogger("pipeline.run")

WEATHER_VARIABLES = ("wind", "temp", "clouds", "precip", "pressure")

VARIABLE_UNITS: dict[str, str] = {
    "wind": "m/s",
    "temp": "°C",
    "clouds": "%",
    "precip": "mm/h",
    "pressure": "hPa",
}


def _file_paths(run_dir: Path, variable: str, forecast_hour: int) -> tuple[Path, Path]:
    stem = f"{variable}_f{forecast_hour:03d}"
    return run_dir / f"{stem}.png", run_dir / f"{stem}.json"


def _frame_file_entry(
    model_id: str,
    run_id: str,
    variable: str,
    forecast_hour: int,
    sidecar: dict[str, Any],
) -> dict[str, Any]:
    stem = f"{variable}_f{forecast_hour:03d}"
    quant = sidecar.get("quantization", {})
    entry: dict[str, Any] = {
        "texture": f"/weather/{model_id}/{run_id}/{stem}.png",
        "meta": f"/weather/{model_id}/{run_id}/{stem}.json",
        "unit": sidecar.get("unit", VARIABLE_UNITS[variable]),
    }
    entry.update(quant)
    return entry


def process_forecast_hour(
    *,
    adapter: ModelAdapter,
    cycle: ModelCycle,
    forecast_hour: int,
    step_hours: int,
    run_dir: Path,
    context: RunFetchContext,
) -> tuple[dict[str, Any], int, int, dict[str, np.ndarray] | None]:
    """
    Processes a single forecast hour idempotently for any model adapter:
      - Skips variables whose PNG + JSON sidecar already exist and validate.
      - Downloads only missing GRIB2 byte ranges via the model adapter.
      - Normalizes units (K, Pa, m/s, %, mm/h) and grid (-180..+179.5, +90..-90).
      - Quantizes to 8-bit PNG + JSON sidecar and writes atomically.
    Returns (frame_manifest_entry, downloaded_vars_count, skipped_vars_count, archive_fields_or_None).
    """
    valid_dt = cycle.run_time + timedelta(hours=forecast_hour)
    valid_iso = valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    existing_sidecars: dict[str, dict[str, Any]] = {}
    missing_vars: list[str] = []

    for var in WEATHER_VARIABLES:
        png_path, json_path = _file_paths(run_dir, var, forecast_hour)
        loaded = load_valid_sidecar(png_path, json_path)
        if loaded is not None:
            existing_sidecars[var] = loaded
        else:
            missing_vars.append(var)

    skipped_count = len(existing_sidecars)
    downloaded_count = 0
    archive_bundle: dict[str, np.ndarray] | None = None

    if missing_vars:
        canonical_keys: list[str] = []
        for var in missing_vars:
            if var == "wind":
                canonical_keys.extend(["u10", "v10"])
            elif var == "temp":
                canonical_keys.append("temp_k")
            elif var == "clouds":
                canonical_keys.append("clouds_pct")
            elif var == "precip":
                canonical_keys.append("precip_mm_h")
            elif var == "pressure":
                canonical_keys.append("pressure_pa")

        with requests.Session() as session:
            decoded = adapter.fetch_normalized_fields(
                session,
                cycle,
                forecast_hour,
                required_keys=canonical_keys,
                step_hours=step_hours,
                context=context,
            )

        for var in missing_vars:
            png_path, json_path = _file_paths(run_dir, var, forecast_hour)

            if var == "wind":
                u_grid = decoded["u10"]
                v_grid = decoded["v10"]
                rgb, wind_q = encode_wind_rgb_u8(u_grid, v_grid)
                img = wind_rgb_u8_to_png_image(rgb)
                sidecar = build_sidecar_metadata(
                    model=adapter.model_id,
                    variable="wind",
                    unit=VARIABLE_UNITS["wind"],
                    run_iso=cycle.run_iso,
                    valid_iso=valid_iso,
                    forecast_hour=forecast_hour,
                    quant=wind_q,
                )
            else:
                if var == "temp":
                    # Adapter returns Kelvin; display shader & sidecars use °C
                    grid = decoded["temp_k"] - np.float32(273.15)
                elif var == "pressure":
                    # Adapter returns Pa; display shader & sidecars use hPa
                    grid = decoded["pressure_pa"] / np.float32(100.0)
                elif var == "clouds":
                    grid = decoded["clouds_pct"]
                elif var == "precip":
                    grid = decoded["precip_mm_h"]
                else:
                    raise KeyError(var)

                fixed_min = 0.0 if var in ("clouds", "precip") else None
                fixed_max = 100.0 if var == "clouds" else None
                u8, scalar_q = encode_scalar_u8(grid, fixed_min=fixed_min, fixed_max=fixed_max)
                img = scalar_u8_to_png_image(u8)
                sidecar = build_sidecar_metadata(
                    model=adapter.model_id,
                    variable=var,
                    unit=VARIABLE_UNITS[var],
                    run_iso=cycle.run_iso,
                    valid_iso=valid_iso,
                    forecast_hour=forecast_hour,
                    quant=scalar_q,
                )

            atomic_write_png(png_path, img)
            atomic_write_json(json_path, sidecar)
            existing_sidecars[var] = sidecar
            downloaded_count += 1

        if (
            forecast_hour % 6 == 0
            and "temp_k" in decoded
            and "u10" in decoded
            and "v10" in decoded
            and "pressure_pa" in decoded
        ):
            archive_bundle = {
                "temp_k": decoded["temp_k"],
                "wind_speed_ms": np.hypot(decoded["u10"], decoded["v10"]).astype(np.float32),
                "pressure_pa": decoded["pressure_pa"],
            }

    frame_files = {
        var: _frame_file_entry(adapter.model_id, cycle.run_id, var, forecast_hour, existing_sidecars[var])
        for var in WEATHER_VARIABLES
    }

    frame_doc = {
        "forecastHour": forecast_hour,
        "validTime": valid_dt,
        "files": frame_files,
    }
    return frame_doc, downloaded_count, skipped_count, archive_bundle


def run_model_pipeline(
    config: PipelineConfig,
    model_id: str,
    *,
    skip_db: bool = False,
    skip_cyclones: bool = False,
    explicit_cycle: ModelCycle | None = None,
) -> dict[str, Any]:
    """Runs one model adapter end-to-end: download/regrid/quantize, archive, DB upsert, cyclone tracker."""
    started = time.perf_counter()
    canonical = normalize_model_id(model_id)
    adapter = create_model_adapter(canonical, config)
    step_hours = adapter.resolve_step_hours(config.step_hours)
    forecast_hours = adapter.forecast_hours(max_hour=config.max_hour, step_hours=step_hours)

    if explicit_cycle is not None:
        cycle = ModelCycle(
            run_time=explicit_cycle.run_time,
            model_id=canonical,
            source_base_url=explicit_cycle.source_base_url,
        )
    else:
        cycle = adapter.pick_latest_available_cycle(forecast_hours=forecast_hours)

    model_output_root = config.output_dir / canonical
    run_dir = model_output_root / cycle.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Running %s (%s) pipeline for %s %sZ: %d forecast hours (0..%dh step %dh)",
        adapter.display_name,
        canonical,
        cycle.date_str,
        cycle.cycle_str,
        len(forecast_hours),
        config.max_hour,
        step_hours,
    )

    context = RunFetchContext()
    frames_by_hour: dict[int, dict[str, Any]] = {}
    archive_fields: dict[int, dict[str, np.ndarray]] = {}
    total_downloaded = 0
    total_skipped = 0

    with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
        future_map = {
            pool.submit(
                process_forecast_hour,
                adapter=adapter,
                cycle=cycle,
                forecast_hour=fh,
                step_hours=step_hours,
                run_dir=run_dir,
                context=context,
            ): fh
            for fh in forecast_hours
        }

        for future in as_completed(future_map):
            fh = future_map[future]
            frame_doc, downloaded, skipped, arch_bundle = future.result()
            frames_by_hour[fh] = frame_doc
            total_downloaded += downloaded
            total_skipped += skipped
            if arch_bundle is not None:
                archive_fields[fh] = arch_bundle

    ordered_frames = [frames_by_hour[fh] for fh in forecast_hours]

    # Write 1-degree float16 compressed verification archive if not already present
    arch_path = archive_file_path(config.archive_dir, canonical, cycle.run_id)
    if not arch_path.is_file():
        expected_6h = [fh for fh in forecast_hours if fh % 6 == 0 and 0 <= fh <= 120]
        if len(archive_fields) == len(expected_6h) and archive_fields:
            save_archive_run(
                archive_dir=config.archive_dir,
                model_id=canonical,
                run_time=cycle.run_time,
                fields_by_lead=archive_fields,
            )
        else:
            # Reconstruct cleanly from on-disk PNGs/sidecars with zero network calls
            build_archive_from_run_dir(
                run_dir=run_dir,
                archive_dir=config.archive_dir,
                model_id=canonical,
                run_time=cycle.run_time,
                forecast_hours=expected_6h,
            )

    disk_manifest = {
        "runId": cycle.run_id,
        "runTime": cycle.run_iso,
        "model": canonical,
        "modelLabel": adapter.display_name,
        "modelKind": adapter.model_kind,
        "provider": adapter.provider,
        "cycle": f"{cycle.cycle_str}Z",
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
    atomic_write_json(run_dir / "manifest.json", disk_manifest)

    # Keep only the latest `keep_runs` display runs per model on disk
    pruned = prune_old_runs(
        model_output_root,
        keep_runs=config.keep_runs,
        keep_run_ids={cycle.run_id},
    )

    mongo_doc = {
        "runId": cycle.run_id,
        "runTime": cycle.run_time,
        "model": canonical,
        "modelLabel": adapter.display_name,
        "modelKind": adapter.model_kind,
        "provider": adapter.provider,
        "cycle": f"{cycle.cycle_str}Z",
        "status": "complete",
        "resolutionDeg": GRID_METADATA["resolutionDeg"],
        "grid": dict(GRID_METADATA),
        "variables": list(WEATHER_VARIABLES),
        "stepHours": step_hours,
        "frames": ordered_frames,
    }

    tracked_cyclones = 0
    if not skip_db:
        assert config.mongodb_uri is not None and config.mongodb_db is not None
        upsert_weather_run_manifest(
            mongodb_uri=config.mongodb_uri,
            mongodb_db=config.mongodb_db,
            manifest_doc=mongo_doc,
            keep_runs=config.keep_runs,
        )
        if not skip_cyclones:
            try:
                cyclone_docs = run_cyclone_tracker_for_model(
                    adapter=adapter,
                    cycle=cycle,
                    mongodb_uri=config.mongodb_uri,
                    mongodb_db=config.mongodb_db,
                    max_hour=config.max_hour,
                    context=context,
                )
                tracked_cyclones = len(cyclone_docs)
            except Exception as exc:
                logger.warning("Cyclone tracker error for %s %s: %s", canonical, cycle.run_id, exc)

    size_bytes = compute_directory_size_bytes(run_dir)
    elapsed = time.perf_counter() - started

    summary = {
        "model": canonical,
        "modelLabel": adapter.display_name,
        "modelKind": adapter.model_kind,
        "runId": cycle.run_id,
        "runTime": cycle.run_iso,
        "stepHours": step_hours,
        "frames": len(ordered_frames),
        "variablesDownloaded": total_downloaded,
        "variablesSkipped": total_skipped,
        "prunedRuns": pruned,
        "trackedCyclones": tracked_cyclones,
        "runSizeBytes": size_bytes,
        "runSizeMB": round(size_bytes / (1024 * 1024), 2),
        "elapsedSec": round(elapsed, 2),
    }
    logger.info(
        "%s pipeline complete: run=%s frames=%d downloaded=%d skipped=%d size=%.2f MB cyclones=%d elapsed=%.1fs",
        canonical.upper(),
        summary["runId"],
        summary["frames"],
        summary["variablesDownloaded"],
        summary["variablesSkipped"],
        summary["runSizeMB"],
        summary["trackedCyclones"],
        summary["elapsedSec"],
    )
    return summary


def backfill_archive_cycles(
    config: PipelineConfig,
    *,
    num_past_cycles: int,
    step_hours_between_cycles: int = 12,
    lead_max_hour: int = 72,
    models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Populates `/pipeline/archive/<model>/<runISO>.npz` for `num_past_cycles` recent
    synoptic cycles (fetching only T2m, 10u, 10v, MSLP at 6h leads) so verification
    has real multi-lead observable runs on day one without touching display PNGs.
    Idempotent: skips any cycle whose .npz archive already exists.
    """
    if num_past_cycles <= 0:
        return {"archived": 0, "skipped": 0}

    target_models = tuple(normalize_model_id(m) for m in (models or config.models))
    now_utc = datetime.now(timezone.utc)
    floored_hour = (now_utc.hour // 6) * 6
    anchor = now_utc.replace(hour=floored_hour, minute=0, second=0, microsecond=0) - timedelta(hours=6)

    lead_hours = list(range(0, lead_max_hour + 1, 6))
    archived = 0
    skipped = 0

    for model_id in target_models:
        adapter = create_model_adapter(model_id, config)
        for i in range(1, num_past_cycles + 1):
            cycle_dt = anchor - timedelta(hours=step_hours_between_cycles * i)
            cycle = ModelCycle(run_time=cycle_dt, model_id=model_id)
            target_npz = archive_file_path(config.archive_dir, model_id, cycle.run_id)
            if target_npz.is_file():
                skipped += 1
                continue

            logger.info("Backfilling 1° verification archive: %s %s (leads 0..%dh)", model_id, cycle.run_id, lead_max_hour)
            context = RunFetchContext()
            fields_by_lead: dict[int, dict[str, np.ndarray]] = {}

            def _fetch_one(lh: int) -> tuple[int, dict[str, np.ndarray]]:
                with requests.Session() as sess:
                    dec = adapter.fetch_normalized_fields(
                        sess,
                        cycle,
                        lh,
                        required_keys=["temp_k", "u10", "v10", "pressure_pa"],
                        step_hours=6,
                        context=context,
                    )
                    return lh, {
                        "temp_k": dec["temp_k"],
                        "wind_speed_ms": np.hypot(dec["u10"], dec["v10"]).astype(np.float32),
                        "pressure_pa": dec["pressure_pa"],
                    }

            try:
                with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
                    futs = [pool.submit(_fetch_one, lh) for lh in lead_hours]
                    for fut in as_completed(futs):
                        lh, bundle = fut.result()
                        fields_by_lead[lh] = bundle
                if fields_by_lead:
                    save_archive_run(
                        archive_dir=config.archive_dir,
                        model_id=model_id,
                        run_time=cycle_dt,
                        fields_by_lead=fields_by_lead,
                    )
                    archived += 1
            except Exception as exc:
                logger.warning("Backfill skipped for %s %s: %s", model_id, cycle.run_id, exc)

    return {"archived": archived, "skipped": skipped}


def run_pipeline(
    config: PipelineConfig,
    *,
    skip_db: bool = False,
    skip_verify: bool = False,
    skip_cyclones: bool = False,
    explicit_cycle: ModelCycle | None = None,
    models: Sequence[str] | None = None,
    backfill_cycles: int = 0,
) -> dict[str, Any]:
    """
    Fault-isolated multi-model orchestrator:
      1. Migrates legacy GFS folder layout if present.
      2. Runs every configured model (gfs, ifs, aifs); one failing never blocks others.
      3. Optionally backfills recent 1° verification archives.
      4. Prunes verification archive (>45 days) and runs forecast + cyclone verification.
    """
    started = time.perf_counter()
    migrated = migrate_legacy_gfs_layout(config.output_dir)

    target_models = tuple(normalize_model_id(m) for m in (models or config.models))
    # Always run post-GFS ML models AFTER gfs so they read the freshly written GFS run on disk
    post_gfs_models = ("gfs_ml", "gfs_ml2")
    ordered_models = [m for m in target_models if m not in post_gfs_models]
    for pm in post_gfs_models:
        if pm in target_models:
            ordered_models.append(pm)

    results: dict[str, Any] = {}
    errors: dict[str, Any] = {}

    for model_id in ordered_models:
        try:
            if model_id == "gfs_ml":
                gfs_res = results.get("gfs")
                results[model_id] = run_gfs_ml_pipeline(
                    config,
                    gfs_run_id=gfs_res["runId"] if isinstance(gfs_res, dict) else None,
                    skip_db=skip_db,
                )
            elif model_id == "gfs_ml2":
                gfs_res = results.get("gfs")
                results[model_id] = run_gfs_ml2_pipeline(
                    config,
                    gfs_run_id=gfs_res["runId"] if isinstance(gfs_res, dict) else None,
                    skip_db=skip_db,
                )
            else:
                results[model_id] = run_model_pipeline(
                    config,
                    model_id,
                    skip_db=skip_db,
                    skip_cyclones=skip_cyclones,
                    explicit_cycle=explicit_cycle,
                )
        except Exception as exc:
            logger.exception("Model pipeline %s failed (continuing other models): %s", model_id, exc)
            errors[model_id] = str(exc)

    backfill_summary = None
    if backfill_cycles > 0:
        backfill_summary = backfill_archive_cycles(
            config,
            num_past_cycles=backfill_cycles,
            models=target_models,
        )

    archive_info = prune_old_archives(config.archive_dir, keep_days=config.archive_keep_days)

    verification_summary = None
    cyclone_ver_summary = None
    if not skip_verify:
        try:
            verification_summary = run_verification(
                archive_dir=config.archive_dir,
                mongodb_uri=config.mongodb_uri,
                mongodb_db=config.mongodb_db,
                skip_db=skip_db,
                archive_keep_days=config.archive_keep_days,
                models=ALL_MODEL_IDS,
            )
        except Exception as exc:
            logger.exception("Forecast verification failed: %s", exc)
            errors["verify"] = str(exc)

        if not skip_db and not skip_cyclones and config.mongodb_uri and config.mongodb_db:
            try:
                cyclone_ver_summary = run_cyclone_verification(
                    mongodb_uri=config.mongodb_uri,
                    mongodb_db=config.mongodb_db,
                )
            except Exception as exc:
                logger.warning("Cyclone verification failed: %s", exc)

    elapsed = round(time.perf_counter() - started, 2)
    summary = {
        "migratedLegacyRuns": migrated,
        "models": results,
        "errors": errors,
        "backfill": backfill_summary,
        "archive": archive_info,
        "verification": verification_summary,
        "cycloneVerification": cyclone_ver_summary,
        "elapsedSec": elapsed,
    }
    logger.info(
        "Multi-model pipeline finished in %.1fs: succeeded=%s failed=%s archive=%.2f MB (%d files)",
        elapsed,
        list(results.keys()),
        list(errors.keys()),
        archive_info["totalMB"],
        archive_info["fileCount"],
    )
    return summary


def _parse_cycle_arg(raw: str) -> ModelCycle:
    dt = datetime.strptime(raw.strip(), "%Y%m%d%H").replace(tzinfo=timezone.utc)
    if dt.hour not in (0, 6, 12, 18):
        raise argparse.ArgumentTypeError("Cycle hour must be 00, 06, 12, or 18 UTC (YYYYMMDDHH)")
    return ModelCycle(run_time=dt)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    parser = argparse.ArgumentParser(
        prog="python -m pipeline.run",
        description="Multi-model global forecast pipeline (NOAA GFS, ECMWF IFS, ECMWF AIFS), archive, cyclone tracker, and verification.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated models to run (default: gfs,ifs,aifs)",
    )
    parser.add_argument("--step-hours", type=int, choices=[3, 6], default=None, help="GFS forecast hour step (3 or 6; ECMWF always 6)")
    parser.add_argument("--max-hour", type=int, default=None, help="Final forecast hour (default: 120)")
    parser.add_argument("--keep-runs", type=int, default=None, help="Latest display runs to keep per model (default: 2)")
    parser.add_argument("--max-workers", type=int, default=None, help="Concurrent download workers (default: 6)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: server/public/weather)")
    parser.add_argument("--archive-dir", type=Path, default=None, help="Verification archive directory (default: pipeline/archive)")
    parser.add_argument("--cycle", type=_parse_cycle_arg, default=None, help="Explicit UTC cycle YYYYMMDDHH (optional)")
    parser.add_argument(
        "--backfill-archive-cycles",
        type=int,
        default=0,
        help="Optional number of recent past 12h synoptic cycles to archive at 1° for day-1 verification",
    )
    parser.add_argument("--skip-db", action="store_true", help="Skip MongoDB manifest upsert and DB verification")
    parser.add_argument("--skip-verify", action="store_true", help="Skip automatic verification step")
    parser.add_argument("--skip-cyclones", action="store_true", help="Skip 0.25° cyclone vortex tracking")

    args = parser.parse_args(argv)
    model_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None

    config = load_pipeline_config(
        output_dir=args.output_dir,
        archive_dir=args.archive_dir,
        step_hours=args.step_hours,
        max_hour=args.max_hour,
        keep_runs=args.keep_runs,
        max_workers=args.max_workers,
        models=model_list,
        require_db=not args.skip_db,
    )

    summary = run_pipeline(
        config,
        skip_db=args.skip_db,
        skip_verify=args.skip_verify,
        skip_cyclones=args.skip_cyclones,
        explicit_cycle=args.cycle,
        models=config.models,
        backfill_cycles=args.backfill_archive_cycles,
    )

    # Exit non-zero only if ALL requested models failed
    if not summary["models"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
