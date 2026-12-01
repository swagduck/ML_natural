from __future__ import annotations

import json
import logging
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection

from .config import ALL_MODEL_IDS, mask_mongo_uri, normalize_model_id

logger = logging.getLogger(__name__)

WEATHER_RUNS_COLLECTION = "weather_runs"
_RUN_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z$")


def atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Writes bytes to a temp file in the target directory then atomically renames."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_png(target: Path, image: Image.Image) -> None:
    """Saves an 8-bit PNG atomically via temp file + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}.png")
    try:
        image.save(tmp_path, format="PNG", optimize=True, compress_level=6)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(target: Path, data: dict[str, Any]) -> None:
    encoded = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(target, encoded)


def load_valid_sidecar(png_path: Path, json_path: Path) -> dict[str, Any] | None:
    """Returns parsed JSON sidecar if both PNG and JSON exist and appear intact."""
    if not (png_path.is_file() and json_path.is_file()):
        return None
    if png_path.stat().st_size == 0 or json_path.stat().st_size == 0:
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            parsed = json.load(handle)
        if not isinstance(parsed, dict) or "quantization" not in parsed:
            return None
        return parsed
    except (OSError, json.JSONDecodeError):
        return None


def migrate_legacy_gfs_layout(output_root: Path) -> list[str]:
    """
    Migrates legacy Milestone 3 directories `/weather/<runISO>/` into the
    multi-model layout `/weather/gfs/<runISO>/` idempotently without losing files.
    """
    if not output_root.exists():
        return []

    migrated: list[str] = []
    gfs_root = output_root / "gfs"

    for entry in sorted(output_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name in ALL_MODEL_IDS or not _RUN_DIR_RE.match(entry.name):
            continue

        target = gfs_root / entry.name
        gfs_root.mkdir(parents=True, exist_ok=True)

        if target.exists():
            # Target already migrated; remove leftover legacy copy safely
            shutil.rmtree(entry, ignore_errors=True)
        else:
            shutil.move(str(entry), str(target))

        # Rewrite manifest.json texture/meta URLs inside the migrated folder
        manifest_path = target / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["model"] = "gfs"
                manifest["modelLabel"] = "NOAA GFS"
                manifest["modelKind"] = "physics"
                for frame in manifest.get("frames", []):
                    for fmeta in frame.get("files", {}).values():
                        for k in ("texture", "meta"):
                            val = fmeta.get(k)
                            if isinstance(val, str) and val.startswith(f"/weather/{entry.name}/"):
                                fmeta[k] = val.replace(f"/weather/{entry.name}/", f"/weather/gfs/{entry.name}/", 1)
                atomic_write_json(manifest_path, manifest)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Could not rewrite migrated manifest %s: %s", manifest_path, exc)

        migrated.append(entry.name)
        logger.info("Migrated legacy GFS folder %s -> gfs/%s", entry.name, entry.name)

    return migrated


def prune_old_runs(
    output_root: Path,
    *,
    keep_runs: int = 2,
    keep_run_ids: set[str] | None = None,
) -> list[str]:
    """
    Keeps only the latest `keep_runs` run directories inside `output_root`
    (which can be `/weather/<model>` or any run parent directory).
    """
    if not output_root.exists():
        return []

    run_dirs = sorted(
        [
            d
            for d in output_root.iterdir()
            if d.is_dir() and not d.name.startswith(".") and d.name not in ALL_MODEL_IDS
        ],
        key=lambda p: p.name,
        reverse=True,
    )

    protected = set(keep_run_ids or ())
    kept = 0
    deleted: list[str] = []

    for directory in run_dirs:
        if directory.name in protected:
            kept += 1
            continue
        if kept < keep_runs:
            kept += 1
            continue
        shutil.rmtree(directory, ignore_errors=True)
        deleted.append(directory.name)
        logger.info("Pruned old weather run directory: %s", directory)

    return deleted


def ensure_weather_runs_schema_and_indexes(coll: Collection[dict[str, Any]]) -> None:
    """
    Migrates legacy weather_runs docs (missing model or model='GFS') to canonical
    lowercase model='gfs' + `/weather/gfs/<runId>/` paths, drops the old single-field
    unique index on `runTime`, and ensures the compound unique index `(model, runTime)`.
    """
    existing_indexes = coll.index_information()
    if "idx_weather_runTime_unique" in existing_indexes:
        try:
            coll.drop_index("idx_weather_runTime_unique")
            logger.info("Dropped legacy unique index idx_weather_runTime_unique on weather_runs")
        except Exception as exc:
            logger.warning("Could not drop legacy idx_weather_runTime_unique: %s", exc)

    # Migrate legacy docs in place
    for doc in coll.find(
        {"$or": [{"model": {"$exists": False}}, {"model": {"$in": ["GFS", "IFS", "AIFS", "ecmwf_ifs", "ecmwf_aifs"]}}]}
    ):
        raw_model = doc.get("model") or "gfs"
        try:
            canonical = normalize_model_id(str(raw_model))
        except ValueError:
            canonical = "gfs"

        run_id = str(doc.get("runId") or "")
        frames = doc.get("frames") or []
        updated_frames = []
        for frame in frames:
            files = frame.get("files") or {}
            new_files = {}
            for var, fmeta in files.items():
                fm_copy = dict(fmeta)
                if run_id:
                    for key in ("texture", "meta"):
                        val = fm_copy.get(key)
                        if isinstance(val, str) and val.startswith(f"/weather/{run_id}/"):
                            fm_copy[key] = val.replace(
                                f"/weather/{run_id}/",
                                f"/weather/{canonical}/{run_id}/",
                                1,
                            )
                new_files[var] = fm_copy
            frame_copy = dict(frame)
            frame_copy["files"] = new_files
            updated_frames.append(frame_copy)

        coll.update_one(
            {"_id": doc["_id"]},
            {
                "$set": {
                    "model": canonical,
                    "frames": updated_frames,
                }
            },
        )

    coll.create_index(
        [("model", ASCENDING), ("runTime", DESCENDING)],
        unique=True,
        name="idx_weather_model_runTime_unique",
    )
    coll.create_index(
        [("model", ASCENDING), ("status", ASCENDING), ("runTime", DESCENDING)],
        name="idx_weather_model_status_runTime",
    )


def upsert_weather_run_manifest(
    *,
    mongodb_uri: str,
    mongodb_db: str,
    manifest_doc: dict[str, Any],
    keep_runs: int = 2,
) -> None:
    """
    Upserts the completed weather run document into MongoDB `weather_runs`
    keyed by `(model, runTime)`, and prunes older DB records beyond `keep_runs`
    for that model. Never prints or logs the raw MongoDB URI.
    """
    model_id = normalize_model_id(str(manifest_doc.get("model", "gfs")))
    manifest_doc = dict(manifest_doc)
    manifest_doc["model"] = model_id

    logger.info(
        "Upserting weather run model=%s run=%s into MongoDB (%s / db=%s)",
        model_id,
        manifest_doc["runId"],
        mask_mongo_uri(mongodb_uri),
        mongodb_db,
    )

    client: MongoClient[dict[str, Any]] = MongoClient(mongodb_uri, serverSelectionTimeoutMS=15_000)
    try:
        db = client[mongodb_db]
        coll = db[WEATHER_RUNS_COLLECTION]
        ensure_weather_runs_schema_and_indexes(coll)

        now_utc = datetime.now(timezone.utc)
        doc_to_set = {k: v for k, v in manifest_doc.items() if k != "createdAt"}

        coll.update_one(
            {"model": model_id, "runTime": manifest_doc["runTime"]},
            {
                "$set": doc_to_set,
                "$setOnInsert": {"createdAt": now_utc},
            },
            upsert=True,
        )

        # Keep only the latest `keep_runs` complete records per model in MongoDB
        recent_ids = [
            row["_id"]
            for row in coll.find({"model": model_id, "status": "complete"}, {"_id": 1})
            .sort("runTime", DESCENDING)
            .limit(keep_runs)
        ]
        if recent_ids:
            coll.delete_many(
                {"model": model_id, "status": "complete", "_id": {"$nin": recent_ids}}
            )
    finally:
        client.close()


def compute_directory_size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
