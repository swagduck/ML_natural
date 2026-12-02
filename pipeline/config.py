from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "server" / "public" / "weather"
DEFAULT_ARCHIVE_DIR = REPO_ROOT / "pipeline" / "archive"
DEFAULT_GFS_BUCKET_BASE_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
DEFAULT_ECMWF_GCS_BASE_URL = "https://storage.googleapis.com/ecmwf-open-data"
DEFAULT_ECMWF_PORTAL_BASE_URL = "https://data.ecmwf.int/forecasts"
DEFAULT_ECMWF_AWS_BASE_URL = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
DEFAULT_IBTRACS_ACTIVE_URL = (
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/csv/ibtracs.ACTIVE.list.v04r01.csv"
)
DEFAULT_IBTRACS_RECENT_URL = (
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/csv/ibtracs.last3years.list.v04r01.csv"
)

ALL_MODEL_IDS = ("gfs", "ifs", "aifs", "gfs_ml", "gfs_ml2")

_PASSWORD_PLACEHOLDER_RE = re.compile(
    r"<db_password>|%3cdb_password%3e|<user>|%3cuser%3e|<cluster>|%3ccluster%3e",
    re.IGNORECASE,
)
_MONGO_URI_CREDS_RE = re.compile(r"(mongodb(?:\+srv)?://[^:/?#\s]+):([^/?#\s]*)@", re.IGNORECASE)


def mask_mongo_uri(uri: str) -> str:
    """Masks any credentials in a MongoDB connection URI before logging."""
    return _MONGO_URI_CREDS_RE.sub(r"\1:***@", uri)


def load_env_files() -> None:
    """Loads server/.env then root .env without overwriting existing env vars."""
    for env_path in (REPO_ROOT / "server" / ".env", REPO_ROOT / ".env"):
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)


def normalize_model_id(raw: str) -> str:
    val = raw.strip().lower()
    if val in ("gfs", "noaa_gfs", "noaa-gfs"):
        return "gfs"
    if val in ("ifs", "ecmwf_ifs", "ecmwf-ifs"):
        return "ifs"
    if val in ("aifs", "ecmwf_aifs", "ecmwf-aifs", "aifs-single", "aifs_single"):
        return "aifs"
    if val in ("gfs_ml", "gfs-ml", "gfsml"):
        return "gfs_ml"
    if val in ("gfs_ml2", "gfs-ml2", "gfsml2", "gfs_ml_v2", "gfs-ml-v2"):
        return "gfs_ml2"
    raise ValueError(f"Unsupported weather model: {raw!r}. Expected one of: gfs, ifs, aifs, gfs_ml, gfs_ml2")


@dataclass(frozen=True)
class PipelineConfig:
    gfs_base_url: str
    ecmwf_gcs_base_url: str
    ecmwf_aws_base_url: str
    ecmwf_portal_base_url: str
    output_dir: Path
    archive_dir: Path
    step_hours: int
    max_hour: int
    keep_runs: int
    archive_keep_days: int
    max_workers: int
    models: tuple[str, ...]
    mongodb_uri: str | None
    mongodb_db: str | None


def load_pipeline_config(
    *,
    output_dir: Path | None = None,
    archive_dir: Path | None = None,
    step_hours: int | None = None,
    max_hour: int | None = None,
    keep_runs: int | None = None,
    archive_keep_days: int | None = None,
    max_workers: int | None = None,
    models: tuple[str, ...] | list[str] | None = None,
    require_db: bool = True,
) -> PipelineConfig:
    load_env_files()

    resolved_step = step_hours if step_hours is not None else int(os.getenv("WEATHER_STEP_HOURS", "3"))
    if resolved_step not in (3, 6):
        raise ValueError(f"step_hours must be 3 or 6, got {resolved_step}")

    resolved_max_hour = max_hour if max_hour is not None else int(os.getenv("WEATHER_MAX_HOUR", "120"))
    if resolved_max_hour < 0 or resolved_max_hour > 384 or resolved_max_hour % resolved_step != 0:
        raise ValueError(
            f"max_hour ({resolved_max_hour}) must be between 0 and 384 and divisible by step_hours ({resolved_step})"
        )

    resolved_keep = keep_runs if keep_runs is not None else int(os.getenv("WEATHER_KEEP_RUNS", "2"))
    resolved_archive_days = (
        archive_keep_days
        if archive_keep_days is not None
        else int(os.getenv("WEATHER_ARCHIVE_KEEP_DAYS", "45"))
    )
    resolved_workers = max_workers if max_workers is not None else int(os.getenv("WEATHER_MAX_WORKERS", "6"))
    resolved_output = output_dir if output_dir is not None else Path(
        os.getenv("WEATHER_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR))
    )
    resolved_archive = archive_dir if archive_dir is not None else Path(
        os.getenv("WEATHER_ARCHIVE_DIR", str(DEFAULT_ARCHIVE_DIR))
    )

    if models is not None:
        resolved_models = tuple(dict.fromkeys(normalize_model_id(m) for m in models))
    else:
        env_models = os.getenv("WEATHER_MODELS", "")
        if env_models.strip():
            resolved_models = tuple(
                dict.fromkeys(normalize_model_id(m) for m in env_models.split(",") if m.strip())
            )
        else:
            resolved_models = ALL_MODEL_IDS

    mongodb_uri = (os.getenv("MONGODB_URI") or "").strip() or None
    mongodb_db = (os.getenv("MONGODB_DB") or "").strip() or None

    if require_db:
        if not mongodb_uri:
            raise ValueError(
                "Missing MONGODB_URI. Configure server/.env (see server/.env.example) or pass --skip-db."
            )
        if _PASSWORD_PLACEHOLDER_RE.search(mongodb_uri):
            raise ValueError(
                'MONGODB_URI still contains "<db_password>". Replace the placeholder in server/.env or pass --skip-db.'
            )
        if not mongodb_db:
            raise ValueError(
                "Missing MONGODB_DB. Configure server/.env (e.g., MONGODB_DB=disaster_globe) or pass --skip-db."
            )

    return PipelineConfig(
        gfs_base_url=os.getenv("GFS_BUCKET_BASE_URL", DEFAULT_GFS_BUCKET_BASE_URL).rstrip("/"),
        ecmwf_gcs_base_url=os.getenv("ECMWF_GCS_BASE_URL", DEFAULT_ECMWF_GCS_BASE_URL).rstrip("/"),
        ecmwf_aws_base_url=os.getenv("ECMWF_AWS_BASE_URL", DEFAULT_ECMWF_AWS_BASE_URL).rstrip("/"),
        ecmwf_portal_base_url=os.getenv("ECMWF_PORTAL_BASE_URL", DEFAULT_ECMWF_PORTAL_BASE_URL).rstrip("/"),
        output_dir=resolved_output,
        archive_dir=resolved_archive,
        step_hours=resolved_step,
        max_hour=resolved_max_hour,
        keep_runs=max(1, resolved_keep),
        archive_keep_days=max(1, resolved_archive_days),
        max_workers=max(1, resolved_workers),
        models=resolved_models,
        mongodb_uri=mongodb_uri,
        mongodb_db=mongodb_db,
    )
