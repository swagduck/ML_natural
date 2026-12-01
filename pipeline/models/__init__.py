from __future__ import annotations

from ..config import PipelineConfig, normalize_model_id
from .base import ModelAdapter, ModelCycle, RunFetchContext
from .ecmwf_aifs import EcmwfAifsAdapter
from .ecmwf_ifs import EcmwfIfsAdapter
from .gfs import GfsModelAdapter


def create_model_adapter(model_id: str, config: PipelineConfig | None = None) -> ModelAdapter:
    canonical = normalize_model_id(model_id)
    if canonical == "gfs":
        return GfsModelAdapter(
            base_url=config.gfs_base_url if config is not None else "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
        )
    if canonical == "ifs":
        return EcmwfIfsAdapter(
            aws_base_url=config.ecmwf_aws_base_url if config is not None else "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
            portal_base_url=config.ecmwf_portal_base_url if config is not None else "https://data.ecmwf.int/forecasts",
            gcs_base_url=config.ecmwf_gcs_base_url if config is not None else "https://storage.googleapis.com/ecmwf-open-data",
        )
    if canonical == "aifs":
        return EcmwfAifsAdapter(
            aws_base_url=config.ecmwf_aws_base_url if config is not None else "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
            portal_base_url=config.ecmwf_portal_base_url if config is not None else "https://data.ecmwf.int/forecasts",
            gcs_base_url=config.ecmwf_gcs_base_url if config is not None else "https://storage.googleapis.com/ecmwf-open-data",
        )
    raise ValueError(f"Unknown model adapter: {model_id}")


__all__ = [
    "ModelAdapter",
    "ModelCycle",
    "RunFetchContext",
    "GfsModelAdapter",
    "EcmwfIfsAdapter",
    "EcmwfAifsAdapter",
    "create_model_adapter",
]
