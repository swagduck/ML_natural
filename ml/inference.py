from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    FEATHER_WIDTH_DEG,
    GLOBAL_COL_END,
    GLOBAL_COL_START,
    GLOBAL_ROW_END,
    GLOBAL_ROW_START,
    ML_ARTIFACTS_DIR,
    ML_MODELS_DIR,
    STATIC_FIELDS_PATH,
    WIND_STORM_GUARD_HIGH_MS,
    WIND_STORM_GUARD_LOW_MS,
    box_lats_deg,
    box_lons_deg,
)
from .dataset_io import load_static_fields
from .features import (
    blend_regional_correction_into_global,
    build_feature_cube,
    build_feature_matrix_from_cube,
    diurnal_validity_weight,
    lead_coverage_weight,
    scale_wind_uv_to_corrected_speed,
    wind_storm_guard_weight,
)

logger = logging.getLogger("ml.inference")


class ModelWeightsUnavailableError(FileNotFoundError):
    """Raised when production GFS-ML model weights or required runtime deps are missing."""


def resolve_production_model_paths(
    artifacts_dir: Path | None = None,
    static_path: Path | None = None,
) -> tuple[Path, Path]:
    """
    Resolves the production ML artifacts directory and static fields file:
      1. If caller passes explicit paths, honor them directly (no hidden fallback).
      2. Otherwise prefer locally trained `ml/artifacts/` + `ml/data/static_fields.npz`,
         falling back cleanly to the committed release bundle under `ml/models/`.
    """
    if artifacts_dir is not None:
        resolved_dir = artifacts_dir
    elif (ML_ARTIFACTS_DIR / "evaluation_report.json").is_file():
        resolved_dir = ML_ARTIFACTS_DIR
    elif (ML_MODELS_DIR / "evaluation_report.json").is_file():
        resolved_dir = ML_MODELS_DIR
    else:
        resolved_dir = ML_ARTIFACTS_DIR

    if static_path is not None:
        resolved_static = static_path
    elif STATIC_FIELDS_PATH.is_file():
        resolved_static = STATIC_FIELDS_PATH
    elif (ML_MODELS_DIR / "static_fields.npz").is_file():
        resolved_static = ML_MODELS_DIR / "static_fields.npz"
    else:
        resolved_static = STATIC_FIELDS_PATH

    return resolved_dir, resolved_static


class ProductionBiasCorrector:
    """
    Production inference wrapper applying the gate-approved ML bias-correction model
    (committed 3-level Residual U-Net CNN on CPU, or LightGBM if selected by the gate) to
    global 0.5° GFS temperature (K) and 10m wind (u10, v10 m/s) inside 0-30N, 90-130E,
    with a smooth 5-degree raised-cosine feather to unmodified GFS at the box edges.
    """

    def __init__(
        self,
        *,
        artifacts_dir: Path | None = None,
        static_path: Path | None = None,
        feather_deg: float = FEATHER_WIDTH_DEG,
    ) -> None:
        resolved_dir, resolved_static = resolve_production_model_paths(artifacts_dir, static_path)
        self.artifacts_dir = resolved_dir
        self.static_path = resolved_static
        self.feather_deg = float(feather_deg)
        eval_path = resolved_dir / "evaluation_report.json"
        if not eval_path.is_file():
            raise ModelWeightsUnavailableError(
                f"Evaluation report not found at {eval_path} (or {ML_MODELS_DIR / 'evaluation_report.json'}); "
                "run `python -m ml.evaluate` or restore ml/models/."
            )
        if not resolved_static.is_file():
            raise ModelWeightsUnavailableError(
                f"Static elevation/land-sea mask file not found at {resolved_static}; "
                "run `python -m ml.build_dataset` or restore ml/models/static_fields.npz."
            )

        self.eval_report: dict[str, Any] = json.loads(eval_path.read_text(encoding="utf-8"))
        gate = self.eval_report.get("gate", {})
        if not gate.get("passed"):
            raise RuntimeError(f"ML gate did not pass ({gate.get('rationale')}); refusing to serve gfs_ml")

        self.model_kind: str = str(gate["selectedProductionModel"])
        self.corrected_vars: set[str] = set(gate.get("correctedVariables", []))
        self.elev, self.lsm = load_static_fields(resolved_static)
        self.lat2d = np.broadcast_to(box_lats_deg()[:, None], (BOX_HEIGHT, BOX_WIDTH))
        self.lon2d = np.broadcast_to(box_lons_deg()[None, :], (BOX_HEIGHT, BOX_WIDTH))

        self.lgb_t2m: Any = None
        self.lgb_wind: Any = None
        self.cnn_net = None
        self.cnn_mean: np.ndarray | None = None
        self.cnn_std: np.ndarray | None = None
        self._infer_lock = threading.Lock()

        if self.model_kind == "lightgbm":
            try:
                import lightgbm as lgb
            except ImportError as exc:
                raise ModelWeightsUnavailableError(
                    "LightGBM is not installed (`pip install -r requirements-ml.txt`)."
                ) from exc
            if "t2m" in self.corrected_vars:
                t2m_path = resolved_dir / "lgbm_t2m.txt"
                if not t2m_path.is_file():
                    raise ModelWeightsUnavailableError(f"Missing LightGBM t2m weights at {t2m_path}")
                self.lgb_t2m = lgb.Booster(model_file=str(t2m_path))
            if "wind" in self.corrected_vars:
                wind_path = resolved_dir / "lgbm_wind.txt"
                if not wind_path.is_file():
                    raise ModelWeightsUnavailableError(f"Missing LightGBM wind weights at {wind_path}")
                self.lgb_wind = lgb.Booster(model_file=str(wind_path))
        elif self.model_kind == "cnn":
            weights_path = resolved_dir / "cnn_seasia.pt"
            if not weights_path.is_file():
                raise ModelWeightsUnavailableError(
                    f"Missing CNN weights at {weights_path}. Restore ml/models/cnn_seasia.pt or run `npm run ml:train`."
                )
            try:
                import torch
                from .train_cnn import BiasCorrectionUNet
            except ImportError as exc:
                raise ModelWeightsUnavailableError(
                    "PyTorch is not installed; install CPU PyTorch (see requirements-ml.txt) to enable GFS-ML."
                ) from exc

            ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
            net = BiasCorrectionUNet(in_channels=int(ckpt["in_channels"]), base_ch=int(ckpt["base_ch"]), out_channels=2)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.cnn_net = net
            raw_mean = ckpt["ch_mean"]
            raw_std = ckpt["ch_std"]
            self.cnn_mean = (
                raw_mean.detach().cpu().numpy().astype(np.float32)
                if isinstance(raw_mean, torch.Tensor)
                else np.asarray(raw_mean, dtype=np.float32)
            )
            self.cnn_std = (
                raw_std.detach().cpu().numpy().astype(np.float32)
                if isinstance(raw_std, torch.Tensor)
                else np.asarray(raw_std, dtype=np.float32)
            )
        else:
            raise ValueError(f"Unsupported selected production model: {self.model_kind!r}")

    def apply_to_global_gfs(
        self,
        *,
        temp_k: np.ndarray,
        u10: np.ndarray,
        v10: np.ndarray,
        pressure_pa: np.ndarray,
        lead_hour: int,
        valid_time_utc: datetime,
        wind_guard_low_ms: float | None = WIND_STORM_GUARD_LOW_MS,
        wind_guard_high_ms: float | None = WIND_STORM_GUARD_HIGH_MS,
        enforce_validated_hours: bool = True,
    ) -> dict[str, np.ndarray]:
        """
        Applies regional ML bias correction with 5° raised-cosine edge feathering,
        optional smooth high-wind storm guard w(GFS wind speed), and smooth diurnal
        validity weighting (1.0 at validated 00Z/12Z valid hours, tapering smoothly to
        0.0 at unvalidated 06Z/18Z diurnal hours).
        - For lead 0h (analysis), unvalidated 06Z/18Z valid hours, or variables that
          did not pass the gate, keeps unmodified GFS.
        - Temperature correction is unaffected by the wind storm guard.
        - Outside 0-30N, 90-130E, output is bit-for-bit identical to global GFS.
        """
        t_k = np.asarray(temp_k, dtype=np.float32)
        u = np.asarray(u10, dtype=np.float32)
        v = np.asarray(v10, dtype=np.float32)
        p_pa = np.asarray(pressure_pa, dtype=np.float32)

        lead_w = lead_coverage_weight(lead_hour)
        diurnal_w = diurnal_validity_weight(valid_time_utc) if enforce_validated_hours else 1.0
        temporal_w = lead_w * diurnal_w

        if temporal_w <= 0.0 or not self.corrected_vars:
            return {"temp_k": t_k.copy(), "u10": u.copy(), "v10": v.copy()}

        # Extract regional 61x81 inputs
        rs = slice(GLOBAL_ROW_START, GLOBAL_ROW_END)
        cs = slice(GLOBAL_COL_START, GLOBAL_COL_END)
        box_t2m_c = t_k[rs, cs] - np.float32(273.15)
        box_u = u[rs, cs]
        box_v = v[rs, cs]
        box_mslp_hpa = p_pa[rs, cs] / np.float32(100.0)

        # Clamp lead_hour to trained range [12, 120] so e.g. f003/f006/f009 extrapolate gently
        clamped_lh = max(12, min(120, int(lead_hour)))

        cube = build_feature_cube(
            gfs_t2m_c=box_t2m_c,
            gfs_u10=box_u,
            gfs_v10=box_v,
            gfs_mslp_hpa=box_mslp_hpa,
            lead_hour=clamped_lh,
            valid_time_utc=valid_time_utc,
            elevation_m=self.elev,
            land_sea_mask=self.lsm,
            lat2d=self.lat2d,
            lon2d=self.lon2d,
        )

        delta_t = np.zeros((BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)
        delta_w = np.zeros((BOX_HEIGHT, BOX_WIDTH), dtype=np.float32)

        if self.model_kind == "lightgbm":
            mat = build_feature_matrix_from_cube(cube)
            if self.lgb_t2m is not None:
                delta_t = self.lgb_t2m.predict(mat).astype(np.float32).reshape(BOX_HEIGHT, BOX_WIDTH)
            if self.lgb_wind is not None:
                delta_w = self.lgb_wind.predict(mat).astype(np.float32).reshape(BOX_HEIGHT, BOX_WIDTH)
        elif self.cnn_net is not None and self.cnn_mean is not None and self.cnn_std is not None:
            import torch

            norm_x = (cube[None] - self.cnn_mean[None, :, None, None]) / self.cnn_std[None, :, None, None]
            with self._infer_lock, torch.no_grad():
                pred = self.cnn_net(torch.from_numpy(norm_x)).numpy()[0]
            if "t2m" in self.corrected_vars:
                delta_t = pred[0].astype(np.float32)
            if "wind" in self.corrected_vars:
                delta_w = pred[1].astype(np.float32)

        delta_t *= np.float32(temporal_w)
        delta_w *= np.float32(temporal_w)

        # Storm guard for wind ONLY: scale wind correction by smooth w(GFS wind speed)
        # (1 below low_ms, smoothly ramping to 0 at high_ms); temperature correction is unchanged.
        if wind_guard_low_ms is not None and wind_guard_high_ms is not None:
            box_gfs_ws = np.hypot(box_u, box_v).astype(np.float32)
            delta_w = delta_w * wind_storm_guard_weight(
                box_gfs_ws,
                low_ms=wind_guard_low_ms,
                high_ms=wind_guard_high_ms,
            )

        # Guard against extreme unphysical adjustments
        delta_t = np.clip(delta_t, np.float32(-12.0), np.float32(12.0))
        delta_w = np.clip(delta_w, np.float32(-12.0), np.float32(12.0))

        out_temp_k = (
            blend_regional_correction_into_global(t_k, delta_t, feather_deg=self.feather_deg, clip_min=180.0, clip_max=345.0)
            if "t2m" in self.corrected_vars
            else t_k.copy()
        )
        if "wind" in self.corrected_vars:
            out_u, out_v = scale_wind_uv_to_corrected_speed(u, v, delta_w, feather_deg=self.feather_deg)
        else:
            out_u, out_v = u.copy(), v.copy()

        return {"temp_k": out_temp_k, "u10": out_u, "v10": out_v}
