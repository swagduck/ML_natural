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
    compute_feather_mask,
    scale_wind_uv_to_corrected_speed,
    wind_storm_guard_weight,
)
from .inference import ModelWeightsUnavailableError
from .station_v2_features import (
    M7_CORE_FEATURE_NAMES,
    assert_no_station_specific_features,
    build_m7_grid_feature_cube,
    compute_distance_to_coast_km,
    compute_land_mask_weight,
    compute_support_radius_weight,
)

logger = logging.getLogger("ml.inference_v2")


def resolve_m7_model_paths(
    models_dir: Path | None = None,
    static_path: Path | None = None,
) -> tuple[Path, Path]:
    """
    Resolves M7 station-trained model directory and static fields:
      1. Honors explicit paths directly if provided.
      2. Prefers committed `ml/models/m7_model_card.json`, falling back to `ml/artifacts/`.
    """
    if models_dir is not None:
        resolved_dir = models_dir
    elif (ML_MODELS_DIR / "m7_model_card.json").is_file():
        resolved_dir = ML_MODELS_DIR
    elif (ML_ARTIFACTS_DIR / "m7_model_card.json").is_file():
        resolved_dir = ML_ARTIFACTS_DIR
    else:
        resolved_dir = ML_MODELS_DIR

    if static_path is not None:
        resolved_static = static_path
    elif STATIC_FIELDS_PATH.is_file():
        resolved_static = STATIC_FIELDS_PATH
    elif (ML_MODELS_DIR / "static_fields.npz").is_file():
        resolved_static = ML_MODELS_DIR / "static_fields.npz"
    else:
        resolved_static = STATIC_FIELDS_PATH

    return resolved_dir, resolved_static


class StationV2BiasCorrector:
    """
    Milestone 7 station-trained LightGBM bias corrector (`gfs_ml2`, CPU-only).
      - Applies ONLY variables that passed the pre-registered Step 12 gate (`t2m` only;
        `wind` failed the gate and remains bit-for-bit identical to raw GFS).
      - Applied on LAND ONLY (smooth raised-cosine weight on `land_fraction` 0.2..0.5),
        within the verified station SUPPORT RADIUS (smooth fade 300..500 km to raw GFS),
        with 5-deg raised-cosine feathering at box boundaries.
      - Works across ALL 4 GFS cycles (00/06/12/18Z) and all 3-hourly valid hours with
        train/serve-consistent plain grid-cell addition (no serve-time elevation adjustment).
      - Raises ModelWeightsUnavailableError if weights, card, static fields, or lightgbm
        are absent so the pipeline degrades gracefully with zero crash.
    """

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        static_path: Path | None = None,
        feather_deg: float = FEATHER_WIDTH_DEG,
    ) -> None:
        resolved_dir, resolved_static = resolve_m7_model_paths(models_dir, static_path)
        self.models_dir = resolved_dir
        self.static_path = resolved_static
        self.feather_deg = float(feather_deg)

        card_path = resolved_dir / "m7_model_card.json"
        if not card_path.is_file():
            raise ModelWeightsUnavailableError(
                f"M7 model card not found at {card_path}; restore ml/models/m7_model_card.json or run `python -m ml.train_eval_m7 --mode eval-all`."
            )
        if not resolved_static.is_file():
            raise ModelWeightsUnavailableError(
                f"Static elevation/land-sea mask file not found at {resolved_static}; restore ml/models/static_fields.npz."
            )

        self.card: dict[str, Any] = json.loads(card_path.read_text(encoding="utf-8"))
        self.passed_vars: set[str] = set(self.card.get("passedVariables", []))
        if not self.card.get("integrate") or not self.passed_vars:
            raise ModelWeightsUnavailableError(
                "M7 gate passed zero variables; gfs_ml2 integration is disabled."
            )

        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ModelWeightsUnavailableError(
                "LightGBM is not installed (`pip install -r requirements-ml.txt`); gfs_ml2 disabled cleanly."
            ) from exc

        self.elev, self.lsm = load_static_fields(resolved_static)
        self.dcoast = compute_distance_to_coast_km(self.lsm)
        self.lats = box_lats_deg()
        self.lons = box_lons_deg()
        self.lat2d = np.broadcast_to(self.lats[:, None], (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32)
        self.lon2d = np.broadcast_to(self.lons[None, :], (BOX_HEIGHT, BOX_WIDTH)).astype(np.float32)

        land_ramp = self.card.get("landMaskRamp", {"low": 0.2, "high": 0.5})
        self.land_weight = compute_land_mask_weight(
            self.lsm,
            low=float(land_ramp.get("low", 0.2)),
            high=float(land_ramp.get("high", 0.5)),
        )
        self.feather_mask = compute_feather_mask(BOX_HEIGHT, BOX_WIDTH, feather_deg=self.feather_deg)

        self.boosters: dict[str, Any] = {}
        self.feature_names: dict[str, list[str]] = {}
        self.support_weights: dict[str, np.ndarray] = {}
        self._warned_missing_rh2m = False
        self._infer_lock = threading.Lock()

        for var in sorted(self.passed_vars):
            model_path = resolved_dir / f"lgbm_m7_{var}.txt"
            if not model_path.is_file():
                raise ModelWeightsUnavailableError(
                    f"Missing M7 LightGBM model file at {model_path}; restore ml/models/lgbm_m7_{var}.txt or retrain."
                )
            fnames = list(self.card.get("featureNamesByVariable", {}).get(var, M7_CORE_FEATURE_NAMES))
            assert_no_station_specific_features(fnames)
            self.feature_names[var] = fnames
            self.boosters[var] = lgb.Booster(model_file=str(model_path))

            rad = self.card.get("supportRadiusByVariable", {}).get(var, {"innerKm": 300.0, "outerKm": 500.0})
            coords = self.card.get("trainStationCoordsByVariable", {}).get(var, [])
            tr_lats = [float(c[0]) for c in coords]
            tr_lons = [float(c[1]) for c in coords]
            self.support_weights[var] = compute_support_radius_weight(
                self.lats,
                self.lons,
                tr_lats,
                tr_lons,
                inner_km=float(rad.get("innerKm", 300.0)),
                outer_km=float(rad.get("outerKm", 500.0)),
            )

    def spatial_weight_map(self, var: str) -> np.ndarray:
        """Combined [0, 1] spatial mask = land_weight * support_radius_weight (before box feathering)."""
        return (self.land_weight * self.support_weights[var]).astype(np.float32)

    def apply_to_global_gfs(
        self,
        *,
        temp_k: np.ndarray,
        u10: np.ndarray,
        v10: np.ndarray,
        pressure_pa: np.ndarray,
        lead_hour: int,
        valid_time_utc: datetime,
        rh2m_pct: np.ndarray | None = None,
        wind_guard_low_ms: float | None = WIND_STORM_GUARD_LOW_MS,
        wind_guard_high_ms: float | None = WIND_STORM_GUARD_HIGH_MS,
    ) -> dict[str, np.ndarray]:
        """
        Applies station-trained M7 bias correction to global 0.5-deg GFS fields:
          - Corrects ONLY gate-approved variables (`t2m` in v1.0/M7; wind/clouds/precip/pressure unchanged).
          - Land-only + support-radius weighted + 5-deg feathered at box edges.
          - Added directly to plain grid-cell values with zero elevation adjustment (Step 5 consistency).
          - Active across all 4 cycles and all 3-hourly valid hours.
        """
        t_k = np.asarray(temp_k, dtype=np.float32)
        u = np.asarray(u10, dtype=np.float32)
        v = np.asarray(v10, dtype=np.float32)
        p_pa = np.asarray(pressure_pa, dtype=np.float32)

        rs = slice(GLOBAL_ROW_START, GLOBAL_ROW_END)
        cs = slice(GLOBAL_COL_START, GLOBAL_COL_END)
        box_t2m_c = t_k[rs, cs] - np.float32(273.15)
        box_u = u[rs, cs]
        box_v = v[rs, cs]
        box_mslp_hpa = p_pa[rs, cs] / np.float32(100.0)

        need_rh2m = any("gfs_rh2m_pct" in fnames for fnames in self.feature_names.values())
        extra_fields: dict[str, np.ndarray] = {}
        if need_rh2m:
            if rh2m_pct is not None:
                rh = np.asarray(rh2m_pct, dtype=np.float32)
                box_rh = rh[rs, cs] if rh.shape == (361, 720) else rh
                if box_rh.shape != (BOX_HEIGHT, BOX_WIDTH):
                    raise ValueError(f"Expected rh2m_pct shape (361, 720) or {(BOX_HEIGHT, BOX_WIDTH)}, got {rh.shape}")
                extra_fields["gfs_rh2m_pct"] = np.clip(box_rh, 0.0, 100.0).astype(np.float32)
            else:
                if not self._warned_missing_rh2m:
                    logger.warning("gfs_ml2: rh2m_pct not supplied; falling back to neutral 75%% RH.")
                    self._warned_missing_rh2m = True
                extra_fields["gfs_rh2m_pct"] = np.full((BOX_HEIGHT, BOX_WIDTH), 75.0, dtype=np.float32)

        cube, cube_names = build_m7_grid_feature_cube(
            gfs_t2m_c=box_t2m_c,
            gfs_u10=box_u,
            gfs_v10=box_v,
            gfs_mslp_hpa=box_mslp_hpa,
            lead_hour=max(0, min(120, int(lead_hour))),
            valid_time_utc=valid_time_utc,
            elevation_m=self.elev,
            land_sea_mask=self.lsm,
            dist_to_coast_km=self.dcoast,
            lat2d=self.lat2d,
            lon2d=self.lon2d,
            extra_fields=extra_fields if extra_fields else None,
        )
        name_to_ch = {n: i for i, n in enumerate(cube_names)}

        out_temp_k = t_k.copy()
        out_u = u.copy()
        out_v = v.copy()

        if "t2m" in self.boosters:
            cols_t = [name_to_ch[n] for n in self.feature_names["t2m"]]
            mat_t = cube[cols_t].reshape(len(cols_t), BOX_HEIGHT * BOX_WIDTH).T
            with self._infer_lock:
                raw_dt = self.boosters["t2m"].predict(mat_t).astype(np.float32).reshape(BOX_HEIGHT, BOX_WIDTH)
            dt = np.clip(raw_dt, np.float32(-12.0), np.float32(12.0)) * self.spatial_weight_map("t2m")
            out_temp_k = blend_regional_correction_into_global(
                t_k,
                dt,
                feather_deg=self.feather_deg,
                clip_min=180.0,
                clip_max=345.0,
            )

        if "wind" in self.boosters:
            cols_w = [name_to_ch[n] for n in self.feature_names["wind"]]
            mat_w = cube[cols_w].reshape(len(cols_w), BOX_HEIGHT * BOX_WIDTH).T
            with self._infer_lock:
                raw_dw = self.boosters["wind"].predict(mat_w).astype(np.float32).reshape(BOX_HEIGHT, BOX_WIDTH)
            dw = raw_dw * self.spatial_weight_map("wind")
            if wind_guard_low_ms is not None and wind_guard_high_ms is not None:
                box_ws = np.hypot(box_u, box_v).astype(np.float32)
                dw = dw * wind_storm_guard_weight(box_ws, low_ms=wind_guard_low_ms, high_ms=wind_guard_high_ms)
            dw = np.clip(dw, np.float32(-12.0), np.float32(12.0))
            out_u, out_v = scale_wind_uv_to_corrected_speed(u, v, dw, feather_deg=self.feather_deg)

        return {"temp_k": out_temp_k, "u10": out_u, "v10": out_v}
