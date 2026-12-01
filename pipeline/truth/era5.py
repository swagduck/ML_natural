from __future__ import annotations

import logging
import os
import random
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import gribberish
import numcodecs
import numpy as np
import requests

from ..archive import ARCHIVE_HEIGHT, ARCHIVE_WIDTH, format_utc_to_run_id
from ..regrid import normalize_lat_lon_grid, regrid_to_one_degree
from .base import TruthFieldBundle, TruthProvider

logger = logging.getLogger(__name__)

# ERA5 single-level reanalysis typically lags real time by ~5–9 days (ERA5T in ARCO-ERA5)
ERA5_LATENCY_DAYS = 5

ARCO_ERA5_BASE_URL = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/"
    "ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
)
_ARCO_EPOCH = datetime(1900, 1, 1, 0, 0, tzinfo=timezone.utc)
_BLOSC = numcodecs.Blosc()
_THREAD_LOCAL = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "era5_sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=6, pool_maxsize=6)
        sess.mount("https://", adapter)
        _THREAD_LOCAL.era5_sess = sess
    return sess


def has_cdsapi_credentials() -> bool:
    """Checks for CDS API credentials in env vars (loaded from server/.env) or ~/.cdsapirc."""
    if os.getenv("CDSAPI_KEY") and os.getenv("CDSAPI_URL"):
        return True
    rc_path = Path(os.getenv("CDSAPI_RC", str(Path.home() / ".cdsapirc")))
    return rc_path.is_file() and rc_path.stat().st_size > 0


def _fetch_arco_global_chunk(variable: str, time_index: int) -> np.ndarray | None:
    url = f"{ARCO_ERA5_BASE_URL}/{variable}/{time_index}.0.0"
    sess = _get_http_session()
    for attempt in range(4):
        try:
            resp = sess.get(url, timeout=30.0)
            if resp.status_code == 404:
                return None
            if resp.status_code == 200:
                raw = _BLOSC.decode(resp.content)
                return np.frombuffer(raw, dtype="<f4").reshape(721, 1440)
            if resp.status_code in (408, 429) or resp.status_code >= 500:
                delay = min(1.0 * (2.0**attempt), 12.0) * (0.85 + 0.3 * random.random())
                time.sleep(delay)
                continue
            return None
        except requests.RequestException:
            if attempt == 3:
                return None
            time.sleep(1.0 * (2.0**attempt))
    return None


class Era5TruthProvider(TruthProvider):
    """
    ERA5 reanalysis truth provider for global 1-degree forecast verification.
      1. Primary source (zero credentials needed): Public Google Cloud ARCO-ERA5 Zarr
         (`ar/full_37-1h-0p25deg-chunk-1.zarr-v3`, direct HTTP + Blosc decode).
      2. Optional fallback: Copernicus CDS API when `cdsapi` + credentials are configured.

    Accounts for ERA5's ~5–9 day publication latency and caches fetched 1-degree slices
    atomically under `/pipeline/archive/_era5_truth/`.
    """

    source_id = "era5"
    label = "ERA5 Reanalysis (ARCO-ERA5 / Copernicus C3S)"

    def __init__(
        self,
        archive_dir: Path,
        *,
        now_utc: datetime | None = None,
        enable_arco: bool = True,
    ) -> None:
        self.archive_dir = archive_dir
        self.cache_dir = archive_dir / "_era5_truth"
        self.now_utc = now_utc or datetime.now(timezone.utc)
        self.enable_arco = enable_arco
        self._cdsapi_mod = None
        self._cds_available = False
        self._miss_cache: set[str] = set()

        if has_cdsapi_credentials():
            try:
                import cdsapi  # type: ignore[import-not-found]

                self._cdsapi_mod = cdsapi
                self._cds_available = True
            except ImportError:
                self._cds_available = False

    def is_available(self) -> bool:
        return self.enable_arco or self._cds_available

    def _cache_path(self, valid_time: datetime) -> Path:
        return self.cache_dir / f"{format_utc_to_run_id(valid_time)}.npz"

    def _save_cache(
        self,
        cached: Path,
        t2m_k: np.ndarray,
        wind_ms: np.ndarray,
        mslp_pa: np.ndarray,
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_npz = cached.with_name(f".{cached.stem}.tmp.{os.getpid()}.{threading.get_ident()}.npz")
        np.savez_compressed(
            tmp_npz,
            t2m_k=t2m_k.astype(np.float32),
            wind_speed_ms=wind_ms.astype(np.float32),
            mslp_pa=mslp_pa.astype(np.float32),
        )
        os.replace(tmp_npz, cached)

    def _fetch_from_arco(self, vt: datetime) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        t_idx = int((vt - _ARCO_EPOCH).total_seconds() // 3600)
        if t_idx < 0:
            return None

        t_raw = _fetch_arco_global_chunk("2m_temperature", t_idx)
        if t_raw is None or not np.all(np.isfinite(t_raw)):
            return None
        u_raw = _fetch_arco_global_chunk("10m_u_component_of_wind", t_idx)
        v_raw = _fetch_arco_global_chunk("10m_v_component_of_wind", t_idx)
        p_raw = _fetch_arco_global_chunk("mean_sea_level_pressure", t_idx)
        if u_raw is None or v_raw is None or p_raw is None:
            return None
        if not (np.all(np.isfinite(u_raw)) and np.all(np.isfinite(v_raw)) and np.all(np.isfinite(p_raw))):
            return None

        # ARCO-ERA5 is (721, 1440) lat +90..-90, lon 0..359.75 -> roll to -180..+180 and anti-alias to 1°
        t_1d = regrid_to_one_degree(normalize_lat_lon_grid(t_raw, source_lon_0_360=True))
        u_1d = regrid_to_one_degree(normalize_lat_lon_grid(u_raw, source_lon_0_360=True))
        v_1d = regrid_to_one_degree(normalize_lat_lon_grid(v_raw, source_lon_0_360=True))
        p_1d = regrid_to_one_degree(normalize_lat_lon_grid(p_raw, source_lon_0_360=True))
        ws_1d = np.hypot(u_1d, v_1d).astype(np.float32)

        assert t_1d.shape == (ARCHIVE_HEIGHT, ARCHIVE_WIDTH)
        return t_1d, ws_1d, p_1d

    def _fetch_from_cds(self, vt: datetime) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not self._cds_available or self._cdsapi_mod is None:
            return None
        url = os.getenv("CDSAPI_URL")
        key = os.getenv("CDSAPI_KEY")
        client = (
            self._cdsapi_mod.Client(url=url, key=key, quiet=True)
            if (url and key)
            else self._cdsapi_mod.Client(quiet=True)
        )
        with tempfile.NamedTemporaryFile(suffix=".grib", delete=False) as tmp:
            tmp_grib = Path(tmp.name)

        try:
            client.retrieve(
                "reanalysis-era5-single-levels",
                {
                    "product_type": "reanalysis",
                    "variable": [
                        "2m_temperature",
                        "10m_u_component_of_wind",
                        "10m_v_component_of_wind",
                        "mean_sea_level_pressure",
                    ],
                    "year": vt.strftime("%Y"),
                    "month": vt.strftime("%m"),
                    "day": vt.strftime("%d"),
                    "time": vt.strftime("%H:00"),
                    "format": "grib",
                },
                str(tmp_grib),
            )
            raw = tmp_grib.read_bytes()
        finally:
            tmp_grib.unlink(missing_ok=True)

        fields: dict[str, np.ndarray] = {}
        offset = 0
        while offset < len(raw):
            idx = raw.find(b"GRIB", offset)
            if idx < 0:
                break
            meta = gribberish.parse_grib_message_metadata(raw, idx)
            arr = np.asarray(gribberish.parse_grib_array(raw, idx), dtype=np.float32).reshape(meta.grid_shape)
            lats, lons = meta.latlng()
            grid_1d = regrid_to_one_degree(normalize_lat_lon_grid(arr, lats=lats, lons=lons))
            vname = str(getattr(meta, "var", "")).lower()
            if "tmp" in vname or "2t" in vname:
                fields["t2m_k"] = grid_1d
            elif "ugrd" in vname or "10u" in vname:
                fields["u10"] = grid_1d
            elif "vgrd" in vname or "10v" in vname:
                fields["v10"] = grid_1d
            elif "msl" in vname or "prmsl" in vname:
                fields["mslp_pa"] = grid_1d
            msg_len = int(getattr(meta, "byte_length", 0) or 0)
            offset = idx + max(msg_len, 4)

        if not all(k in fields for k in ("t2m_k", "u10", "v10", "mslp_pa")):
            return None
        ws = np.hypot(fields["u10"], fields["v10"]).astype(np.float32)
        return fields["t2m_k"], ws, fields["mslp_pa"]

    def get_truth(self, valid_time: datetime) -> TruthFieldBundle | None:
        if not self.is_available():
            return None

        vt = valid_time.astimezone(timezone.utc)
        if self.now_utc - vt < timedelta(days=ERA5_LATENCY_DAYS):
            return None

        key = format_utc_to_run_id(vt)
        if key in self._miss_cache:
            return None

        cached = self._cache_path(vt)
        if cached.is_file():
            try:
                with np.load(cached, allow_pickle=False) as d:
                    t2m_k = d["t2m_k"].astype(np.float32)
                    ws = d["wind_speed_ms"].astype(np.float32)
                    mslp_pa = d["mslp_pa"].astype(np.float32)
                    if np.all(np.isfinite(t2m_k)) and np.all(np.isfinite(ws)) and np.all(np.isfinite(mslp_pa)):
                        return TruthFieldBundle(
                            valid_time=vt,
                            truth_source="era5",
                            truth_label=self.label,
                            t2m_k=t2m_k,
                            wind_speed_ms=ws,
                            mslp_pa=mslp_pa,
                            contributing_centers=("era5",),
                        )
            except Exception:
                pass

        result: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if self.enable_arco:
            try:
                result = self._fetch_from_arco(vt)
            except Exception as exc:
                logger.info("ARCO-ERA5 fetch failed for %s (%s)", vt.isoformat(), exc)

        if result is None and self._cds_available:
            try:
                result = self._fetch_from_cds(vt)
            except Exception as exc:
                logger.info("CDS ERA5 fetch failed for %s (%s)", vt.isoformat(), exc)

        if result is None:
            self._miss_cache.add(key)
            return None

        t2m_k, ws, mslp_pa = result
        self._save_cache(cached, t2m_k, ws, mslp_pa)
        return TruthFieldBundle(
            valid_time=vt,
            truth_source="era5",
            truth_label=self.label,
            t2m_k=t2m_k,
            wind_speed_ms=ws,
            mslp_pa=mslp_pa,
            contributing_centers=("era5",),
        )
