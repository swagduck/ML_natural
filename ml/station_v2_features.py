from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    BOX_HEIGHT,
    BOX_WIDTH,
    GRID_RES_DEG,
    box_lats_deg,
    box_lons_deg,
)
from .features import neighborhood_3x3_mean_std
from .stations_io import STANDARD_LAPSE_RATE_K_PER_KM, adjust_temperature_for_elevation

# Core M7 grid-cell features: every feature exists at EVERY 0.5-deg grid cell on the map.
# Strictly NO station ID, NO station climatology, NO station-elevation difference!
M7_CORE_FEATURE_NAMES: tuple[str, ...] = (
    "gfs_t2m_c",
    "gfs_u10",
    "gfs_v10",
    "gfs_wind_speed",
    "gfs_mslp_hpa",
    "t2m_nb3_mean",
    "t2m_nb3_std",
    "wind_nb3_mean",
    "wind_nb3_std",
    "mslp_nb3_mean",
    "mslp_nb3_std",
    "lead_hour",
    "sin_lst",
    "cos_lst",
    "sin_doy",
    "cos_doy",
    "lat",
    "lon",
    "cell_elevation_m",
    "land_fraction",
    "dist_to_coast_km",
)

# Optional ablation-only feature names (Step 2 & Step 4)
M7_CYCLE_ABLATION_FEATURES: tuple[str, ...] = (
    "sin_cycle",
    "cos_cycle",
)

M7_EXTRA_GFS_VAR_FEATURES: tuple[str, ...] = (
    "gfs_tcdc_pct",
    "gfs_rh2m_pct",
    "gfs_t850_c",
    "gfs_wind850_ms",
)

# Forbidden tokens that must never appear in model feature names (train/serve & leakage guard)
FORBIDDEN_STATION_FEATURE_TOKENS: tuple[str, ...] = (
    "station_id",
    "station_elev",
    "elev_diff",
    "delta_elev",
    "climatology",
    "station_bias",
    "station_mean",
    "target",
    "truth",
    "era5",
    "obs_",
)

LOCAL_HOUR_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("00-06", 0.0, 6.0),
    ("06-12", 6.0, 12.0),
    ("12-18", 12.0, 18.0),
    ("18-24", 18.0, 24.0),
)

EARTH_RADIUS_KM = 6371.0088


def assert_no_station_specific_features(feature_names: Sequence[str]) -> None:
    """Guardrail verifying zero station-specific or truth/leakage features enter the model."""
    for name in feature_names:
        low = str(name).lower()
        for tok in FORBIDDEN_STATION_FEATURE_TOKENS:
            if tok in low:
                raise ValueError(
                    f"Forbidden station-specific or leakage feature detected: {name!r} (matched {tok!r})"
                )


def local_solar_hour(valid_time_utc: datetime | np.ndarray, lon_deg: float | np.ndarray) -> np.ndarray | float:
    """
    Computes continuous local solar time in [0, 24) hours:
      LST = (utc_hour + lon_deg / 15.0) mod 24.0
    Accepts either a Python datetime or UTC epoch seconds (int64/float64 array).
    """
    if isinstance(valid_time_utc, datetime):
        vt = (
            valid_time_utc.astimezone(timezone.utc)
            if valid_time_utc.tzinfo
            else valid_time_utc.replace(tzinfo=timezone.utc)
        )
        utc_hr = vt.hour + vt.minute / 60.0 + vt.second / 3600.0
        if np.ndim(lon_deg) == 0:
            return float((utc_hr + float(lon_deg) / 15.0) % 24.0)
        return np.mod(utc_hr + np.asarray(lon_deg, dtype=np.float64) / 15.0, 24.0).astype(np.float32)

    ts = np.asarray(valid_time_utc, dtype=np.float64)
    utc_hr = np.mod(ts, 86400.0) / 3600.0
    lon = np.asarray(lon_deg, dtype=np.float64)
    return np.mod(utc_hr + lon / 15.0, 24.0).astype(np.float32)


def local_solar_hour_bucket(lst_hours: np.ndarray) -> np.ndarray:
    """Maps continuous local solar hour in [0, 24) to integer bucket 0..3 (0-6, 6-12, 12-18, 18-24)."""
    h = np.mod(np.asarray(lst_hours, dtype=np.float64), 24.0)
    return np.clip(np.floor(h / 6.0).astype(np.int8), 0, 3)


def haversine_km_matrix(
    lats_a: np.ndarray,
    lons_a: np.ndarray,
    lats_b: np.ndarray,
    lons_b: np.ndarray,
) -> np.ndarray:
    """
    Computes exact pairwise Haversine distance matrix (km) of shape (len(a), len(b)).
    """
    la1 = np.deg2rad(np.asarray(lats_a, dtype=np.float64))[:, None]
    lo1 = np.deg2rad(np.asarray(lons_a, dtype=np.float64))[:, None]
    la2 = np.deg2rad(np.asarray(lats_b, dtype=np.float64))[None, :]
    lo2 = np.deg2rad(np.asarray(lons_b, dtype=np.float64))[None, :]

    dlat = la2 - la1
    dlon = lo2 - lo1
    a = np.sin(dlat * 0.5) ** 2 + np.cos(la1) * np.cos(la2) * (np.sin(dlon * 0.5) ** 2)
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return (EARTH_RADIUS_KM * c).astype(np.float32)


def compute_distance_to_coast_km(
    land_sea_mask: np.ndarray,
    *,
    lats_deg: np.ndarray | None = None,
    lons_deg: np.ndarray | None = None,
    land_threshold: float = 0.5,
) -> np.ndarray:
    """
    Computes geodesic distance (km) from every grid cell on the (H, W) box to the
    nearest ocean/water cell (land_sea_mask < land_threshold). Ocean cells have distance 0.
    Deterministic and depends purely on static_fields.npz.
    """
    lsm = np.asarray(land_sea_mask, dtype=np.float32)
    h, w = lsm.shape
    lats = box_lats_deg() if lats_deg is None else np.asarray(lats_deg, dtype=np.float32)
    lons = box_lons_deg() if lons_deg is None else np.asarray(lons_deg, dtype=np.float32)
    lat2d = np.broadcast_to(lats[:, None], (h, w))
    lon2d = np.broadcast_to(lons[None, :], (h, w))

    water_mask = lsm < float(land_threshold)
    if not np.any(water_mask):
        return np.full((h, w), 1000.0, dtype=np.float32)
    if np.all(water_mask):
        return np.zeros((h, w), dtype=np.float32)

    # Identify boundary water cells (adjacent to at least one land cell) for fast exact distance
    land_mask = ~water_mask
    padded_land = np.pad(land_mask, ((1, 1), (1, 1)), mode="edge")
    adj_land = np.zeros_like(land_mask)
    for dy in range(3):
        for dx in range(3):
            adj_land |= padded_land[dy : dy + h, dx : dx + w]
    coast_water = water_mask & adj_land
    if not np.any(coast_water):
        coast_water = water_mask

    cw_lats = lat2d[coast_water]
    cw_lons = lon2d[coast_water]
    land_lats = lat2d[land_mask]
    land_lons = lon2d[land_mask]

    dist_mat = haversine_km_matrix(land_lats, land_lons, cw_lats, cw_lons)
    min_d = np.min(dist_mat, axis=1)

    out = np.zeros((h, w), dtype=np.float32)
    out[land_mask] = min_d
    return out


def compute_station_t2m_target(
    obs_t2m_c: np.ndarray | float,
    gfs_t2m_at_station_c: np.ndarray | float,
    station_elev_m: np.ndarray | float,
    cell_elev_m: np.ndarray | float,
    *,
    lapse_rate_k_per_km: float = STANDARD_LAPSE_RATE_K_PER_KM,
) -> np.ndarray:
    """
    Computes the train/serve-consistent 2m temperature bias-correction target (Step 5):
      elev_adj_gfs = gfs_t2m_at_station_c - lapse * (station_elev_m - cell_elev_m) / 1000
      target       = obs_t2m_c - elev_adj_gfs

    Why train/serve consistent:
      At training time, adjusting GFS from the 0.5-deg grid cell elevation to the
      station elevation removes the deterministic hydrostatic terrain offset, leaving
      the pure grid-cell forecast bias `delta_t`. At map-serving time, adding `delta_t`
      directly to the plain grid-cell `gfs_t2m_c` (with NO elevation adjustment) shifts
      the grid cell toward surface station truth at that grid cell's own elevation.
    """
    elev_adj_gfs = adjust_temperature_for_elevation(
        gfs_t2m_at_station_c,
        model_elev_m=cell_elev_m,
        station_elev_m=station_elev_m,
        lapse_rate_k_per_km=lapse_rate_k_per_km,
    )
    return (np.asarray(obs_t2m_c, dtype=np.float32) - np.asarray(elev_adj_gfs, dtype=np.float32)).astype(np.float32)


def compute_station_wind_target(
    obs_wind_ms: np.ndarray | float,
    gfs_wind_at_station_ms: np.ndarray | float,
) -> np.ndarray:
    """Computes station 10m wind speed residual target: obs_wind_ms - gfs_wind_ms."""
    return (
        np.asarray(obs_wind_ms, dtype=np.float32) - np.asarray(gfs_wind_at_station_ms, dtype=np.float32)
    ).astype(np.float32)


def build_m7_grid_feature_cube(
    *,
    gfs_t2m_c: np.ndarray,
    gfs_u10: np.ndarray,
    gfs_v10: np.ndarray,
    gfs_mslp_hpa: np.ndarray,
    lead_hour: int,
    valid_time_utc: datetime,
    elevation_m: np.ndarray,
    land_sea_mask: np.ndarray,
    dist_to_coast_km: np.ndarray,
    lat2d: np.ndarray | None = None,
    lon2d: np.ndarray | None = None,
    init_cycle_utc: int | None = None,
    include_cycle_features: bool = False,
    extra_fields: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """
    Constructs the (C, H, W) float32 grid feature cube for M7 map inference or U-Net input.
    Every channel is defined at every (61, 81) grid cell with zero station-specific inputs.
    """
    t2m = np.asarray(gfs_t2m_c, dtype=np.float32)
    u10 = np.asarray(gfs_u10, dtype=np.float32)
    v10 = np.asarray(gfs_v10, dtype=np.float32)
    mslp = np.asarray(gfs_mslp_hpa, dtype=np.float32)
    elev = np.asarray(elevation_m, dtype=np.float32)
    lsm = np.asarray(land_sea_mask, dtype=np.float32)
    dcoast = np.asarray(dist_to_coast_km, dtype=np.float32)

    h, w = t2m.shape
    ws = np.hypot(u10, v10).astype(np.float32)
    t2m_mean, t2m_std = neighborhood_3x3_mean_std(t2m)
    ws_mean, ws_std = neighborhood_3x3_mean_std(ws)
    mslp_mean, mslp_std = neighborhood_3x3_mean_std(mslp)

    if lat2d is None:
        lat2d = np.broadcast_to(box_lats_deg()[:, None], (h, w)).astype(np.float32)
    if lon2d is None:
        lon2d = np.broadcast_to(box_lons_deg()[None, :], (h, w)).astype(np.float32)

    vt = (
        valid_time_utc.astimezone(timezone.utc)
        if valid_time_utc.tzinfo
        else valid_time_utc.replace(tzinfo=timezone.utc)
    )
    lst = np.asarray(local_solar_hour(vt, lon2d), dtype=np.float32)
    lst_ang = (2.0 * math.pi / 24.0) * lst
    doy = vt.timetuple().tm_yday
    doy_ang = 2.0 * math.pi * (doy - 1) / 365.25

    lead_grid = np.full((h, w), float(lead_hour), dtype=np.float32)
    sin_doy_grid = np.full((h, w), math.sin(doy_ang), dtype=np.float32)
    cos_doy_grid = np.full((h, w), math.cos(doy_ang), dtype=np.float32)

    channels: list[np.ndarray] = [
        t2m,
        u10,
        v10,
        ws,
        mslp,
        t2m_mean,
        t2m_std,
        ws_mean,
        ws_std,
        mslp_mean,
        mslp_std,
        lead_grid,
        np.sin(lst_ang).astype(np.float32),
        np.cos(lst_ang).astype(np.float32),
        sin_doy_grid,
        cos_doy_grid,
        lat2d.astype(np.float32),
        lon2d.astype(np.float32),
        elev,
        lsm,
        dcoast,
    ]
    names: list[str] = list(M7_CORE_FEATURE_NAMES)

    if include_cycle_features:
        if init_cycle_utc is None:
            raise ValueError("init_cycle_utc is required when include_cycle_features=True")
        cyc_ang = 2.0 * math.pi * (float(init_cycle_utc) % 24.0) / 24.0
        channels.append(np.full((h, w), math.sin(cyc_ang), dtype=np.float32))
        channels.append(np.full((h, w), math.cos(cyc_ang), dtype=np.float32))
        names.extend(M7_CYCLE_ABLATION_FEATURES)

    if extra_fields:
        for fname in M7_EXTRA_GFS_VAR_FEATURES:
            if fname in extra_fields:
                channels.append(np.asarray(extra_fields[fname], dtype=np.float32))
                names.append(fname)

    assert_no_station_specific_features(names)
    return np.stack(channels, axis=0).astype(np.float32), tuple(names)


def assign_spatial_blocks(
    lats: Sequence[float] | np.ndarray,
    lons: Sequence[float] | np.ndarray,
    *,
    n_blocks: int = 5,
    seed: int = 42,
    max_iter: int = 100,
) -> np.ndarray:
    """
    Deterministic geographic K-means++ clustering of stations into `n_blocks` spatial
    blocks using cosine-latitude-scaled coordinates `(lat, lon * cos(mean_lat))`.
    Pure NumPy implementation so offline CI has zero scikit-learn dependency.
    Block labels are canonically ordered by centroid longitude (west to east) for stability.
    """
    lat_a = np.asarray(lats, dtype=np.float64)
    lon_a = np.asarray(lons, dtype=np.float64)
    n = len(lat_a)
    if n < n_blocks:
        raise ValueError(f"Cannot cluster {n} stations into {n_blocks} blocks")

    cos_lat = math.cos(math.radians(float(np.mean(lat_a))))
    pts = np.column_stack([lat_a, lon_a * cos_lat])

    rng = np.random.default_rng(seed)
    # K-means++ initialization (best of 10 deterministic restarts)
    best_labels = np.zeros(n, dtype=np.int32)
    best_inertia = float("inf")
    best_centers = np.zeros((n_blocks, 2), dtype=np.float64)

    for _restart in range(10):
        centers = np.empty((n_blocks, 2), dtype=np.float64)
        first = int(rng.integers(0, n))
        centers[0] = pts[first]
        for k in range(1, n_blocks):
            d2 = np.min(np.sum((pts[:, None, :] - centers[None, :k, :]) ** 2, axis=2), axis=1)
            total = float(np.sum(d2))
            if total <= 0.0:
                idx = int(rng.integers(0, n))
            else:
                probs = d2 / total
                idx = int(rng.choice(n, p=probs))
            centers[k] = pts[idx]

        labels = np.zeros(n, dtype=np.int32)
        for _it in range(max_iter):
            d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(d2, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for k in range(n_blocks):
                m = labels == k
                if np.any(m):
                    centers[k] = np.mean(pts[m], axis=0)
                else:
                    # Re-seed empty cluster to farthest point
                    far_i = int(np.argmax(np.min(d2, axis=1)))
                    centers[k] = pts[far_i]

        final_d2 = np.sum((pts - centers[labels]) ** 2, axis=1)
        inertia = float(np.sum(final_d2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()

    # Canonical ordering by centroid longitude (west to east), breaking ties by latitude
    order = np.lexsort((best_centers[:, 0], best_centers[:, 1]))
    remap = np.empty(n_blocks, dtype=np.int32)
    for new_id, old_id in enumerate(order):
        remap[old_id] = new_id
    return remap[best_labels]


@dataclass(frozen=True)
class SpatialFoldSplit:
    held_out_block: int
    test_mask: np.ndarray
    train_mask: np.ndarray
    buffered_out_mask: np.ndarray
    min_train_to_test_km: float


def build_spatial_fold_split(
    lats: Sequence[float] | np.ndarray,
    lons: Sequence[float] | np.ndarray,
    block_ids: Sequence[int] | np.ndarray,
    held_out_block: int,
    *,
    buffer_km: float = 100.0,
) -> SpatialFoldSplit:
    """
    Builds a strict spatial-CV fold split for `held_out_block`:
      - test_mask:         stations in `held_out_block`
      - buffered_out_mask: stations NOT in `held_out_block` but within `< buffer_km`
                           (Haversine) of ANY station in `held_out_block`
      - train_mask:        stations outside `held_out_block` AND >= `buffer_km` from
                           every station in `held_out_block`
    """
    lat_a = np.asarray(lats, dtype=np.float64)
    lon_a = np.asarray(lons, dtype=np.float64)
    blk = np.asarray(block_ids, dtype=np.int32)

    test_mask = blk == int(held_out_block)
    other_mask = ~test_mask
    if not np.any(test_mask) or not np.any(other_mask):
        return SpatialFoldSplit(
            held_out_block=int(held_out_block),
            test_mask=test_mask,
            train_mask=other_mask,
            buffered_out_mask=np.zeros_like(test_mask),
            min_train_to_test_km=float("inf"),
        )

    dist_other_to_test = haversine_km_matrix(
        lat_a[other_mask], lon_a[other_mask], lat_a[test_mask], lon_a[test_mask]
    )
    min_d_other = np.min(dist_other_to_test, axis=1)

    buffered_out_mask = np.zeros_like(test_mask)
    train_mask = np.zeros_like(test_mask)
    other_indices = np.where(other_mask)[0]
    for idx_local, st_idx in enumerate(other_indices):
        if float(min_d_other[idx_local]) < float(buffer_km):
            buffered_out_mask[st_idx] = True
        else:
            train_mask[st_idx] = True

    min_tr_te = (
        float(np.min(min_d_other[min_d_other >= float(buffer_km)]))
        if np.any(train_mask)
        else float("inf")
    )
    return SpatialFoldSplit(
        held_out_block=int(held_out_block),
        test_mask=test_mask,
        train_mask=train_mask,
        buffered_out_mask=buffered_out_mask,
        min_train_to_test_km=min_tr_te,
    )


class StationMonthHourBaseline:
    """
    S1 per-station calibrated GFS baseline (Step 8):
    Fits mean residual (target = obs - gfs_base) strictly on 2022-2024 training data
    keyed by (station_idx, month, local_hour_bucket), with hierarchical fallback:
      (station, month, bucket) -> (station, bucket) -> (station,) -> global_mean.
    """

    def __init__(self, *, min_bucket_count: int = 5) -> None:
        self.min_bucket_count = int(min_bucket_count)
        self.by_smb: dict[tuple[int, int, int], float] = {}
        self.by_sb: dict[tuple[int, int], float] = {}
        self.by_s: dict[int, float] = {}
        self.global_mean: float = 0.0

    def fit(
        self,
        station_idx: np.ndarray,
        month: np.ndarray,
        lh_bucket: np.ndarray,
        target: np.ndarray,
    ) -> "StationMonthHourBaseline":
        st = np.asarray(station_idx, dtype=np.int32)
        mo = np.asarray(month, dtype=np.int16)
        bk = np.asarray(lh_bucket, dtype=np.int8)
        y = np.asarray(target, dtype=np.float64)
        ok = np.isfinite(y)
        st, mo, bk, y = st[ok], mo[ok], bk[ok], y[ok]
        self.global_mean = float(np.mean(y)) if len(y) else 0.0

        # Accumulate sums and counts cleanly via integer composite keys
        # s_key = st, sb_key = st*4 + bk, smb_key = (st*12 + (mo-1))*4 + bk
        self.by_s = {}
        self.by_sb = {}
        self.by_smb = {}
        if len(y) == 0:
            return self

        for s_val in np.unique(st):
            ms = st == s_val
            self.by_s[int(s_val)] = float(np.mean(y[ms]))

        sb_keys = st.astype(np.int64) * 4 + bk.astype(np.int64)
        order_sb = np.argsort(sb_keys, kind="mergesort")
        u_sb, start_sb, cnt_sb = np.unique(sb_keys[order_sb], return_index=True, return_counts=True)
        y_sb = y[order_sb]
        for k_val, i0, cnt in zip(u_sb, start_sb, cnt_sb):
            if int(cnt) >= self.min_bucket_count:
                self.by_sb[(int(k_val // 4), int(k_val % 4))] = float(np.mean(y_sb[i0 : i0 + cnt]))

        smb_keys = (st.astype(np.int64) * 12 + (mo.astype(np.int64) - 1)) * 4 + bk.astype(np.int64)
        order_smb = np.argsort(smb_keys, kind="mergesort")
        u_smb, start_smb, cnt_smb = np.unique(smb_keys[order_smb], return_index=True, return_counts=True)
        y_smb = y[order_smb]
        for k_val, i0, cnt in zip(u_smb, start_smb, cnt_smb):
            if int(cnt) >= self.min_bucket_count:
                bk_v = int(k_val % 4)
                rem = int(k_val // 4)
                mo_v = int(rem % 12) + 1
                s_v = int(rem // 12)
                self.by_smb[(s_v, mo_v, bk_v)] = float(np.mean(y_smb[i0 : i0 + cnt]))
        return self

    def predict(
        self,
        station_idx: np.ndarray,
        month: np.ndarray,
        lh_bucket: np.ndarray,
    ) -> np.ndarray:
        st = np.asarray(station_idx, dtype=np.int32)
        mo = np.asarray(month, dtype=np.int16)
        bk = np.asarray(lh_bucket, dtype=np.int8)
        out = np.empty(len(st), dtype=np.float32)
        g = self.global_mean
        by_smb = self.by_smb
        by_sb = self.by_sb
        by_s = self.by_s
        for i in range(len(st)):
            s_v = int(st[i])
            m_v = int(mo[i])
            b_v = int(bk[i])
            v = by_smb.get((s_v, m_v, b_v))
            if v is None:
                v = by_sb.get((s_v, b_v))
            if v is None:
                v = by_s.get(s_v, g)
            out[i] = np.float32(v)
        return out


class IdwSpatialTransferBaseline:
    """
    S2 spatial-transfer baseline (Step 9):
    Fits per-station (month, local-hour bucket) mean bias on TRAINING stations only
    (strictly outside held-out block and outside the 100 km buffer), then transfers to
    each unseen station via inverse-distance weighting (1 / max(d_km, min_dist_km)^power)
    of the `k_nearest` (default 5) nearest training stations.
    """

    def __init__(
        self,
        *,
        k_nearest: int = 5,
        power: float = 1.0,
        min_dist_km: float = 1.0,
        min_bucket_count: int = 5,
    ) -> None:
        self.k_nearest = int(k_nearest)
        self.power = float(power)
        self.min_dist_km = float(min_dist_km)
        self.station_model = StationMonthHourBaseline(min_bucket_count=min_bucket_count)
        self.train_station_ids: np.ndarray = np.zeros(0, dtype=np.int32)
        self.train_lats: np.ndarray = np.zeros(0, dtype=np.float64)
        self.train_lons: np.ndarray = np.zeros(0, dtype=np.float64)

    def fit(
        self,
        *,
        train_station_ids: np.ndarray,
        train_station_lats: np.ndarray,
        train_station_lons: np.ndarray,
        sample_station_idx: np.ndarray,
        sample_month: np.ndarray,
        sample_lh_bucket: np.ndarray,
        sample_target: np.ndarray,
    ) -> "IdwSpatialTransferBaseline":
        self.train_station_ids = np.asarray(train_station_ids, dtype=np.int32)
        self.train_lats = np.asarray(train_station_lats, dtype=np.float64)
        self.train_lons = np.asarray(train_station_lons, dtype=np.float64)
        self.station_model.fit(sample_station_idx, sample_month, sample_lh_bucket, sample_target)
        return self

    def predict_for_stations(
        self,
        *,
        eval_station_ids: np.ndarray,
        eval_station_lats: np.ndarray,
        eval_station_lons: np.ndarray,
        sample_station_idx: np.ndarray,
        sample_month: np.ndarray,
        sample_lh_bucket: np.ndarray,
    ) -> np.ndarray:
        """
        Predicts IDW-transferred bias for samples belonging to `eval_station_ids`.
        For each unique eval station, finds the `k_nearest` training stations and forms
        exact IDW weights, then evaluates per (month, lh_bucket).
        """
        if len(self.train_station_ids) == 0:
            return np.zeros(len(sample_station_idx), dtype=np.float32)

        k = min(self.k_nearest, len(self.train_station_ids))
        dmat = haversine_km_matrix(eval_station_lats, eval_station_lons, self.train_lats, self.train_lons)

        # Precompute lookup table: eval_sid -> (neighbor_train_sids[k], norm_weights[k])
        nbr_table: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for i, esid in enumerate(eval_station_ids):
            dists = dmat[i]
            idx_k = np.argpartition(dists, k - 1)[:k]
            idx_k = idx_k[np.argsort(dists[idx_k])]
            w_raw = 1.0 / np.maximum(dists[idx_k].astype(np.float64), self.min_dist_km) ** self.power
            w_norm = w_raw / np.sum(w_raw)
            nbr_table[int(esid)] = (self.train_station_ids[idx_k], w_norm)

        # Precompute (eval_sid, month, bucket) -> float prediction for fast vectorized mapping
        by_smb = self.station_model.by_smb
        by_sb = self.station_model.by_sb
        by_s = self.station_model.by_s
        g = self.station_model.global_mean

        pred_lut: dict[tuple[int, int, int], float] = {}
        for esid_int, (nbr_sids, w_norm) in nbr_table.items():
            for m_v in range(1, 13):
                for b_v in range(4):
                    acc = 0.0
                    for ns, w in zip(nbr_sids, w_norm):
                        ns_i = int(ns)
                        v = by_smb.get((ns_i, m_v, b_v))
                        if v is None:
                            v = by_sb.get((ns_i, b_v))
                        if v is None:
                            v = by_s.get(ns_i, g)
                        acc += float(w) * float(v)
                    pred_lut[(esid_int, m_v, b_v)] = acc

        st = np.asarray(sample_station_idx, dtype=np.int32)
        mo = np.asarray(sample_month, dtype=np.int16)
        bk = np.asarray(sample_lh_bucket, dtype=np.int8)
        out = np.empty(len(st), dtype=np.float32)
        for i in range(len(st)):
            out[i] = np.float32(pred_lut.get((int(st[i]), int(mo[i]), int(bk[i])), g))
        return out


def compute_land_mask_weight(
    land_fraction: np.ndarray,
    *,
    low: float = 0.2,
    high: float = 0.5,
) -> np.ndarray:
    """
    Smooth raised-cosine land-only weight in [0, 1] (Step 16):
      - land_fraction <= low:  0.0 (open sea, unmodified GFS)
      - land_fraction >= high: 1.0 (inland / coastal land)
      - in between: smooth cosine ramp
    """
    lsm = np.asarray(land_fraction, dtype=np.float32)
    span = max(float(high) - float(low), 1e-5)
    t = np.clip((lsm - np.float32(low)) / np.float32(span), np.float32(0.0), np.float32(1.0))
    return (np.float32(0.5) * (np.float32(1.0) - np.cos(t * np.float32(math.pi)))).astype(np.float32)


def compute_support_radius_weight(
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    train_lats: Sequence[float] | np.ndarray,
    train_lons: Sequence[float] | np.ndarray,
    *,
    inner_km: float = 200.0,
    outer_km: float = 400.0,
) -> np.ndarray:
    """
    Smooth raised-cosine spatial-support weight in [0, 1] (Step 16):
      - min distance to nearest training station <= inner_km: 1.0 (full correction)
      - min distance >= outer_km: 0.0 (unmodified GFS)
      - between inner_km and outer_km: smooth cosine fade to 0.0
    """
    lat2d = np.asarray(grid_lats, dtype=np.float64)
    lon2d = np.asarray(grid_lons, dtype=np.float64)
    if lat2d.ndim == 1 and lon2d.ndim == 1:
        h, w = len(lat2d), len(lon2d)
        lat2d = np.broadcast_to(lat2d[:, None], (h, w))
        lon2d = np.broadcast_to(lon2d[None, :], (h, w))
    shape = lat2d.shape
    tr_la = np.asarray(train_lats, dtype=np.float64)
    tr_lo = np.asarray(train_lons, dtype=np.float64)
    if len(tr_la) == 0:
        return np.zeros(shape, dtype=np.float32)

    dmat = haversine_km_matrix(lat2d.ravel(), lon2d.ravel(), tr_la, tr_lo)
    min_d = np.min(dmat, axis=1).reshape(shape).astype(np.float32)
    span = max(float(outer_km) - float(inner_km), 1e-5)
    t = np.clip((min_d - np.float32(inner_km)) / np.float32(span), np.float32(0.0), np.float32(1.0))
    return (np.float32(0.5) * (np.float32(1.0) + np.cos(t * np.float32(math.pi)))).astype(np.float32)


def paired_block_bootstrap_rmse_diff(
    err_model: np.ndarray,
    err_ref: np.ndarray,
    block_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Vectorized paired block bootstrap of RMSE(model) - RMSE(ref) over arbitrary integer
    block IDs (e.g., forecast init/valid days OR geographic spatial blocks).
    Returns point estimate, 95% CI, counts, and significance flags.
    """
    em = np.asarray(err_model, dtype=np.float64)
    er = np.asarray(err_ref, dtype=np.float64)
    blk = np.asarray(block_ids, dtype=np.int64)
    ok = np.isfinite(em) & np.isfinite(er)
    em, er, blk = em[ok], er[ok], blk[ok]
    if len(em) == 0:
        return {
            "point": None,
            "ci95Low": None,
            "ci95High": None,
            "nBlocks": 0,
            "nPairs": 0,
            "excludesZeroBelow": False,
            "excludesZeroAbove": False,
        }

    em2 = em * em
    er2 = er * er
    uniq_b, inv = np.unique(blk, return_inverse=True)
    nb = len(uniq_b)
    sum_m = np.bincount(inv, weights=em2, minlength=nb)
    sum_r = np.bincount(inv, weights=er2, minlength=nb)
    cnt_b = np.bincount(inv, minlength=nb).astype(np.float64)

    tot_n = float(np.sum(cnt_b))
    rmse_m = math.sqrt(float(np.sum(sum_m)) / tot_n)
    rmse_r = math.sqrt(float(np.sum(sum_r)) / tot_n)
    point = rmse_m - rmse_r

    if nb < 2:
        return {
            "point": round(point, 4),
            "ci95Low": round(point, 4),
            "ci95High": round(point, 4),
            "nBlocks": int(nb),
            "nPairs": int(len(em)),
            "excludesZeroBelow": False,
            "excludesZeroAbove": False,
        }

    rng = np.random.default_rng(seed)
    # Process bootstrap in small batches to keep RAM tiny (< 5 MB)
    diffs = np.empty(n_boot, dtype=np.float64)
    batch = 500
    for i0 in range(0, n_boot, batch):
        bs = min(batch, n_boot - i0)
        idx = rng.integers(0, nb, size=(bs, nb))
        sm = np.sum(sum_m[idx], axis=1)
        sr = np.sum(sum_r[idx], axis=1)
        sc = np.sum(cnt_b[idx], axis=1)
        diffs[i0 : i0 + bs] = np.sqrt(sm / sc) - np.sqrt(sr / sc)

    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    return {
        "point": round(point, 4),
        "ci95Low": round(lo, 4),
        "ci95High": round(hi, 4),
        "nBlocks": int(nb),
        "nPairs": int(len(em)),
        "excludesZeroBelow": bool(hi < 0.0),
        "excludesZeroAbove": bool(lo > 0.0),
    }


def combine_dual_bootstrap_ci(
    day_boot: Mapping[str, Any],
    spatial_boot: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Combines day-level block bootstrap and spatial-block bootstrap by taking the WIDER
    95% confidence interval for conservative decision-making (Step 13).
    """
    if day_boot.get("point") is None:
        return {
            "point": None,
            "ci95Low": None,
            "ci95High": None,
            "dayCi": day_boot,
            "spatialCi": spatial_boot,
            "excludesZeroBelow": False,
            "excludesZeroAbove": False,
            "widerSource": None,
        }

    d_lo, d_hi = float(day_boot["ci95Low"]), float(day_boot["ci95High"])
    if spatial_boot.get("point") is not None and int(spatial_boot.get("nBlocks", 0)) >= 2:
        s_lo, s_hi = float(spatial_boot["ci95Low"]), float(spatial_boot["ci95High"])
        lo = min(d_lo, s_lo)
        hi = max(d_hi, s_hi)
        wider = "spatial_blocks" if (s_hi - s_lo) > (d_hi - d_lo) else "days"
    else:
        lo, hi = d_lo, d_hi
        wider = "days"

    return {
        "point": round(float(day_boot["point"]), 4),
        "ci95Low": round(lo, 4),
        "ci95High": round(hi, 4),
        "dayCi": dict(day_boot),
        "spatialCi": dict(spatial_boot),
        "nDays": int(day_boot.get("nBlocks", 0)),
        "nSpatialBlocks": int(spatial_boot.get("nBlocks", 0)),
        "nPairs": int(day_boot.get("nPairs", 0)),
        "excludesZeroBelow": bool(hi < 0.0),
        "excludesZeroAbove": bool(lo > 0.0),
        "widerSource": wider,
    }
