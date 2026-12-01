from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import requests
from pymongo import ASCENDING, DESCENDING, MongoClient

from .config import mask_mongo_uri, normalize_model_id
from .models.base import ModelAdapter, ModelCycle, RunFetchContext

logger = logging.getLogger("pipeline.cyclone_tracker")

CYCLONE_FORECASTS_COLLECTION = "cyclone_forecasts"
EVENTS_COLLECTION = "events"
EARTH_RADIUS_KM = 6371.0088

# Native 0.25-degree global grid dimensions:
#   lat: +90.0 .. -90.0 (721 rows, step 0.25°)
#   lon: -180.0 .. +179.75 (1440 cols, step 0.25°)
GRID_0P25_H = 721
GRID_0P25_W = 1440
GRID_0P25_STEP = 0.25


def wrap_lon_180(lon: float) -> float:
    """Wraps any longitude in degrees to [-180, +180)."""
    return ((float(lon) + 180.0) % 360.0) - 180.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in kilometers between two (lat, lon) points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlon = math.radians(((lon2 - lon1 + 180.0) % 360.0) - 180.0)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _lat_to_row(lat: float, grid_h: int = GRID_0P25_H) -> float:
    step = 180.0 / (grid_h - 1)
    return (90.0 - lat) / step


def _row_to_lat(row: float, grid_h: int = GRID_0P25_H) -> float:
    step = 180.0 / (grid_h - 1)
    return 90.0 - row * step


def _lon_to_col(lon: float, grid_w: int = GRID_0P25_W) -> float:
    step = 360.0 / grid_w
    return ((lon + 180.0) % 360.0) / step


def _col_to_lon(col: float, grid_w: int = GRID_0P25_W) -> float:
    step = 360.0 / grid_w
    return wrap_lon_180(-180.0 + (col % grid_w) * step)


def _sample_bilinear_periodic(grid: np.ndarray, row: float, col: float) -> float:
    h, w = grid.shape
    r = max(0.0, min(h - 1.0, row))
    c = col % w
    r0 = int(math.floor(r))
    r1 = min(h - 1, r0 + 1)
    wr = r - r0
    c0 = int(math.floor(c)) % w
    c1 = (c0 + 1) % w
    wc = c - math.floor(c)

    top = float(grid[r0, c0]) * (1.0 - wc) + float(grid[r0, c1]) * wc
    bot = float(grid[r1, c0]) * (1.0 - wc) + float(grid[r1, c1]) * wc
    return top * (1.0 - wr) + bot * wr


@dataclass(frozen=True)
class VortexFix:
    lat: float
    lon: float
    mslp_hpa: float
    closure_hpa: float
    distance_from_seed_km: float


@dataclass(frozen=True)
class TrackedPoint:
    lead_h: int
    lat: float
    lon: float
    mslp_hpa: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "leadH": int(self.lead_h),
            "lat": round(float(self.lat), 3),
            "lon": round(float(self.lon), 3),
            "mslpHpa": round(float(self.mslp_hpa), 2),
        }


@dataclass(frozen=True)
class TrackResult:
    points: list[TrackedPoint]
    lost_at_lead_h: int | None


def find_closed_mslp_minimum(
    mslp_hpa: np.ndarray,
    seed_lat: float,
    seed_lon: float,
    *,
    search_radius_km: float = 400.0,
    max_pressure_hpa: float = 1012.0,
    min_closure_hpa: float = 1.5,
    ring_radius_deg: float = 2.5,
) -> VortexFix | None:
    """
    Pure vortex-center finder on a regular global (lat +90..-90, lon -180..+180)
    MSLP field in hPa (typically 0.25-degree 721x1440).

    Requirements for a valid cyclone center:
      1. Within `search_radius_km` great-circle distance of `(seed_lat, seed_lon)`.
      2. True 8-neighbor local minimum (`center <= neighbors` and strictly `<` at least one).
      3. Central pressure `<= max_pressure_hpa`.
      4. Closed circulation: at least 6 of 8 azimuths on the surrounding ring at
         `ring_radius_deg` exceed `center + min_closure_hpa`, and ring mean exceeds
         `center + min_closure_hpa`.
    Refines the grid minimum to sub-grid precision via 1D parabolic interpolation.
    """
    grid = np.asarray(mslp_hpa, dtype=np.float64)
    if grid.ndim != 2:
        raise ValueError(f"Expected 2D MSLP grid, got shape {grid.shape}")

    h, w = grid.shape
    lat_step = 180.0 / (h - 1)
    lon_step = 360.0 / w

    # Bounding window in grid indices (periodic across ±180° longitude)
    dlat_deg = search_radius_km / 111.0 + lat_step * 2.0
    cos_lat = max(0.15, math.cos(math.radians(seed_lat)))
    dlon_deg = min(179.0, (search_radius_km / (111.0 * cos_lat)) + lon_step * 2.0)

    r_min = max(1, int(math.floor(_lat_to_row(min(89.0, seed_lat + dlat_deg), h))))
    r_max = min(h - 2, int(math.ceil(_lat_to_row(max(-89.0, seed_lat - dlat_deg), h))))
    c_center = int(round(_lon_to_col(seed_lon, w))) % w
    c_half = min(w // 2 - 1, int(math.ceil(dlon_deg / lon_step)))

    ring_angles = [i * (math.pi / 4.0) for i in range(8)]
    ring_dr = ring_radius_deg / lat_step
    ring_dc = ring_radius_deg / (lon_step * cos_lat)

    best_fix: VortexFix | None = None
    best_score = float("inf")

    for r in range(r_min, r_max + 1):
        cand_lat = _row_to_lat(r, h)
        for dc_off in range(-c_half, c_half + 1):
            c = (c_center + dc_off) % w
            val = float(grid[r, c])
            if not math.isfinite(val) or val > max_pressure_hpa:
                continue

            cand_lon = _col_to_lon(c, w)
            dist_km = haversine_km(seed_lat, seed_lon, cand_lat, cand_lon)
            if dist_km > search_radius_km:
                continue

            # 8-neighbor local minimum check with periodic longitude wrapping
            c_prev = (c - 1) % w
            c_next = (c + 1) % w
            neighbors = (
                grid[r - 1, c_prev], grid[r - 1, c], grid[r - 1, c_next],
                grid[r, c_prev],                     grid[r, c_next],
                grid[r + 1, c_prev], grid[r + 1, c], grid[r + 1, c_next],
            )
            if any(val > float(nb) for nb in neighbors):
                continue
            if not any(val < float(nb) - 1e-6 for nb in neighbors):
                continue

            # Closed isobar check around surrounding azimuth ring
            ring_vals: list[float] = []
            closed_sectors = 0
            for ang in ring_angles:
                rr = r + math.sin(ang) * ring_dr
                cc = c + math.cos(ang) * ring_dc
                if rr < 0.0 or rr > h - 1.0:
                    continue
                rv = _sample_bilinear_periodic(grid, rr, cc)
                ring_vals.append(rv)
                if rv - val >= min_closure_hpa:
                    closed_sectors += 1

            if len(ring_vals) < 6:
                continue
            ring_mean = sum(ring_vals) / len(ring_vals)
            closure = ring_mean - val
            if closure < min_closure_hpa or closed_sectors < 6:
                continue

            # Sub-grid parabolic refinement along row & col
            def _parabolic_offset(v_minus: float, v_zero: float, v_plus: float) -> float:
                denom = v_minus - 2.0 * v_zero + v_plus
                if abs(denom) < 1e-9:
                    return 0.0
                off = 0.5 * (v_minus - v_plus) / denom
                return max(-0.5, min(0.5, off))

            dr_sub = _parabolic_offset(float(grid[r - 1, c]), val, float(grid[r + 1, c]))
            dc_sub = _parabolic_offset(float(grid[r, c_prev]), val, float(grid[r, c_next]))
            ref_lat = _row_to_lat(r + dr_sub, h)
            ref_lon = _col_to_lon(c + dc_sub, w)
            ref_dist = haversine_km(seed_lat, seed_lon, ref_lat, ref_lon)
            if ref_dist > search_radius_km:
                ref_lat, ref_lon, ref_dist = cand_lat, cand_lon, dist_km

            # Score prefers deeper lows close to seed position
            score = val + (ref_dist / 100.0) * 1.25 - closure * 0.35
            if score < best_score:
                best_score = score
                best_fix = VortexFix(
                    lat=ref_lat,
                    lon=ref_lon,
                    mslp_hpa=val,
                    closure_hpa=closure,
                    distance_from_seed_km=ref_dist,
                )

    return best_fix


def track_vortex_sequence(
    mslp_by_lead_hpa: Mapping[int, np.ndarray],
    seed_lat: float,
    seed_lon: float,
    *,
    lead_hours: Sequence[int] | None = None,
    search_radius_km: float = 400.0,
    max_pressure_hpa: float = 1012.0,
    min_closure_hpa: float = 1.5,
    max_jump_km_per_6h: float = 420.0,
) -> TrackResult:
    """
    Tracks a tropical cyclone center across consecutive 6-hourly 0.25-degree MSLP
    fields starting from `(seed_lat, seed_lon)` at the earliest lead hour.
    Applies mild velocity extrapolation + jump smoothing and halts as soon as no
    valid closed minimum is detected (recording `lost_at_lead_h`).
    """
    ordered_leads = sorted(lead_hours if lead_hours is not None else mslp_by_lead_hpa.keys())
    if not ordered_leads:
        return TrackResult(points=[], lost_at_lead_h=None)

    points: list[TrackedPoint] = []
    lost_at: int | None = None
    prev_lat = seed_lat
    prev_lon = wrap_lon_180(seed_lon)
    vel_dlat = 0.0
    vel_dlon = 0.0

    for idx, lh in enumerate(ordered_leads):
        field = mslp_by_lead_hpa.get(lh)
        if field is None:
            lost_at = int(lh)
            break

        if idx == 0:
            guess_lat, guess_lon = prev_lat, prev_lon
            radius = min(search_radius_km, 360.0)
        else:
            dt_scale = max(0.5, (lh - ordered_leads[idx - 1]) / 6.0)
            # Damped advection prior to follow moving cyclones smoothly without overshooting
            guess_lat = max(-85.0, min(85.0, prev_lat + 0.55 * vel_dlat * dt_scale))
            guess_lon = wrap_lon_180(prev_lon + 0.55 * vel_dlon * dt_scale)
            radius = search_radius_km * min(1.5, dt_scale)

        fix = find_closed_mslp_minimum(
            field,
            guess_lat,
            guess_lon,
            search_radius_km=radius,
            max_pressure_hpa=max_pressure_hpa,
            min_closure_hpa=min_closure_hpa,
        )

        if fix is None:
            lost_at = int(lh)
            break

        cand_lat = fix.lat
        cand_lon = wrap_lon_180(fix.lon)

        if points:
            step_h = max(1.0, float(lh - points[-1].lead_h))
            jump_km = haversine_km(prev_lat, prev_lon, cand_lat, cand_lon)
            max_allowed_km = max_jump_km_per_6h * (step_h / 6.0)
            if jump_km > max_allowed_km:
                # Re-try strictly anchored around previous position (without velocity extrapolation)
                retry_fix = find_closed_mslp_minimum(
                    field,
                    prev_lat,
                    prev_lon,
                    search_radius_km=min(max_allowed_km, search_radius_km),
                    max_pressure_hpa=max_pressure_hpa,
                    min_closure_hpa=min_closure_hpa,
                )
                if retry_fix is None:
                    lost_at = int(lh)
                    break
                fix = retry_fix
                cand_lat = fix.lat
                cand_lon = wrap_lon_180(fix.lon)

            # Smooth minor jitter against sharp reversals while keeping center close to minimum
            dlat = cand_lat - prev_lat
            dlon = ((cand_lon - prev_lon + 180.0) % 360.0) - 180.0
            if len(points) >= 2:
                # Lightly blend only if sudden acceleration > 220 km in a single 6h step
                accel = math.hypot(dlat - vel_dlat, dlon - vel_dlon) * 111.0
                if accel > 220.0:
                    cand_lat = prev_lat + 0.8 * dlat + 0.2 * vel_dlat
                    cand_lon = wrap_lon_180(prev_lon + 0.8 * dlon + 0.2 * vel_dlon)
                    dlat = cand_lat - prev_lat
                    dlon = ((cand_lon - prev_lon + 180.0) % 360.0) - 180.0

            vel_dlat = 0.65 * dlat + 0.35 * vel_dlat
            vel_dlon = 0.65 * dlon + 0.35 * vel_dlon

        points.append(
            TrackedPoint(
                lead_h=int(lh),
                lat=cand_lat,
                lon=cand_lon,
                mslp_hpa=fix.mslp_hpa,
            )
        )
        prev_lat, prev_lon = cand_lat, cand_lon

    return TrackResult(points=points, lost_at_lead_h=lost_at)


@dataclass(frozen=True)
class ActiveCycloneSeed:
    event_id: str  # "<source>:<sourceId>"
    source: str
    source_id: str
    storm_name: str
    seed_lat: float
    seed_lon: float
    seed_time: datetime


def _extract_seed_position_at_time(event_doc: dict[str, Any], target_time: datetime) -> tuple[float, float, datetime]:
    """Finds the observed cyclone position closest to target_time (falling back to geometry)."""
    props = event_doc.get("props") or {}
    timeline = props.get("timeline") or []
    best_pos: tuple[float, float, datetime] | None = None
    best_dt_sec = float("inf")

    for pt in timeline:
        if pt.get("forecast"):
            continue
        coords = pt.get("coordinates")
        raw_t = pt.get("time")
        if not coords or len(coords) < 2 or not raw_t:
            continue
        try:
            pt_dt = (
                raw_t.astimezone(timezone.utc)
                if isinstance(raw_t, datetime)
                else datetime.fromisoformat(str(raw_t).replace("Z", "+00:00")).astimezone(timezone.utc)
            )
            diff_sec = abs((pt_dt - target_time).total_seconds())
            if diff_sec < best_dt_sec:
                best_dt_sec = diff_sec
                best_pos = (float(coords[1]), wrap_lon_180(float(coords[0])), pt_dt)
        except Exception:
            continue

    if best_pos is not None and best_dt_sec <= 48 * 3600:
        return best_pos

    geom = event_doc.get("geometry") or {}
    coords = geom.get("coordinates") or [0.0, 0.0]
    raw_upd = event_doc.get("updatedTime") or event_doc.get("startTime") or target_time
    if isinstance(raw_upd, datetime):
        upd_dt = raw_upd.replace(tzinfo=timezone.utc) if raw_upd.tzinfo is None else raw_upd.astimezone(timezone.utc)
    else:
        upd_dt = target_time
    return float(coords[1]), wrap_lon_180(float(coords[0])), upd_dt


def load_active_cyclone_seeds(
    *,
    mongodb_uri: str,
    mongodb_db: str,
    init_time: datetime,
    lookback_hours: int = 96,
) -> list[ActiveCycloneSeed]:
    """Queries MongoDB `events` for active tropical cyclones to seed the vortex tracker."""
    cutoff = init_time.astimezone(timezone.utc) - timedelta(hours=lookback_hours)
    client: MongoClient[dict[str, Any]] = MongoClient(mongodb_uri, serverSelectionTimeoutMS=15_000)
    try:
        coll = client[mongodb_db][EVENTS_COLLECTION]
        cursor = coll.find(
            {
                "type": "cyclone",
                "$or": [
                    {"props.status": {"$nin": ["ended", "closed"]}},
                    {"updatedTime": {"$gte": cutoff}},
                ],
            }
        ).sort("updatedTime", DESCENDING)

        seeds: list[ActiveCycloneSeed] = []
        for doc in cursor:
            source = str(doc.get("source", ""))
            source_id = str(doc.get("sourceId", ""))
            if not source or not source_id:
                continue
            lat, lon, seed_t = _extract_seed_position_at_time(doc, init_time)
            seeds.append(
                ActiveCycloneSeed(
                    event_id=f"{source}:{source_id}",
                    source=source,
                    source_id=source_id,
                    storm_name=str(doc.get("title", source_id)),
                    seed_lat=lat,
                    seed_lon=lon,
                    seed_time=seed_t,
                )
            )
        return seeds
    finally:
        client.close()


def upsert_cyclone_forecast(
    *,
    mongodb_uri: str,
    mongodb_db: str,
    forecast_doc: dict[str, Any],
    sync_event_props: bool = True,
) -> None:
    """Stores a model cyclone track forecast in `cyclone_forecasts` and mirrors latest onto `events.props.modelTracks`."""
    client: MongoClient[dict[str, Any]] = MongoClient(mongodb_uri, serverSelectionTimeoutMS=15_000)
    try:
        db = client[mongodb_db]
        fc_coll = db[CYCLONE_FORECASTS_COLLECTION]
        fc_coll.create_index(
            [("eventId", ASCENDING), ("model", ASCENDING), ("initTime", DESCENDING)],
            unique=True,
            name="idx_cyclone_fc_event_model_init_unique",
        )
        fc_coll.create_index([("initTime", DESCENDING)], name="idx_cyclone_fc_initTime")

        fc_coll.update_one(
            {
                "eventId": forecast_doc["eventId"],
                "model": forecast_doc["model"],
                "initTime": forecast_doc["initTime"],
            },
            {"$set": forecast_doc},
            upsert=True,
        )

        if sync_event_props and ":" in forecast_doc["eventId"]:
            src, src_id = forecast_doc["eventId"].split(":", 1)
            # Gather latest forecast per model for this cyclone
            latest_by_model: dict[str, dict[str, Any]] = {}
            for row in fc_coll.find({"eventId": forecast_doc["eventId"]}).sort("initTime", DESCENDING):
                m = str(row.get("model", ""))
                if m and m not in latest_by_model:
                    init_dt = row.get("initTime")
                    init_iso = (
                        init_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        if isinstance(init_dt, datetime)
                        else str(init_dt)
                    )
                    latest_by_model[m] = {
                        "model": m,
                        "initTime": init_iso,
                        "runId": row.get("runId"),
                        "lostAtLeadH": row.get("lostAtLeadH"),
                        "points": row.get("points", []),
                    }

            if latest_by_model:
                model_tracks = [latest_by_model[m] for m in ("gfs", "ifs", "aifs") if m in latest_by_model]
                db[EVENTS_COLLECTION].update_one(
                    {"source": src, "sourceId": src_id},
                    {"$set": {"props.modelTracks": model_tracks}},
                )
    finally:
        client.close()


def run_cyclone_tracker_for_model(
    *,
    adapter: ModelAdapter,
    cycle: ModelCycle,
    mongodb_uri: str,
    mongodb_db: str,
    max_hour: int = 120,
    context: RunFetchContext | None = None,
    seeds: Sequence[ActiveCycloneSeed] | None = None,
) -> list[dict[str, Any]]:
    """
    Runs the 0.25-degree MSLP vortex tracker for one model cycle across all active
    cyclones in MongoDB (or provided seeds) and persists tracks to `cyclone_forecasts`.
    """
    active_seeds = (
        list(seeds)
        if seeds is not None
        else load_active_cyclone_seeds(
            mongodb_uri=mongodb_uri,
            mongodb_db=mongodb_db,
            init_time=cycle.run_time,
        )
    )
    if not active_seeds:
        logger.info("No active cyclones in MongoDB to track for %s %s", adapter.model_id, cycle.run_id)
        return []

    track_leads = list(range(0, max_hour + 1, 6))
    mslp_by_lead_hpa: dict[int, np.ndarray] = {}

    with requests.Session() as session:
        for lh in track_leads:
            try:
                mslp_pa = adapter.fetch_mslp_0p25_pa(session, cycle, lh, context=context)
                mslp_by_lead_hpa[lh] = (mslp_pa / np.float32(100.0)).astype(np.float32, copy=False)
            except Exception as exc:
                logger.warning(
                    "Could not fetch 0.25° MSLP for %s %s +%dh: %s",
                    adapter.model_id,
                    cycle.run_id,
                    lh,
                    exc,
                )

    results: list[dict[str, Any]] = []
    now_utc = datetime.now(timezone.utc)
    canonical_model = normalize_model_id(adapter.model_id)

    for seed in active_seeds:
        tracked = track_vortex_sequence(
            mslp_by_lead_hpa,
            seed.seed_lat,
            seed.seed_lon,
            lead_hours=track_leads,
        )
        doc = {
            "eventId": seed.event_id,
            "stormName": seed.storm_name,
            "model": canonical_model,
            "initTime": cycle.run_time,
            "runId": cycle.run_id,
            "seedLat": round(seed.seed_lat, 3),
            "seedLon": round(seed.seed_lon, 3),
            "points": [pt.to_dict() for pt in tracked.points],
            "lostAtLeadH": tracked.lost_at_lead_h,
            "updatedAt": now_utc,
        }
        upsert_cyclone_forecast(
            mongodb_uri=mongodb_uri,
            mongodb_db=mongodb_db,
            forecast_doc=doc,
            sync_event_props=True,
        )
        results.append(doc)
        logger.info(
            "Tracked cyclone %s with %s %s: %d points (lostAtLeadH=%s)",
            seed.storm_name,
            canonical_model,
            cycle.run_id,
            len(tracked.points),
            tracked.lost_at_lead_h,
        )

    return results
