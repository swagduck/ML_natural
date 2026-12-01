from __future__ import annotations

import csv
import io
import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import numpy as np
import requests
from pymongo import ASCENDING, MongoClient

from .config import DEFAULT_IBTRACS_ACTIVE_URL, mask_mongo_uri
from .cyclone_tracker import CYCLONE_FORECASTS_COLLECTION, EVENTS_COLLECTION, haversine_km, wrap_lon_180
from .models.base import request_with_retry

logger = logging.getLogger("pipeline.cyclone_verify")

CYCLONE_VERIFICATION_COLLECTION = "cyclone_verification"


@dataclass(frozen=True)
class ObservedTrackFix:
    time: datetime
    lat: float
    lon: float
    source: str       # "gdacs" | "ibtracs"
    truth_level: str  # "provisional" | "final"
    storm_name: str = ""
    sid: str = ""


def parse_ibtracs_csv(csv_text: str) -> dict[str, list[ObservedTrackFix]]:
    """
    Parses official NOAA NCEI IBTrACS v04r01 CSV text into observed track fixes keyed by SID.
    Skips the units sub-header row (row 2) and non-numeric lat/lon rows.
    """
    reader = csv.DictReader(io.StringIO(csv_text))
    by_sid: dict[str, list[ObservedTrackFix]] = defaultdict(list)

    for row in reader:
        sid = (row.get("SID") or "").strip()
        if not sid or sid == " ":
            continue
        iso_raw = (row.get("ISO_TIME") or "").strip()
        lat_raw = (row.get("LAT") or "").strip()
        lon_raw = (row.get("LON") or "").strip()
        if not iso_raw or not lat_raw or not lon_raw:
            continue
        try:
            dt = datetime.strptime(iso_raw, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            lat = float(lat_raw)
            lon = wrap_lon_180(float(lon_raw))
        except ValueError:
            continue

        by_sid[sid].append(
            ObservedTrackFix(
                time=dt,
                lat=lat,
                lon=lon,
                source="ibtracs",
                truth_level="final",
                storm_name=(row.get("NAME") or "").strip(),
                sid=sid,
            )
        )

    return dict(by_sid)


def fetch_ibtracs_active_tracks(
    url: str = DEFAULT_IBTRACS_ACTIVE_URL,
    *,
    session: requests.Session | None = None,
) -> dict[str, list[ObservedTrackFix]]:
    """Fetches NOAA NCEI IBTrACS v04r01 ACTIVE CSV for final best-track verification."""
    own_session = session is None
    sess = session or requests.Session()
    try:
        resp = request_with_retry(sess, "GET", url, timeout=25.0, max_retries=2)
        if resp.status_code != 200:
            logger.info("IBTrACS CSV returned HTTP %s; skipping final track truth", resp.status_code)
            return {}
        return parse_ibtracs_csv(resp.text)
    except Exception as exc:
        logger.info("Could not fetch IBTrACS CSV (%s); continuing with provisional GDACS truth", exc)
        return {}
    finally:
        if own_session:
            sess.close()


def extract_gdacs_observed_fixes(event_doc: dict[str, Any]) -> list[ObservedTrackFix]:
    """Extracts provisional observed (non-forecast) cyclone positions from a MongoDB event doc."""
    fixes: list[ObservedTrackFix] = []
    props = event_doc.get("props") or {}
    name = str(event_doc.get("title", ""))

    for pt in props.get("timeline") or []:
        if pt.get("forecast"):
            continue
        coords = pt.get("coordinates")
        raw_t = pt.get("time")
        if not coords or len(coords) < 2 or not raw_t:
            continue
        try:
            dt = (
                raw_t.astimezone(timezone.utc)
                if isinstance(raw_t, datetime)
                else datetime.fromisoformat(str(raw_t).replace("Z", "+00:00")).astimezone(timezone.utc)
            )
            fixes.append(
                ObservedTrackFix(
                    time=dt,
                    lat=float(coords[1]),
                    lon=wrap_lon_180(float(coords[0])),
                    source="gdacs",
                    truth_level="provisional",
                    storm_name=name,
                )
            )
        except Exception:
            continue

    # Also include the event's latest observed geometry position
    geom = event_doc.get("geometry") or {}
    coords = geom.get("coordinates")
    upd = event_doc.get("updatedTime")
    if coords and len(coords) >= 2 and isinstance(upd, datetime):
        upd_utc = upd.replace(tzinfo=timezone.utc) if upd.tzinfo is None else upd.astimezone(timezone.utc)
        fixes.append(
            ObservedTrackFix(
                time=upd_utc,
                lat=float(coords[1]),
                lon=wrap_lon_180(float(coords[0])),
                source="gdacs",
                truth_level="provisional",
                storm_name=name,
            )
        )

    return fixes


def match_observed_fix(
    valid_time: datetime,
    fixes: Sequence[ObservedTrackFix],
    *,
    max_time_diff_hours: float = 3.0,
) -> ObservedTrackFix | None:
    """Returns the observed fix closest in time to valid_time within max_time_diff_hours."""
    vt = valid_time.astimezone(timezone.utc)
    best: ObservedTrackFix | None = None
    best_sec = max_time_diff_hours * 3600.0 + 1.0
    for fix in fixes:
        diff = abs((fix.time.astimezone(timezone.utc) - vt).total_seconds())
        if diff <= max_time_diff_hours * 3600.0 and diff < best_sec:
            best_sec = diff
            best = fix
    return best


def compute_track_errors(
    forecasts: Sequence[dict[str, Any]],
    observed_by_event: dict[str, Sequence[ObservedTrackFix]],
    *,
    truth_level: str,
    truth_source: str,
    now_utc: datetime | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], dict[int, float]]]:
    """
    Computes great-circle track errors (km) per forecast point and aggregates mean/median
    error per (model, leadHour, truthLevel).
    Returns:
      - aggregate verification documents for `cyclone_verification`
      - per-forecast error map keyed by (eventId, model, runId) -> {leadH: errorKm}
    """
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    grouped_errors: dict[tuple[str, int], list[float]] = defaultdict(list)
    grouped_storms: dict[tuple[str, int], set[str]] = defaultdict(set)
    grouped_periods: dict[tuple[str, int], list[datetime]] = defaultdict(list)
    per_forecast_errors: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)

    for fc in forecasts:
        event_id = str(fc.get("eventId", ""))
        model = str(fc.get("model", ""))
        run_id = str(fc.get("runId", ""))
        init_raw = fc.get("initTime")
        if not event_id or not model or not isinstance(init_raw, datetime):
            continue
        init_dt = init_raw.replace(tzinfo=timezone.utc) if init_raw.tzinfo is None else init_raw.astimezone(timezone.utc)
        fixes = observed_by_event.get(event_id) or []
        if not fixes:
            continue

        for pt in fc.get("points") or []:
            lead_h = int(pt.get("leadH", -1))
            if lead_h < 0:
                continue
            valid_dt = init_dt + timedelta(hours=lead_h)
            matched = match_observed_fix(valid_dt, fixes)
            if matched is None:
                continue

            err_km = haversine_km(float(pt["lat"]), float(pt["lon"]), matched.lat, matched.lon)
            grouped_errors[(model, lead_h)].append(err_km)
            grouped_storms[(model, lead_h)].add(event_id)
            grouped_periods[(model, lead_h)].append(valid_dt)
            per_forecast_errors[(event_id, model, run_id)][lead_h] = round(err_km, 1)

    agg_docs: list[dict[str, Any]] = []
    for (model, lead_h), errs in sorted(grouped_errors.items()):
        if not errs:
            continue
        arr = np.asarray(errs, dtype=np.float64)
        periods = grouped_periods[(model, lead_h)]
        storms = sorted(grouped_storms[(model, lead_h)])
        agg_docs.append(
            {
                "model": model,
                "leadHour": lead_h,
                "truthLevel": truth_level,
                "truthSource": truth_source,
                "meanErrorKm": round(float(np.mean(arr)), 1),
                "medianErrorKm": round(float(np.median(arr)), 1),
                "n": len(errs),
                "nStorms": len(storms),
                "stormIds": storms,
                "periodStart": min(periods),
                "periodEnd": max(periods),
                "updatedAt": now,
            }
        )

    return agg_docs, dict(per_forecast_errors)


def _match_ibtracs_to_event(
    event_doc: dict[str, Any],
    ibtracs_by_sid: dict[str, list[ObservedTrackFix]],
) -> list[ObservedTrackFix]:
    """Associates an IBTrACS storm series with a MongoDB cyclone event by proximity + name/time."""
    if not ibtracs_by_sid:
        return []
    title_upper = str(event_doc.get("title", "")).upper()
    geom_coords = (event_doc.get("geometry") or {}).get("coordinates") or [0.0, 0.0]
    ev_lat, ev_lon = float(geom_coords[1]), wrap_lon_180(float(geom_coords[0]))
    upd = event_doc.get("updatedTime") or event_doc.get("startTime")
    if isinstance(upd, datetime):
        ev_time = upd.replace(tzinfo=timezone.utc) if upd.tzinfo is None else upd.astimezone(timezone.utc)
    else:
        ev_time = datetime.now(timezone.utc)

    best_fixes: list[ObservedTrackFix] = []
    best_dist = 450.0
    for fixes in ibtracs_by_sid.values():
        if not fixes:
            continue
        # Match by storm name if non-empty & non-UNNAMED, else check proximity near event time
        sname = fixes[0].storm_name.upper()
        name_match = bool(sname and sname != "UNNAMED" and sname in title_upper)
        for fx in fixes:
            dt_h = abs((fx.time - ev_time).total_seconds()) / 3600.0
            if dt_h > 72.0:
                continue
            d_km = haversine_km(ev_lat, ev_lon, fx.lat, fx.lon)
            effective_dist = d_km * (0.5 if name_match else 1.0)
            if effective_dist < best_dist:
                best_dist = effective_dist
                best_fixes = fixes
    return best_fixes


def run_cyclone_verification(
    *,
    mongodb_uri: str,
    mongodb_db: str,
    fetch_ibtracs: bool = True,
) -> dict[str, Any]:
    """
    Verifies all stored `cyclone_forecasts` against GDACS provisional observed tracks
    and (when available) NOAA NCEI IBTrACS final best tracks, storing results
    idempotently in MongoDB `cyclone_verification` and attaching errors onto forecast points.
    """
    logger.info(
        "Running cyclone track verification (%s / db=%s)",
        mask_mongo_uri(mongodb_uri),
        mongodb_db,
    )
    ibtracs_by_sid = fetch_ibtracs_active_tracks() if fetch_ibtracs else {}

    client: MongoClient[dict[str, Any]] = MongoClient(mongodb_uri, serverSelectionTimeoutMS=15_000)
    try:
        db = client[mongodb_db]
        fc_coll = db[CYCLONE_FORECASTS_COLLECTION]
        ev_coll = db[EVENTS_COLLECTION]
        ver_coll = db[CYCLONE_VERIFICATION_COLLECTION]

        ver_coll.create_index(
            [("model", ASCENDING), ("leadHour", ASCENDING), ("truthLevel", ASCENDING)],
            unique=True,
            name="idx_cyclone_ver_model_lead_level_unique",
        )

        forecasts = list(fc_coll.find({}))
        if not forecasts:
            return {"provisionalRecords": 0, "finalRecords": 0, "forecastsEvaluated": 0}

        event_ids = sorted({str(fc.get("eventId", "")) for fc in forecasts if fc.get("eventId")})
        prov_obs: dict[str, list[ObservedTrackFix]] = {}
        final_obs: dict[str, list[ObservedTrackFix]] = {}

        for eid in event_ids:
            if ":" not in eid:
                continue
            src, src_id = eid.split(":", 1)
            ev_doc = ev_coll.find_one({"source": src, "sourceId": src_id})
            if not ev_doc:
                continue
            gdacs_fixes = extract_gdacs_observed_fixes(ev_doc)
            if gdacs_fixes:
                prov_obs[eid] = gdacs_fixes
            ib_fixes = _match_ibtracs_to_event(ev_doc, ibtracs_by_sid)
            if ib_fixes:
                final_obs[eid] = ib_fixes

        prov_docs, prov_err_map = compute_track_errors(
            forecasts,
            prov_obs,
            truth_level="provisional",
            truth_source="GDACS observed track (provisional)",
        )
        final_docs, final_err_map = compute_track_errors(
            forecasts,
            final_obs,
            truth_level="final",
            truth_source="NOAA NCEI IBTrACS v04r01 (final)",
        )

        all_docs = prov_docs + final_docs
        current_keys: set[tuple[str, int, str]] = set()
        for doc in all_docs:
            key = (doc["model"], int(doc["leadHour"]), doc["truthLevel"])
            current_keys.add(key)
            ver_coll.update_one(
                {
                    "model": doc["model"],
                    "leadHour": doc["leadHour"],
                    "truthLevel": doc["truthLevel"],
                },
                {"$set": doc},
                upsert=True,
            )

        # Attach errorKm onto matching points in cyclone_forecasts + events.props.modelTracks
        for fc in forecasts:
            eid = str(fc.get("eventId", ""))
            model = str(fc.get("model", ""))
            run_id = str(fc.get("runId", ""))
            err_by_lead = final_err_map.get((eid, model, run_id)) or prov_err_map.get((eid, model, run_id))
            truth_lvl = "final" if (eid, model, run_id) in final_err_map else "provisional"
            if not err_by_lead:
                continue
            updated_points = []
            for pt in fc.get("points") or []:
                pt_copy = dict(pt)
                lh = int(pt_copy.get("leadH", -1))
                if lh in err_by_lead:
                    pt_copy["errorKm"] = err_by_lead[lh]
                    pt_copy["errorTruthLevel"] = truth_lvl
                updated_points.append(pt_copy)
            fc_coll.update_one({"_id": fc["_id"]}, {"$set": {"points": updated_points}})

        # Refresh events.props.modelTracks with verified errors
        for eid in event_ids:
            if ":" not in eid:
                continue
            src, src_id = eid.split(":", 1)
            latest_by_model: dict[str, dict[str, Any]] = {}
            for row in fc_coll.find({"eventId": eid}).sort("initTime", -1):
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
                ev_coll.update_one(
                    {"source": src, "sourceId": src_id},
                    {"$set": {"props.modelTracks": model_tracks}},
                )

        summary = {
            "provisionalRecords": len(prov_docs),
            "finalRecords": len(final_docs),
            "forecastsEvaluated": len(forecasts),
        }
        logger.info("Cyclone track verification complete: %s", summary)
        return summary
    finally:
        client.close()
