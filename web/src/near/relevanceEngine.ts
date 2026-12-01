import {
  WEATHER_MODEL_CATALOG,
  type EventSeverity,
  type EventType,
  type SerializedEvent,
  type WeatherModelId,
} from '@disaster-globe/shared';
import { getEventKey } from '../globeConfig';
import {
  bearingToCompass,
  closestApproachToPolyline,
  distanceKm,
  initialBearingDeg,
  isWithinRoughBox,
  validateCoordinates,
  type CompassDirection,
  type PolylineVertex,
} from './geo';
import { NEAR_I18N, type NearLocale } from './i18n';
import {
  ALERT_LEVEL_ORDER,
  CYCLONE_RULES,
  DEFAULT_RADIUS_KM,
  computeHazardAlertLevel,
  getCycloneTrackRadiusKm,
  getRelevantRadiusKm,
  type HazardAlertLevel,
} from './relevanceConfig';

export interface LocalWeatherAtTime {
  windMs?: number | null;
  pressureHpa?: number | null;
  tempC?: number | null;
}

export type LocalWeatherAtTimeSampler = (
  lat: number,
  lon: number,
  validTimeMs: number,
) => LocalWeatherAtTime | null;

export interface CycloneTrackApproachInfo {
  /** 'official' or WeatherModelId ('gfs' | 'ifs' | 'aifs') */
  sourceId: 'official' | WeatherModelId;
  label: string;
  color: string;
  distanceKm: number;
  lat: number;
  lon: number;
  timeMs: number | null;
  leadH: number | null;
  withinTrackRadius: boolean;
  localWeather: LocalWeatherAtTime | null;
}

export interface NearbyHazard {
  key: string;
  event: SerializedEvent;
  type: EventType;
  severity: EventSeverity;
  /** Distance from user to the event's current reported coordinates (km) */
  distanceKm: number;
  /** Minimum of current distance and (for cyclones) 120 h forecast closest approach */
  effectiveDistanceKm: number;
  relevantRadiusKm: number;
  bearingDeg: number;
  compass: CompassDirection;
  ageMs: number;
  level: HazardAlertLevel;
  summaryLine: string;
  /** Populated for tropical cyclones when track data is available */
  cyclone?: {
    currentDistanceKm: number;
    pastClosestKm: number | null;
    approaches: CycloneTrackApproachInfo[];
    closestForecastApproach: CycloneTrackApproachInfo | null;
  };
}

export interface NearbySummaryCounts {
  total: number;
  close: number;
  watch: number;
  info: number;
}

export interface NearbyReport {
  hazards: NearbyHazard[];
  counts: NearbySummaryCounts;
  radiusKm: number;
  evaluatedCount: number;
  computeMs: number;
}

export interface EvaluateOptions {
  radiusKm?: number;
  locale?: NearLocale;
  nowMs?: number;
  sampleWeatherAtTime?: LocalWeatherAtTimeSampler;
}

const HORIZON_MS = CYCLONE_RULES.forecastHorizonHours * 3_600_000;
const CYCLONE_PREFILTER_EXTRA_KM = 3400; // Fast prefilter allowance for 5-day storm motion

function buildOfficialForecastVertices(event: SerializedEvent, nowMs: number): PolylineVertex[] {
  const vertices: PolylineVertex[] = [];
  const timeline = event.props?.timeline;

  if (timeline && timeline.length > 0) {
    for (const pt of timeline) {
      if (!pt.forecast) continue;
      const [lon, lat] = pt.coordinates;
      if (!validateCoordinates(lat, lon)) continue;
      const tMs = pt.time ? Date.parse(pt.time) : NaN;
      const validTimeMs = Number.isFinite(tMs) ? tMs : null;
      if (validTimeMs !== null && validTimeMs - nowMs > HORIZON_MS + 3_600_000) {
        continue;
      }
      const leadH = validTimeMs !== null ? Math.max(0, (validTimeMs - nowMs) / 3_600_000) : null;
      vertices.push({ lat, lon, timeMs: validTimeMs, leadH });
    }
    if (vertices.length > 0) {
      return vertices;
    }
  }

  const coords = event.forecastTrack?.coordinates;
  if (!coords || coords.length === 0) {
    return vertices;
  }

  const baseMs = Date.parse(event.updatedTime) || Date.parse(event.startTime) || nowMs;
  const totalPts = coords.length;
  for (let i = 0; i < totalPts; i++) {
    const [lon, lat] = coords[i];
    if (!validateCoordinates(lat, lon)) continue;
    // Estimate evenly spaced 12h intervals up to 120h when explicit timestamps are absent
    const estLeadH = Math.min(CYCLONE_RULES.forecastHorizonHours, i * 12);
    vertices.push({
      lat,
      lon,
      timeMs: baseMs + estLeadH * 3_600_000,
      leadH: estLeadH,
    });
  }
  return vertices;
}

function buildPastTrackVertices(event: SerializedEvent): PolylineVertex[] {
  const coords = event.track?.coordinates;
  if (!coords || coords.length === 0) return [];
  const vertices: PolylineVertex[] = [];
  for (const [lon, lat] of coords) {
    if (validateCoordinates(lat, lon)) {
      vertices.push({ lat, lon });
    }
  }
  return vertices;
}

/**
 * Pure, zero-network hazard relevance evaluator.
 * Uses a fast spatial bounding-box prefilter before exact spherical distance
 * and 3D unit-sphere polyline closest-approach calculations.
 */
export function evaluateNearbyHazards(
  events: readonly SerializedEvent[],
  userLat: number,
  userLon: number,
  options: EvaluateOptions = {},
): NearbyReport {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const radiusKm = options.radiusKm ?? DEFAULT_RADIUS_KM;
  const locale = options.locale ?? 'en';
  const strings = NEAR_I18N[locale];
  const nowMs = options.nowMs ?? Date.now();

  if (!validateCoordinates(userLat, userLon)) {
    return {
      hazards: [],
      counts: { total: 0, close: 0, watch: 0, info: 0 },
      radiusKm,
      evaluatedCount: events.length,
      computeMs: 0,
    };
  }

  const hazards: NearbyHazard[] = [];
  const cycloneTrackRadiusKm = getCycloneTrackRadiusKm(radiusKm);

  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    const coords = ev.geometry?.coordinates;
    if (!coords || coords.length < 2) continue;
    const evLon = coords[0];
    const evLat = coords[1];
    if (!validateCoordinates(evLat, evLon)) continue;

    const relevantRadiusKm = getRelevantRadiusKm(ev.type, radiusKm, ev.magnitude);

    // Fast O(1) spatial prefilter before trigonometric haversine / polyline tests
    const prefilterKm =
      ev.type === 'cyclone'
        ? Math.max(relevantRadiusKm, cycloneTrackRadiusKm) + CYCLONE_PREFILTER_EXTRA_KM
        : relevantRadiusKm;

    if (!isWithinRoughBox(userLat, userLon, evLat, evLon, prefilterKm)) {
      continue;
    }

    const currDistKm = distanceKm(userLat, userLon, evLat, evLon);
    let effectiveDistKm = currDistKm;
    let isRelevant = currDistKm <= relevantRadiusKm;
    let cycloneDetail: NearbyHazard['cyclone'] | undefined;

    if (ev.type === 'cyclone') {
      const approaches: CycloneTrackApproachInfo[] = [];

      // 1. Official forecast track closest approach (next 120 h)
      const officialVerts = buildOfficialForecastVertices(ev, nowMs);
      if (officialVerts.length > 0) {
        const appr = closestApproachToPolyline(userLat, userLon, officialVerts);
        if (appr) {
          const within = appr.distanceKm <= cycloneTrackRadiusKm;
          const localWeather =
            within && appr.timeMs !== null && options.sampleWeatherAtTime
              ? options.sampleWeatherAtTime(userLat, userLon, appr.timeMs)
              : null;
          approaches.push({
            sourceId: 'official',
            label: strings.cycloneOfficial,
            color: '#f8fafc',
            distanceKm: appr.distanceKm,
            lat: appr.lat,
            lon: appr.lon,
            timeMs: appr.timeMs,
            leadH: appr.leadH,
            withinTrackRadius: within,
            localWeather,
          });
        }
      }

      // 2. Per-model vortex tracks (GFS / IFS / AIFS, next 120 h)
      const modelTracks = ev.props?.modelTracks;
      if (modelTracks && modelTracks.length > 0) {
        for (const tr of modelTracks) {
          const initMs = Date.parse(tr.initTime);
          const verts: PolylineVertex[] = [];
          for (const pt of tr.points) {
            if (pt.leadH > CYCLONE_RULES.forecastHorizonHours) continue;
            if (!validateCoordinates(pt.lat, pt.lon)) continue;
            const tMs = Number.isFinite(initMs) ? initMs + pt.leadH * 3_600_000 : NaN;
            verts.push({
              lat: pt.lat,
              lon: pt.lon,
              timeMs: Number.isFinite(tMs) ? tMs : null,
              leadH: pt.leadH,
            });
          }
          if (verts.length === 0) continue;
          const appr = closestApproachToPolyline(userLat, userLon, verts);
          if (!appr) continue;
          const desc = WEATHER_MODEL_CATALOG[tr.model];
          const within = appr.distanceKm <= cycloneTrackRadiusKm;
          const localWeather =
            (within || currDistKm <= relevantRadiusKm) &&
            appr.timeMs !== null &&
            options.sampleWeatherAtTime
              ? options.sampleWeatherAtTime(userLat, userLon, appr.timeMs)
              : null;
          approaches.push({
            sourceId: tr.model,
            label: desc?.shortLabel ?? tr.model.toUpperCase(),
            color: desc?.color ?? '#38bdf8',
            distanceKm: appr.distanceKm,
            lat: appr.lat,
            lon: appr.lon,
            timeMs: appr.timeMs,
            leadH: appr.leadH,
            withinTrackRadius: within,
            localWeather,
          });
        }
      }

      let closestForecastApproach: CycloneTrackApproachInfo | null = null;
      for (const a of approaches) {
        if (a.withinTrackRadius) {
          isRelevant = true;
        }
        if (a.distanceKm < effectiveDistKm) {
          effectiveDistKm = a.distanceKm;
        }
        if (!closestForecastApproach || a.distanceKm < closestForecastApproach.distanceKm) {
          closestForecastApproach = a;
        }
      }

      if (!isRelevant) {
        continue;
      }

      const pastVerts = buildPastTrackVertices(ev);
      const pastAppr =
        pastVerts.length > 0 ? closestApproachToPolyline(userLat, userLon, pastVerts) : null;

      cycloneDetail = {
        currentDistanceKm: currDistKm,
        pastClosestKm: pastAppr ? pastAppr.distanceKm : null,
        approaches,
        closestForecastApproach,
      };
    } else if (!isRelevant) {
      continue;
    }

    const bearingDeg = initialBearingDeg(userLat, userLon, evLat, evLon);
    const compass = bearingToCompass(bearingDeg);
    const startMs = Date.parse(ev.startTime);
    const ageMs = Number.isFinite(startMs) ? Math.max(0, nowMs - startMs) : 0;

    // For cyclones whose track approaches closer than current center, evaluate proximity
    // against track radius when track-triggered, or center radius otherwise
    const levelRadiusKm =
      ev.type === 'cyclone' && effectiveDistKm < currDistKm
        ? cycloneTrackRadiusKm
        : relevantRadiusKm;

    const level = computeHazardAlertLevel({
      type: ev.type,
      severity: ev.severity,
      effectiveDistanceKm: effectiveDistKm,
      relevantRadiusKm: levelRadiusKm,
    });

    const summaryLine = strings.formatSummaryLine({
      type: ev.type,
      magnitude: ev.magnitude,
      title: ev.title,
      distanceKm: currDistKm,
      compass,
      ageMs,
    });

    hazards.push({
      key: getEventKey(ev),
      event: ev,
      type: ev.type,
      severity: ev.severity,
      distanceKm: currDistKm,
      effectiveDistanceKm: effectiveDistKm,
      relevantRadiusKm,
      bearingDeg,
      compass,
      ageMs,
      level,
      summaryLine,
      cyclone: cycloneDetail,
    });
  }

  // Sort strictly by alert level (Close > Watch > Info), then effective distance, then severity
  hazards.sort((a, b) => {
    const levelDiff = ALERT_LEVEL_ORDER[a.level] - ALERT_LEVEL_ORDER[b.level];
    if (levelDiff !== 0) return levelDiff;
    if (Math.abs(a.effectiveDistanceKm - b.effectiveDistanceKm) > 0.01) {
      return a.effectiveDistanceKm - b.effectiveDistanceKm;
    }
    return b.severity - a.severity;
  });

  const counts: NearbySummaryCounts = {
    total: hazards.length,
    close: 0,
    watch: 0,
    info: 0,
  };
  for (const h of hazards) {
    counts[h.level]++;
  }

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  return {
    hazards,
    counts,
    radiusKm,
    evaluatedCount: events.length,
    computeMs: Math.round((t1 - t0) * 100) / 100,
  };
}

/**
 * Diffs newly refreshed hazards against previously seen event keys and returns
 * only NEW events that qualify as Watch or Close.
 */
export function detectNewWatchOrCloseHazards(
  knownEventKeys: ReadonlySet<string>,
  nextHazards: readonly NearbyHazard[],
): NearbyHazard[] {
  const fresh: NearbyHazard[] = [];
  for (const h of nextHazards) {
    if ((h.level === 'close' || h.level === 'watch') && !knownEventKeys.has(h.key)) {
      fresh.push(h);
    }
  }
  return fresh;
}
