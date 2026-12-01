import type {
  AlertLevel,
  CycloneTimelinePoint,
  Event,
  EventProps,
  EventSeverity,
  EventType,
  GeoJsonLineString,
} from '@disaster-globe/shared';
import type { IngestAdapter } from './types.js';
import {
  classifyCycloneCategory,
  fetchJsonWithRetry,
  normalizePointCoordinates,
  type AdapterLogger,
} from './httpRetry.js';

export const GDACS_SOURCE = 'gdacs';

/**
 * Official GDACS GeoJSON Event Search API.
 * Docs: https://www.gdacs.org/gdacsapi/swagger/index.html
 * Endpoint: https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH
 */
export const GDACS_SEARCH_API_URL =
  'https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH';

export type GdacsEventCode = 'EQ' | 'TC' | 'FL' | 'VO' | 'DR' | 'WF';

export const GDACS_EVENT_TYPE_MAP: Record<GdacsEventCode, EventType> = {
  EQ: 'earthquake',
  TC: 'cyclone',
  FL: 'flood',
  VO: 'volcano',
  DR: 'drought',
  WF: 'wildfire',
};

const DEFAULT_LOOKBACK_DAYS: Record<GdacsEventCode, number> = {
  EQ: 7,
  TC: 21,
  FL: 14,
  VO: 60,
  DR: 60,
  WF: 14,
};

export interface GdacsSeverityData {
  severity?: number | null;
  severitytext?: string | null;
  severityunit?: string | null;
}

export interface GdacsAffectedCountry {
  iso2?: string;
  iso3?: string;
  countryname?: string;
}

export interface GdacsFeatureProperties {
  eventtype?: string;
  eventid?: number | string;
  episodeid?: number | string;
  eventname?: string | null;
  name?: string | null;
  description?: string | null;
  htmldescription?: string | null;
  alertlevel?: string | null;
  alertscore?: number | null;
  episodealertlevel?: string | null;
  iscurrent?: string | boolean | null;
  country?: string | null;
  fromdate?: string | null;
  todate?: string | null;
  datemodified?: string | null;
  affectedcountries?: GdacsAffectedCountry[] | null;
  severitydata?: GdacsSeverityData | null;
  population?: { value?: number | null } | number | null;
  populationExposed?: number | null;
  pressure?: number | null;
  minpressure?: number | null;
  url?: {
    geometry?: string | null;
    report?: string | null;
    details?: string | null;
  } | null;
  Class?: string | null;
  forecast?: boolean | string | null;
  polygonlabel?: string | null;
  polygondate?: string | null;
  key?: string | null;
  [key: string]: unknown;
}

export interface GdacsGeoJsonFeature {
  type: 'Feature';
  geometry: {
    type: string;
    coordinates: unknown;
  } | null;
  properties: GdacsFeatureProperties;
}

export interface GdacsFeatureCollection {
  type: 'FeatureCollection';
  features: GdacsGeoJsonFeature[];
}

export interface GdacsAdapterOptions {
  baseUrl?: string;
  eventCodes?: readonly GdacsEventCode[];
  includeCycloneTracks?: boolean;
  maxCycloneTrackFetches?: number;
  maxRetries?: number;
  initialDelayMs?: number;
  maxDelayMs?: number;
  backoffFactor?: number;
  timeoutMs?: number;
  fetchFn?: typeof globalThis.fetch;
  sleepFn?: (ms: number) => Promise<void>;
  logger?: AdapterLogger;
  nowFn?: () => Date;
}

/**
 * Maps GDACS alert levels (green / orange / red) to normalized severity 1-3.
 */
export function mapGdacsAlertLevelToSeverity(alertLevel?: string | null): {
  severity: EventSeverity;
  alertLevel: AlertLevel;
} {
  const normalized = alertLevel?.trim().toLowerCase();
  if (normalized === 'red') {
    return { severity: 3, alertLevel: 'red' };
  }
  if (normalized === 'orange') {
    return { severity: 2, alertLevel: 'orange' };
  }
  return { severity: 1, alertLevel: 'green' };
}

function parseGdacsUtcDate(raw?: string | null): Date | null {
  if (!raw || !raw.trim()) {
    return null;
  }
  const trimmed = raw.trim();
  const hasTimezone = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(trimmed);
  const isoCandidate = hasTimezone ? trimmed : `${trimmed}Z`;
  const ms = Date.parse(isoCandidate);
  if (Number.isNaN(ms)) {
    return null;
  }
  return new Date(ms);
}

function stripHtml(text: string): string {
  return text
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function extractNumberFromPattern(text: string | null | undefined, pattern: RegExp): number | undefined {
  if (!text) {
    return undefined;
  }
  const match = text.match(pattern);
  if (!match?.[1]) {
    return undefined;
  }
  const parsed = Number(match[1].replace(/,/g, ''));
  return Number.isFinite(parsed) ? parsed : undefined;
}

function parsePopulationExposed(props: GdacsFeatureProperties): number | undefined {
  if (typeof props.populationExposed === 'number' && Number.isFinite(props.populationExposed)) {
    return Math.round(props.populationExposed);
  }
  if (typeof props.population === 'number' && Number.isFinite(props.population)) {
    return Math.round(props.population);
  }
  if (
    props.population &&
    typeof props.population === 'object' &&
    typeof props.population.value === 'number' &&
    Number.isFinite(props.population.value)
  ) {
    return Math.round(props.population.value);
  }

  const combinedText = `${props.severitydata?.severitytext ?? ''} ${props.htmldescription ?? ''}`;
  const millionMatch = combinedText.match(/([\d.,]+)\s*million\s+(?:people|persons|population)/i);
  if (millionMatch?.[1]) {
    const val = Number(millionMatch[1].replace(/,/g, ''));
    if (Number.isFinite(val)) {
      return Math.round(val * 1_000_000);
    }
  }
  const thousandMatch = combinedText.match(/([\d.,]+)\s*thousand\s+(?:people|persons|population)/i);
  if (thousandMatch?.[1]) {
    const val = Number(thousandMatch[1].replace(/,/g, ''));
    if (Number.isFinite(val)) {
      return Math.round(val * 1_000);
    }
  }
  return extractNumberFromPattern(
    combinedText,
    /([\d,]+)\s+(?:people|persons|exposed|affected)/i,
  );
}

function extractCountry(props: GdacsFeatureProperties): string | undefined {
  if (props.country?.trim()) {
    return props.country.trim();
  }
  if (Array.isArray(props.affectedcountries) && props.affectedcountries.length > 0) {
    const names = props.affectedcountries
      .map((item) => item.countryname?.trim())
      .filter((name): name is string => Boolean(name));
    if (names.length > 0) {
      return Array.from(new Set(names)).join(', ');
    }
  }
  return undefined;
}

function toWindKnots(value: number, unit?: string | null): number | undefined {
  if (!Number.isFinite(value) || value <= 0) {
    return undefined;
  }
  const u = unit?.trim().toLowerCase() ?? '';
  if (u === 'km/h' || u === 'kmh' || u === 'kph') {
    return Math.round((value / 1.852) * 10) / 10;
  }
  if (u === 'mph') {
    return Math.round((value / 1.15078) * 10) / 10;
  }
  if (u === 'kt' || u === 'kts' || u === 'kn' || u === 'knots') {
    return Math.round(value * 10) / 10;
  }
  if (u === 'm/s') {
    return Math.round(value * 1.94384 * 10) / 10;
  }
  return undefined;
}

function toAreaKm2(value: number, unit?: string | null): number | undefined {
  if (!Number.isFinite(value) || value <= 0) {
    return undefined;
  }
  const u = unit?.trim().toLowerCase() ?? '';
  if (u === 'ha' || u === 'hectares') {
    return Math.round((value / 100) * 100) / 100;
  }
  if (u === 'km2' || u === 'km²' || u === 'sq km') {
    return Math.round(value * 100) / 100;
  }
  if (u === 'acres') {
    return Math.round(value * 0.00404686 * 100) / 100;
  }
  return undefined;
}

function appendUniqueCoord(
  target: Array<[number, number]>,
  coord: [number, number],
): void {
  const prev = target[target.length - 1];
  if (!prev || prev[0] !== coord[0] || prev[1] !== coord[1]) {
    target.push(coord);
  }
}

export interface ExtractedCycloneTracks {
  track?: GeoJsonLineString;
  forecastTrack?: GeoJsonLineString;
  timeline?: CycloneTimelinePoint[];
  pressureHpa?: number;
}

/**
 * Extracts past track, forecast track, and timeline points from a GDACS TC
 * Polygons/getgeometry FeatureCollection.
 */
export function extractGdacsCycloneTracks(
  geometryCollection: GdacsFeatureCollection,
): ExtractedCycloneTracks {
  if (!geometryCollection || !Array.isArray(geometryCollection.features)) {
    return {};
  }

  const pastCoords: Array<[number, number]> = [];
  const forecastCoords: Array<[number, number]> = [];
  const timeline: CycloneTimelinePoint[] = [];
  let minPressure: number | undefined;

  const lineFeatures = geometryCollection.features
    .filter(
      (f) =>
        f.geometry?.type === 'LineString' &&
        Array.isArray(f.geometry.coordinates) &&
        (f.properties?.Class?.startsWith('Line_') ?? true),
    )
    .sort((a, b) => {
      const idxA = Number((a.properties?.Class ?? '').match(/(\d+)$/)?.[1] ?? 0);
      const idxB = Number((b.properties?.Class ?? '').match(/(\d+)$/)?.[1] ?? 0);
      return idxA - idxB;
    });

  for (const feature of lineFeatures) {
    const rawCoords = feature.geometry?.coordinates as unknown[];
    const isForecast =
      feature.properties?.forecast === true ||
      String(feature.properties?.forecast).toLowerCase() === 'true';
    const target = isForecast ? forecastCoords : pastCoords;

    for (const pair of rawCoords) {
      if (Array.isArray(pair) && pair.length >= 2) {
        const normalized = normalizePointCoordinates(pair[0], pair[1]);
        if (normalized) {
          appendUniqueCoord(target, normalized);
        }
      }
    }

    const pressure =
      typeof feature.properties?.pressure === 'number' &&
      Number.isFinite(feature.properties.pressure)
        ? feature.properties.pressure
        : undefined;
    if (pressure !== undefined && (minPressure === undefined || pressure < minPressure)) {
      minPressure = pressure;
    }
  }

  // Extract ordered track timeline markers from Point_Polygon_Point_* features
  const pointFeatures = geometryCollection.features
    .filter((f) => f.properties?.Class?.startsWith('Point_Polygon_Point_'))
    .sort((a, b) => {
      const idxA = Number((a.properties?.Class ?? '').match(/(\d+)$/)?.[1] ?? 0);
      const idxB = Number((b.properties?.Class ?? '').match(/(\d+)$/)?.[1] ?? 0);
      return idxA - idxB;
    });

  const pastCount = pastCoords.length;

  for (let i = 0; i < pointFeatures.length; i++) {
    const pf = pointFeatures[i];
    let coord: [number, number] | null = null;

    if (pf.geometry?.type === 'Point' && Array.isArray(pf.geometry.coordinates)) {
      coord = normalizePointCoordinates(pf.geometry.coordinates[0], pf.geometry.coordinates[1]);
    } else if (pf.geometry?.type === 'Polygon' && Array.isArray(pf.geometry.coordinates)) {
      const ring = pf.geometry.coordinates[0];
      if (Array.isArray(ring) && ring.length > 0) {
        let sumLng = 0;
        let sumLat = 0;
        let count = 0;
        for (const pt of ring) {
          if (Array.isArray(pt) && typeof pt[0] === 'number' && typeof pt[1] === 'number') {
            sumLng += pt[0];
            sumLat += pt[1];
            count++;
          }
        }
        if (count > 0) {
          coord = normalizePointCoordinates(sumLng / count, sumLat / count);
        }
      }
    }

    if (!coord) {
      coord = i < pastCoords.length ? pastCoords[i] : forecastCoords[i - pastCoords.length] ?? null;
    }
    if (!coord) {
      continue;
    }

    const explicitForecast =
      pf.properties?.forecast === true ||
      String(pf.properties?.forecast).toLowerCase() === 'true';
    const inferredForecast =
      pf.properties?.forecast === undefined && forecastCoords.length > 0 && i >= pastCount;

    const lineCat = lineFeatures[Math.min(i, Math.max(0, lineFeatures.length - 1))]?.properties
      ?.polygonlabel;

    timeline.push({
      label: pf.properties?.polygonlabel?.trim() || undefined,
      coordinates: coord,
      category: lineCat?.trim() || undefined,
      forecast: explicitForecast || inferredForecast,
    });
  }

  // Fallback timeline synthesized directly from past & forecast tracks if no point markers exist
  if (timeline.length === 0 && (pastCoords.length > 0 || forecastCoords.length > 0)) {
    for (let i = 0; i < pastCoords.length; i++) {
      timeline.push({
        label: `Past #${i + 1}`,
        coordinates: pastCoords[i],
        forecast: false,
      });
    }
    for (let i = 0; i < forecastCoords.length; i++) {
      timeline.push({
        label: `Forecast +${(i + 1) * 12}h`,
        coordinates: forecastCoords[i],
        forecast: true,
      });
    }
  }

  const result: ExtractedCycloneTracks = {};
  if (pastCoords.length >= 2) {
    result.track = { type: 'LineString', coordinates: pastCoords };
  }
  if (forecastCoords.length >= 2) {
    result.forecastTrack = { type: 'LineString', coordinates: forecastCoords };
  }
  if (timeline.length > 0) {
    result.timeline = timeline;
  }
  if (minPressure !== undefined) {
    result.pressureHpa = Math.round(minPressure);
  }

  return result;
}

/**
 * Maps a single GDACS GeoJSON Feature into the normalized Event schema.
 */
export function mapGdacsFeatureToEvent(feature: GdacsGeoJsonFeature): Event | null {
  if (!feature || feature.type !== 'Feature' || !feature.properties || !feature.geometry) {
    return null;
  }

  const rawProps = feature.properties;
  const code = rawProps.eventtype?.trim().toUpperCase() as GdacsEventCode | undefined;
  if (!code || !(code in GDACS_EVENT_TYPE_MAP)) {
    return null;
  }

  const eventId = rawProps.eventid !== undefined && rawProps.eventid !== null
    ? String(rawProps.eventid).trim()
    : '';
  if (!eventId) {
    return null;
  }

  if (feature.geometry.type !== 'Point' || !Array.isArray(feature.geometry.coordinates)) {
    return null;
  }

  const coords = normalizePointCoordinates(
    feature.geometry.coordinates[0],
    feature.geometry.coordinates[1],
  );
  if (!coords) {
    return null;
  }

  const startTime =
    parseGdacsUtcDate(rawProps.fromdate) ??
    parseGdacsUtcDate(rawProps.datemodified) ??
    parseGdacsUtcDate(rawProps.todate);
  if (!startTime) {
    return null;
  }

  const updatedTime =
    parseGdacsUtcDate(rawProps.datemodified) ??
    parseGdacsUtcDate(rawProps.todate) ??
    startTime;

  const eventType = GDACS_EVENT_TYPE_MAP[code];
  const { severity, alertLevel } = mapGdacsAlertLevelToSeverity(rawProps.alertlevel);
  const sevData = rawProps.severitydata;
  const sevValue =
    typeof sevData?.severity === 'number' && Number.isFinite(sevData.severity)
      ? sevData.severity
      : undefined;
  const sevUnit = sevData?.severityunit?.trim();
  const sevText = sevData?.severitytext?.trim();

  const props: EventProps = {
    alertLevel,
    status: String(rawProps.iscurrent).toLowerCase() === 'true' ? 'active' : 'ended',
  };

  const country = extractCountry(rawProps);
  if (country) {
    props.country = country;
  }

  const popExposed = parsePopulationExposed(rawProps);
  if (popExposed !== undefined) {
    props.populationExposed = popExposed;
  }

  let magnitude: number | undefined;

  if (code === 'EQ') {
    if (sevValue !== undefined && (sevUnit?.toUpperCase() === 'M' || sevValue > 0)) {
      magnitude = Math.round(sevValue * 10) / 10;
    }
    const depthKm = extractNumberFromPattern(sevText, /depth\s*:\s*([\d.]+)\s*km/i);
    if (depthKm !== undefined) {
      props.depthKm = Math.round(depthKm * 10) / 10;
    }
  } else if (code === 'TC') {
    const windKnots =
      sevValue !== undefined
        ? toWindKnots(sevValue, sevUnit)
        : undefined;
    if (windKnots !== undefined) {
      props.windKnots = windKnots;
      props.category = classifyCycloneCategory(windKnots);
    } else if (sevText) {
      const textKmh = extractNumberFromPattern(sevText, /([\d.]+)\s*km\/h/i);
      const derivedKt = textKmh !== undefined ? toWindKnots(textKmh, 'km/h') : undefined;
      if (derivedKt !== undefined) {
        props.windKnots = derivedKt;
        props.category = classifyCycloneCategory(derivedKt);
      }
    }

    const pressure =
      (typeof rawProps.pressure === 'number' && Number.isFinite(rawProps.pressure)
        ? rawProps.pressure
        : undefined) ??
      (typeof rawProps.minpressure === 'number' && Number.isFinite(rawProps.minpressure)
        ? rawProps.minpressure
        : undefined) ??
      extractNumberFromPattern(sevText, /(\d{3,4})\s*(?:hpa|mb)/i);
    if (pressure !== undefined) {
      props.pressureHpa = Math.round(pressure);
    }
  } else if (code === 'WF' || code === 'DR' || code === 'FL') {
    const areaKm2 = sevValue !== undefined ? toAreaKm2(sevValue, sevUnit) : undefined;
    if (areaKm2 !== undefined) {
      props.areaKm2 = areaKm2;
    }
  }

  const htmlDesc = rawProps.htmldescription ? stripHtml(rawProps.htmldescription) : '';
  const plainDesc = rawProps.description?.trim() ?? '';
  const descParts = [htmlDesc || plainDesc, sevText].filter((part): part is string =>
    Boolean(part && part.length > 0),
  );
  if (descParts.length > 0) {
    // Avoid repeating identical text
    const uniqueParts =
      descParts.length === 2 && descParts[0].toLowerCase().includes(descParts[1].toLowerCase())
        ? [descParts[0]]
        : descParts;
    props.description = uniqueParts.join(' — ');
  }

  const rawTitle =
    rawProps.name?.trim() ||
    rawProps.description?.trim() ||
    `${eventType} ${eventId}`;
  const title = rawTitle.replace(/\s+/g, ' ');

  const event: Event = {
    source: GDACS_SOURCE,
    sourceId: `${code}-${eventId}`,
    type: eventType,
    title,
    severity,
    geometry: {
      type: 'Point',
      coordinates: coords,
    },
    startTime,
    updatedTime,
    url: rawProps.url?.report?.trim() || '',
    props,
    raw: feature as unknown as Record<string, unknown>,
  };

  if (magnitude !== undefined) {
    event.magnitude = magnitude;
  }

  return event;
}

function formatDateYmd(date: Date): string {
  return date.toISOString().slice(0, 10);
}

export function createGdacsAdapter(options: GdacsAdapterOptions = {}): IngestAdapter {
  const baseUrl = options.baseUrl ?? GDACS_SEARCH_API_URL;
  const eventCodes: readonly GdacsEventCode[] = options.eventCodes ?? [
    'EQ',
    'TC',
    'FL',
    'VO',
    'DR',
    'WF',
  ];
  const includeCycloneTracks = options.includeCycloneTracks ?? true;
  const maxCycloneTrackFetches = options.maxCycloneTrackFetches ?? 10;
  const nowFn = options.nowFn ?? (() => new Date());

  return {
    source: GDACS_SOURCE,

    async fetch(): Promise<Event[]> {
      const now = nowFn();
      const toDate = formatDateYmd(now);

      const perTypeResults = await Promise.allSettled(
        eventCodes.map(async (code) => {
          const fromDate = formatDateYmd(
            new Date(now.getTime() - DEFAULT_LOOKBACK_DAYS[code] * 24 * 60 * 60 * 1000),
          );
          const url = `${baseUrl}?eventlist=${code}&alertlevel=green;orange;red&fromdate=${fromDate}&todate=${toDate}`;

          const payload = await fetchJsonWithRetry<GdacsFeatureCollection>(url, {
            source: GDACS_SOURCE,
            maxRetries: options.maxRetries,
            initialDelayMs: options.initialDelayMs,
            maxDelayMs: options.maxDelayMs,
            backoffFactor: options.backoffFactor,
            timeoutMs: options.timeoutMs,
            fetchFn: options.fetchFn,
            sleepFn: options.sleepFn,
            logger: options.logger,
          });

          if (!payload || !Array.isArray(payload.features)) {
            return [] as Array<{ event: Event; geometryUrl?: string }>;
          }

          const mapped: Array<{ event: Event; geometryUrl?: string }> = [];
          for (const feature of payload.features) {
            const event = mapGdacsFeatureToEvent(feature);
            if (event) {
              mapped.push({
                event,
                geometryUrl: feature.properties?.url?.geometry?.trim() || undefined,
              });
            }
          }
          return mapped;
        }),
      );

      const fulfilledEntries: Array<{ event: Event; geometryUrl?: string }> = [];
      let failureCount = 0;
      let firstError: unknown;

      for (const result of perTypeResults) {
        if (result.status === 'fulfilled') {
          fulfilledEntries.push(...result.value);
        } else {
          failureCount++;
          firstError ??= result.reason;
          options.logger?.warn(
            {
              source: GDACS_SOURCE,
              err: result.reason instanceof Error ? result.reason.message : String(result.reason),
            },
            'Partial GDACS event-type fetch failed',
          );
        }
      }

      if (failureCount === eventCodes.length && firstError) {
        throw firstError;
      }

      // Deduplicate by sourceId within GDACS
      const bySourceId = new Map<string, { event: Event; geometryUrl?: string }>();
      for (const entry of fulfilledEntries) {
        bySourceId.set(entry.event.sourceId, entry);
      }

      // Enrich tropical cyclones with past track + forecast track from GDACS getgeometry
      if (includeCycloneTracks) {
        const cyclones = Array.from(bySourceId.values())
          .filter((entry) => entry.event.type === 'cyclone' && entry.geometryUrl)
          .sort((a, b) => b.event.updatedTime.getTime() - a.event.updatedTime.getTime())
          .slice(0, maxCycloneTrackFetches);

        await Promise.allSettled(
          cyclones.map(async (entry) => {
            if (!entry.geometryUrl) {
              return;
            }
            try {
              const geomPayload = await fetchJsonWithRetry<GdacsFeatureCollection>(
                entry.geometryUrl,
                {
                  source: GDACS_SOURCE,
                  maxRetries: Math.min(options.maxRetries ?? 2, 2),
                  initialDelayMs: options.initialDelayMs ?? 500,
                  maxDelayMs: options.maxDelayMs ?? 5000,
                  backoffFactor: options.backoffFactor ?? 2,
                  timeoutMs: options.timeoutMs ?? 12_000,
                  fetchFn: options.fetchFn,
                  sleepFn: options.sleepFn,
                  logger: options.logger,
                },
              );
              if (!geomPayload) {
                return;
              }
              const extracted = extractGdacsCycloneTracks(geomPayload);
              if (extracted.track) {
                entry.event.track = extracted.track;
              }
              if (extracted.forecastTrack) {
                entry.event.forecastTrack = extracted.forecastTrack;
              }
              if (extracted.timeline && entry.event.props) {
                entry.event.props.timeline = extracted.timeline;
              }
              if (
                extracted.pressureHpa !== undefined &&
                entry.event.props &&
                entry.event.props.pressureHpa === undefined
              ) {
                entry.event.props.pressureHpa = extracted.pressureHpa;
              }
            } catch (err) {
              options.logger?.warn(
                {
                  source: GDACS_SOURCE,
                  sourceId: entry.event.sourceId,
                  err: err instanceof Error ? err.message : String(err),
                },
                'Failed to fetch GDACS cyclone track geometry; continuing without track',
              );
            }
          }),
        );
      }

      return Array.from(bySourceId.values()).map((entry) => entry.event);
    },
  };
}

export const gdacsAdapter: IngestAdapter = createGdacsAdapter();

/**
 * Standalone module-level fetch() matching the shared adapter signature.
 */
export function fetch(options?: GdacsAdapterOptions): Promise<Event[]> {
  return options ? createGdacsAdapter(options).fetch() : gdacsAdapter.fetch();
}
