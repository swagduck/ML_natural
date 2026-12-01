import type { AlertLevel, Event, EventProps, EventSeverity } from '@disaster-globe/shared';
import type { IngestAdapter } from './types.js';
import {
  fetchJsonWithRetry,
  normalizePointCoordinates,
  type AdapterLogger,
} from './httpRetry.js';

export const USGS_SOURCE = 'usgs';

/**
 * Official USGS Earthquake Hazards Program GeoJSON Summary Feeds.
 * Docs: https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson.php
 */
export const USGS_FEEDS = {
  allDay: 'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson',
  allWeek: 'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.geojson',
} as const;

export interface UsgsFeatureProperties {
  mag: number | null;
  place: string | null;
  time: number | null;
  updated: number | null;
  url: string | null;
  detail?: string | null;
  felt?: number | null;
  alert?: string | null;
  status?: string | null;
  tsunami?: number | null;
  sig?: number | null;
  code?: string | null;
  type?: string | null;
  title?: string | null;
  magType?: string | null;
  [key: string]: unknown;
}

export interface UsgsFeatureGeometry {
  type: string;
  coordinates: number[];
}

export interface UsgsGeoJsonFeature {
  type: 'Feature';
  id?: string;
  properties: UsgsFeatureProperties;
  geometry: UsgsFeatureGeometry | null;
}

export interface UsgsFeatureCollection {
  type: 'FeatureCollection';
  metadata?: {
    generated?: number;
    url?: string;
    title?: string;
    status?: number;
    api?: string;
    count?: number;
  };
  features: UsgsGeoJsonFeature[];
}

export type UsgsAdapterLogger = AdapterLogger;

export interface UsgsEarthquakeAdapterOptions {
  feedUrl?: string;
  maxRetries?: number;
  initialDelayMs?: number;
  maxDelayMs?: number;
  backoffFactor?: number;
  timeoutMs?: number;
  fetchFn?: typeof globalThis.fetch;
  sleepFn?: (ms: number) => Promise<void>;
  logger?: UsgsAdapterLogger;
}

function parseAlertLevel(raw?: string | null): AlertLevel | undefined {
  const normalized = raw?.trim().toLowerCase();
  if (
    normalized === 'green' ||
    normalized === 'yellow' ||
    normalized === 'orange' ||
    normalized === 'red'
  ) {
    return normalized;
  }
  return undefined;
}

function extractRegionFromPlace(place?: string | null): string | undefined {
  if (!place) {
    return undefined;
  }
  const trimmed = place.trim();
  if (!trimmed) {
    return undefined;
  }
  const commaIdx = trimmed.lastIndexOf(',');
  if (commaIdx !== -1 && commaIdx < trimmed.length - 1) {
    return trimmed.slice(commaIdx + 1).trim() || undefined;
  }
  return trimmed;
}

/**
 * Normalizes USGS earthquake magnitude and optional PAGER alert level into the
 * shared 0-3 severity scale:
 *   0 = Minor  (mag < 2.5 or unknown)
 *   1 = Light  (2.5 <= mag < 4.5, or PAGER "yellow")
 *   2 = Strong (4.5 <= mag < 6.0, or PAGER "orange")
 *   3 = Major  (mag >= 6.0, or PAGER "red")
 */
export function normalizeEarthquakeSeverity(
  magnitude?: number,
  alert?: string | null,
): EventSeverity {
  let severity: EventSeverity = 0;

  if (typeof magnitude === 'number' && Number.isFinite(magnitude)) {
    if (magnitude >= 6.0) {
      severity = 3;
    } else if (magnitude >= 4.5) {
      severity = 2;
    } else if (magnitude >= 2.5) {
      severity = 1;
    }
  }

  const normalizedAlert = alert?.toLowerCase();
  if (normalizedAlert === 'red') {
    return 3;
  }
  if (normalizedAlert === 'orange' && severity < 2) {
    return 2;
  }
  if (normalizedAlert === 'yellow' && severity < 1) {
    return 1;
  }

  return severity;
}

/**
 * Maps a single USGS GeoJSON Feature into the normalized Event schema.
 * Returns null for malformed features or non-earthquake seismic events
 * (such as quarry blasts or explosions).
 */
export function mapUsgsFeatureToEvent(feature: UsgsGeoJsonFeature): Event | null {
  if (!feature || feature.type !== 'Feature' || !feature.properties || !feature.geometry) {
    return null;
  }

  const props = feature.properties;

  // Skip non-earthquake seismic events (e.g., quarry blast, explosion) when explicitly tagged.
  if (props.type && props.type.toLowerCase() !== 'earthquake') {
    return null;
  }

  const sourceId = (feature.id ?? props.code ?? '').trim();
  if (!sourceId) {
    return null;
  }

  if (feature.geometry.type !== 'Point' || !Array.isArray(feature.geometry.coordinates)) {
    return null;
  }

  const [rawLng, rawLat, rawDepth] = feature.geometry.coordinates;
  const coords = normalizePointCoordinates(rawLng, rawLat);
  if (!coords) {
    return null;
  }

  if (typeof props.time !== 'number' || !Number.isFinite(props.time)) {
    return null;
  }

  const startTime = new Date(props.time);
  const updatedMs =
    typeof props.updated === 'number' && Number.isFinite(props.updated)
      ? props.updated
      : props.time;
  const updatedTime = new Date(updatedMs);

  const magnitude =
    typeof props.mag === 'number' && Number.isFinite(props.mag) ? props.mag : undefined;
  const severity = normalizeEarthquakeSeverity(magnitude, props.alert);

  const fallbackPlace = props.place?.trim() || 'Unknown location';
  const title =
    props.title?.trim() ||
    (magnitude !== undefined
      ? `M ${magnitude.toFixed(1)} - ${fallbackPlace}`
      : `Earthquake - ${fallbackPlace}`);

  const normalizedProps: EventProps = {};

  if (typeof rawDepth === 'number' && Number.isFinite(rawDepth)) {
    normalizedProps.depthKm = Math.round(rawDepth * 10) / 10;
  }

  const alertLevel = parseAlertLevel(props.alert);
  if (alertLevel) {
    normalizedProps.alertLevel = alertLevel;
  }

  const country = extractRegionFromPlace(props.place);
  if (country) {
    normalizedProps.country = country;
  }

  if (props.status?.trim()) {
    normalizedProps.status = props.status.trim();
  }

  const descParts: string[] = [];
  if (magnitude !== undefined) {
    const magType = props.magType?.trim() ? ` (${props.magType.trim()})` : '';
    descParts.push(`Magnitude ${magnitude.toFixed(1)}${magType} earthquake near ${fallbackPlace}`);
  } else {
    descParts.push(`Earthquake recorded near ${fallbackPlace}`);
  }
  if (normalizedProps.depthKm !== undefined) {
    descParts.push(`at a depth of ${normalizedProps.depthKm.toFixed(1)} km`);
  }
  if (typeof props.felt === 'number' && props.felt > 0) {
    descParts.push(`with ${props.felt.toLocaleString()} felt reports`);
  }
  if (props.tsunami === 1) {
    descParts.push('(tsunami advisory flagged)');
  }
  normalizedProps.description = `${descParts.join(' ')}.`;

  const event: Event = {
    source: USGS_SOURCE,
    sourceId,
    type: 'earthquake',
    title,
    severity,
    geometry: {
      type: 'Point',
      coordinates: coords,
    },
    startTime,
    updatedTime,
    url: props.url?.trim() || '',
    props: normalizedProps,
    raw: feature as unknown as Record<string, unknown>,
  };

  if (magnitude !== undefined) {
    event.magnitude = magnitude;
  }

  return event;
}

export function createUsgsEarthquakeAdapter(
  options: UsgsEarthquakeAdapterOptions = {},
): IngestAdapter {
  const feedUrl = options.feedUrl ?? USGS_FEEDS.allDay;

  return {
    source: USGS_SOURCE,

    async fetch(): Promise<Event[]> {
      const payload = await fetchJsonWithRetry<UsgsFeatureCollection>(feedUrl, {
        source: USGS_SOURCE,
        maxRetries: options.maxRetries,
        initialDelayMs: options.initialDelayMs,
        maxDelayMs: options.maxDelayMs,
        backoffFactor: options.backoffFactor,
        timeoutMs: options.timeoutMs,
        fetchFn: options.fetchFn,
        sleepFn: options.sleepFn,
        logger: options.logger,
      });

      if (!payload || payload.type !== 'FeatureCollection' || !Array.isArray(payload.features)) {
        throw new Error('Unexpected USGS GeoJSON payload: expected a FeatureCollection');
      }

      const events: Event[] = [];
      for (const feature of payload.features) {
        const mapped = mapUsgsFeatureToEvent(feature);
        if (mapped) {
          events.push(mapped);
        }
      }

      return events;
    },
  };
}

export const usgsEarthquakeAdapter: IngestAdapter = createUsgsEarthquakeAdapter();

/**
 * Standalone module-level fetch() matching the shared adapter signature.
 */
export function fetch(options?: UsgsEarthquakeAdapterOptions): Promise<Event[]> {
  return options ? createUsgsEarthquakeAdapter(options).fetch() : usgsEarthquakeAdapter.fetch();
}
