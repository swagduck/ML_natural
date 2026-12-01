import type {
  CycloneTimelinePoint,
  Event,
  EventProps,
  EventSeverity,
  EventType,
} from '@disaster-globe/shared';
import type { IngestAdapter } from './types.js';
import {
  classifyCycloneCategory,
  fetchJsonWithRetry,
  normalizePointCoordinates,
  type AdapterLogger,
} from './httpRetry.js';

export const EONET_SOURCE = 'eonet';

/**
 * Official NASA EONET API v3 Events endpoint.
 * Docs: https://eonet.gsfc.nasa.gov/docs/v3
 */
export const EONET_EVENTS_API_URL = 'https://eonet.gsfc.nasa.gov/api/v3/events';

/**
 * EONET categories selected to complement GDACS (excluding earthquakes, floods, drought):
 * volcanoes, wildfires, severeStorms, landslides, seaLakeIce, dustHaze.
 */
export const EONET_CATEGORIES = [
  'volcanoes',
  'wildfires',
  'severeStorms',
  'landslides',
  'seaLakeIce',
  'dustHaze',
] as const;

export type EonetCategoryId = (typeof EONET_CATEGORIES)[number];

const EONET_ALLOWED_CATEGORY_SET = new Set<string>(EONET_CATEGORIES);

const CYCLONE_TITLE_PATTERN =
  /\b(tropical cyclone|cyclone|hurricane|typhoon|tropical storm|tropical depression|super typhoon)\b/i;

export interface EonetCategory {
  id: string;
  title?: string;
}

export interface EonetSourceRef {
  id?: string;
  url?: string;
}

export interface EonetGeometryEntry {
  magnitudeValue?: number | null;
  magnitudeUnit?: string | null;
  date?: string | null;
  type: string;
  coordinates: unknown;
}

export interface EonetRawEvent {
  id?: string;
  title?: string | null;
  description?: string | null;
  link?: string | null;
  closed?: string | null;
  status?: string | null;
  categories?: EonetCategory[];
  sources?: EonetSourceRef[];
  geometry?: EonetGeometryEntry[];
}

export interface EonetEventsResponse {
  title?: string;
  description?: string;
  link?: string;
  events: EonetRawEvent[];
}

export interface EonetAdapterOptions {
  baseUrl?: string;
  daysWindow?: number;
  volcanoLimit?: number;
  maxRetries?: number;
  initialDelayMs?: number;
  maxDelayMs?: number;
  backoffFactor?: number;
  timeoutMs?: number;
  fetchFn?: typeof globalThis.fetch;
  sleepFn?: (ms: number) => Promise<void>;
  logger?: AdapterLogger;
}

function resolveEonetGeometryPoint(entry: EonetGeometryEntry): [number, number] | null {
  if (!entry || !Array.isArray(entry.coordinates)) {
    return null;
  }

  if (entry.type === 'Point') {
    return normalizePointCoordinates(entry.coordinates[0], entry.coordinates[1]);
  }

  if (entry.type === 'Polygon') {
    const outerRing = entry.coordinates[0];
    if (!Array.isArray(outerRing) || outerRing.length === 0) {
      return null;
    }
    let sumLng = 0;
    let sumLat = 0;
    let count = 0;
    for (const pt of outerRing) {
      if (Array.isArray(pt) && typeof pt[0] === 'number' && typeof pt[1] === 'number') {
        sumLng += pt[0];
        sumLat += pt[1];
        count++;
      }
    }
    if (count === 0) {
      return null;
    }
    return normalizePointCoordinates(sumLng / count, sumLat / count);
  }

  return null;
}

function mapEonetCategoryToEventType(
  categoryId: string,
  title: string,
  sources?: EonetSourceRef[],
): EventType | null {
  switch (categoryId) {
    case 'volcanoes':
      return 'volcano';
    case 'wildfires':
      return 'wildfire';
    case 'severeStorms': {
      const isTropicalAgency = sources?.some((s) =>
        ['JTWC', 'NHC', 'CPHC', 'BOM', 'JMA'].includes((s.id ?? '').toUpperCase()),
      );
      if (isTropicalAgency || CYCLONE_TITLE_PATTERN.test(title)) {
        return 'cyclone';
      }
      return 'severe_storm';
    }
    case 'landslides':
      return 'landslide';
    case 'seaLakeIce':
      return 'sea_lake_ice';
    case 'dustHaze':
      return 'dust_haze';
    default:
      return null;
  }
}

function computeEonetSeverity(
  eventType: EventType,
  props: EventProps,
): EventSeverity {
  if (props.windKnots !== undefined) {
    if (props.windKnots >= 96) return 3;
    if (props.windKnots >= 64) return 2;
    if (props.windKnots >= 34) return 1;
    return 0;
  }

  if (eventType === 'wildfire' && props.areaKm2 !== undefined) {
    if (props.areaKm2 >= 400) return 3;
    if (props.areaKm2 >= 40) return 2;
    if (props.areaKm2 >= 4) return 1;
    return 0;
  }

  if (eventType === 'sea_lake_ice' && props.areaKm2 !== undefined) {
    if (props.areaKm2 >= 1000) return 2;
    if (props.areaKm2 >= 100) return 1;
    return 0;
  }

  if (eventType === 'volcano' || eventType === 'landslide' || eventType === 'severe_storm') {
    return 1;
  }
  if (eventType === 'wildfire' || eventType === 'cyclone') {
    return 1;
  }
  return 0;
}

function extractLocationSuffix(title: string): string | undefined {
  const commaIdx = title.lastIndexOf(',');
  if (commaIdx !== -1 && commaIdx < title.length - 1) {
    const candidate = title.slice(commaIdx + 1).trim();
    if (candidate.length >= 2 && candidate.length <= 48) {
      return candidate;
    }
  }
  return undefined;
}

/**
 * Maps a single NASA EONET v3 event object into the normalized Event schema.
 * Skips closed events, unsupported categories, and events without valid geometry.
 */
export function mapEonetEventToEvent(rawEvent: EonetRawEvent): Event | null {
  if (!rawEvent) {
    return null;
  }

  // Skip closed events (Requirement 1)
  if (
    rawEvent.closed !== null &&
    rawEvent.closed !== undefined &&
    String(rawEvent.closed).trim() !== ''
  ) {
    return null;
  }
  if (rawEvent.status && rawEvent.status.trim().toLowerCase() === 'closed') {
    return null;
  }

  const sourceId = rawEvent.id?.trim();
  if (!sourceId) {
    return null;
  }

  const matchingCategory = rawEvent.categories?.find((cat) =>
    EONET_ALLOWED_CATEGORY_SET.has(cat.id),
  );
  if (!matchingCategory) {
    return null;
  }

  const title = rawEvent.title?.trim() || `${matchingCategory.title ?? matchingCategory.id} (${sourceId})`;
  const eventType = mapEonetCategoryToEventType(matchingCategory.id, title, rawEvent.sources);
  if (!eventType) {
    return null;
  }

  if (!Array.isArray(rawEvent.geometry) || rawEvent.geometry.length === 0) {
    return null;
  }

  interface ParsedGeomPoint {
    coords: [number, number];
    date: Date;
    magValue?: number;
    magUnit?: string;
  }

  const parsedPoints: ParsedGeomPoint[] = [];
  for (const geomEntry of rawEvent.geometry) {
    const coords = resolveEonetGeometryPoint(geomEntry);
    const dateMs = geomEntry.date ? Date.parse(geomEntry.date) : NaN;
    if (!coords || Number.isNaN(dateMs)) {
      continue;
    }

    parsedPoints.push({
      coords,
      date: new Date(dateMs),
      magValue:
        typeof geomEntry.magnitudeValue === 'number' && Number.isFinite(geomEntry.magnitudeValue)
          ? geomEntry.magnitudeValue
          : undefined,
      magUnit: geomEntry.magnitudeUnit?.trim() || undefined,
    });
  }

  if (parsedPoints.length === 0) {
    return null;
  }

  parsedPoints.sort((a, b) => a.date.getTime() - b.date.getTime());

  const firstPoint = parsedPoints[0];
  const latestPoint = parsedPoints[parsedPoints.length - 1];

  const props: EventProps = {
    status: 'active',
  };

  const country = extractLocationSuffix(title);
  if (country) {
    props.country = country;
  }

  // Extract latest (or peak wind) magnitude metrics
  let maxWindKnots: number | undefined;
  let latestAreaKm2: number | undefined;

  for (const pt of parsedPoints) {
    if (pt.magValue === undefined || !pt.magUnit) {
      continue;
    }
    const unit = pt.magUnit.toLowerCase();
    if (unit === 'kts' || unit === 'kt' || unit === 'knots') {
      maxWindKnots = maxWindKnots === undefined ? pt.magValue : Math.max(maxWindKnots, pt.magValue);
    } else if (unit === 'acres') {
      latestAreaKm2 = Math.round(pt.magValue * 0.00404686 * 100) / 100;
    } else if (unit === 'km2' || unit === 'km²' || unit === 'sq km') {
      latestAreaKm2 = Math.round(pt.magValue * 100) / 100;
    } else if (unit === 'nm^2') {
      latestAreaKm2 = Math.round(pt.magValue * 3.4299 * 100) / 100;
    }
  }

  if (maxWindKnots !== undefined) {
    props.windKnots = Math.round(maxWindKnots * 10) / 10;
    if (eventType === 'cyclone') {
      props.category = classifyCycloneCategory(props.windKnots);
    }
  }
  if (latestAreaKm2 !== undefined) {
    props.areaKm2 = latestAreaKm2;
  }

  const rawDesc = rawEvent.description?.trim();
  if (rawDesc) {
    props.description = rawDesc;
  } else {
    const categoryLabel = matchingCategory.title?.trim() || matchingCategory.id;
    const metricBits: string[] = [];
    if (props.windKnots !== undefined) {
      metricBits.push(`peak winds ${props.windKnots} kt`);
    }
    if (props.areaKm2 !== undefined) {
      metricBits.push(`estimated area ${props.areaKm2.toLocaleString()} km²`);
    }
    const suffix = metricBits.length > 0 ? ` (${metricBits.join(', ')})` : '';
    props.description = `Active ${categoryLabel.toLowerCase()} tracked via NASA EONET${suffix}.`;
  }

  const severity = computeEonetSeverity(eventType, props);
  const sourceUrl = rawEvent.sources?.[0]?.url?.trim() || rawEvent.link?.trim() || '';

  const event: Event = {
    source: EONET_SOURCE,
    sourceId,
    type: eventType,
    title,
    severity,
    geometry: {
      type: 'Point',
      coordinates: latestPoint.coords,
    },
    startTime: firstPoint.date,
    updatedTime: latestPoint.date,
    url: sourceUrl,
    props,
    raw: rawEvent as unknown as Record<string, unknown>,
  };

  // Store past track & timeline when multiple positions exist (especially cyclones/storms)
  if (parsedPoints.length >= 2 && (eventType === 'cyclone' || eventType === 'severe_storm')) {
    event.track = {
      type: 'LineString',
      coordinates: parsedPoints.map((pt) => pt.coords),
    };

    const timeline: CycloneTimelinePoint[] = parsedPoints.map((pt) => {
      const windKt =
        pt.magValue !== undefined &&
        pt.magUnit &&
        ['kts', 'kt', 'knots'].includes(pt.magUnit.toLowerCase())
          ? Math.round(pt.magValue * 10) / 10
          : undefined;
      return {
        time: pt.date.toISOString(),
        coordinates: pt.coords,
        windKnots: windKt,
        category: windKt !== undefined ? classifyCycloneCategory(windKt) : undefined,
        forecast: false,
      };
    });
    props.timeline = timeline;
  }

  return event;
}

export function createEonetAdapter(options: EonetAdapterOptions = {}): IngestAdapter {
  const baseUrl = options.baseUrl ?? EONET_EVENTS_API_URL;
  const daysWindow = options.daysWindow ?? 30;
  const volcanoLimit = options.volcanoLimit ?? 50;

  return {
    source: EONET_SOURCE,

    async fetch(): Promise<Event[]> {
      // Query recent open events for high-churn categories + active volcanoes separately
      // so stale multi-year open wildfires do not bloat payloads while active volcanoes stay included.
      const recentCategories = 'wildfires,severeStorms,landslides,seaLakeIce,dustHaze';
      const urls = [
        `${baseUrl}?status=open&days=${daysWindow}&category=${recentCategories}`,
        `${baseUrl}?status=open&category=volcanoes&limit=${volcanoLimit}`,
      ];

      const results = await Promise.allSettled(
        urls.map((url) =>
          fetchJsonWithRetry<EonetEventsResponse>(url, {
            source: EONET_SOURCE,
            maxRetries: options.maxRetries,
            initialDelayMs: options.initialDelayMs,
            maxDelayMs: options.maxDelayMs,
            backoffFactor: options.backoffFactor,
            timeoutMs: options.timeoutMs,
            fetchFn: options.fetchFn,
            sleepFn: options.sleepFn,
            logger: options.logger,
          }),
        ),
      );

      const rawEvents: EonetRawEvent[] = [];
      let failureCount = 0;
      let firstError: unknown;

      for (const result of results) {
        if (result.status === 'fulfilled') {
          if (result.value && Array.isArray(result.value.events)) {
            rawEvents.push(...result.value.events);
          }
        } else {
          failureCount++;
          firstError ??= result.reason;
          options.logger?.warn(
            {
              source: EONET_SOURCE,
              err: result.reason instanceof Error ? result.reason.message : String(result.reason),
            },
            'Partial NASA EONET fetch failed',
          );
        }
      }

      if (failureCount === urls.length && firstError) {
        throw firstError;
      }

      const bySourceId = new Map<string, Event>();
      for (const rawEvent of rawEvents) {
        const mapped = mapEonetEventToEvent(rawEvent);
        if (mapped) {
          bySourceId.set(mapped.sourceId, mapped);
        }
      }

      return Array.from(bySourceId.values());
    },
  };
}

export const eonetAdapter: IngestAdapter = createEonetAdapter();

/**
 * Standalone module-level fetch() matching the shared adapter signature.
 */
export function fetch(options?: EonetAdapterOptions): Promise<Event[]> {
  return options ? createEonetAdapter(options).fetch() : eonetAdapter.fetch();
}
