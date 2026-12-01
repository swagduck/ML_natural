import type { FastifyInstance } from 'fastify';
import { ObjectId, type Collection, type Filter, type WithId } from 'mongodb';
import {
  EVENT_TYPES,
  WEATHER_MODELS,
  type CycloneForecastRecord,
  type CycloneModelTrack,
  type Event,
  type EventStats,
  type EventType,
  type WeatherModelId,
} from '@disaster-globe/shared';

interface EventsQuery {
  type?: unknown;
  since?: unknown;
  minSeverity?: unknown;
  bbox?: unknown;
  includeExpired?: unknown;
}

interface EventByIdParams {
  id: string;
}

const VALID_EVENT_TYPES = new Set<string>(EVENT_TYPES);
const VALID_EVENT_SOURCES = new Set<string>(['usgs', 'gdacs', 'eonet']);
const VALID_SOURCE_ID_PATTERN = /^[A-Za-z0-9._:/-]{1,128}$/;

function assertOptionalString(value: unknown, paramName: string): string | undefined {
  if (value === undefined) {
    return undefined;
  }
  if (typeof value !== 'string') {
    throw new QueryValidationError(`Invalid "${paramName}" parameter. Expected a string value.`);
  }
  return value;
}

const ISO_DATE_PATTERN =
  /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/i;

const DAY_MS = 24 * 60 * 60 * 1000;

/**
 * Default per-type maximum age for GET /api/events and GET /api/stats when no
 * explicit `since` filter is supplied. Cyclones remain visible until ended.
 */
export const DEFAULT_MAX_AGE_MS_BY_TYPE: Record<EventType, number> = {
  earthquake: 7 * DAY_MS,
  cyclone: 7 * DAY_MS, // fallback only when status is absent; active cyclones stay until ended
  flood: 14 * DAY_MS,
  wildfire: 14 * DAY_MS,
  volcano: 180 * DAY_MS,
  drought: 60 * DAY_MS,
  severe_storm: 7 * DAY_MS,
  landslide: 14 * DAY_MS,
  sea_lake_ice: 30 * DAY_MS,
  dust_haze: 7 * DAY_MS,
  tsunami: 7 * DAY_MS,
  other: 7 * DAY_MS,
};

export class QueryValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'QueryValidationError';
  }
}

export function parseBbox(raw: string): [number, number, number, number] {
  const parts = raw.split(',').map((part) => part.trim());
  if (parts.length !== 4 || parts.some((part) => part.length === 0)) {
    throw new QueryValidationError(
      'Invalid "bbox" parameter. Expected "minLng,minLat,maxLng,maxLat".',
    );
  }

  const nums = parts.map(Number);
  if (nums.some((value) => !Number.isFinite(value))) {
    throw new QueryValidationError(
      'Invalid "bbox" parameter. All four coordinates must be finite numbers.',
    );
  }

  const [west, south, east, north] = nums;
  if (west < -180 || west > 180 || east < -180 || east > 180) {
    throw new QueryValidationError(
      'Invalid "bbox" parameter. Longitudes must be between -180 and 180.',
    );
  }
  if (south < -90 || south > 90 || north < -90 || north > 90) {
    throw new QueryValidationError(
      'Invalid "bbox" parameter. Latitudes must be between -90 and 90.',
    );
  }
  if (south > north) {
    throw new QueryValidationError(
      'Invalid "bbox" parameter. minLat (south) must be less than or equal to maxLat (north).',
    );
  }

  return [west, south, east, north];
}

/**
 * Builds the default per-type max-age freshness filter:
 *  - earthquakes: last 7 days (by startTime)
 *  - cyclones: active until ended (props.status === 'active', or recent if status missing)
 *  - other types: within per-type max age window (by updatedTime)
 */
export function buildDefaultFreshnessFilter(now: Date = new Date()): Filter<Event> {
  const nowMs = now.getTime();
  const cutoff = (type: EventType): Date => new Date(nowMs - DEFAULT_MAX_AGE_MS_BY_TYPE[type]);

  return {
    $or: [
      { type: 'earthquake', startTime: { $gte: cutoff('earthquake') } },
      {
        type: 'cyclone',
        $or: [
          { 'props.status': 'active' },
          { 'props.status': { $exists: false }, updatedTime: { $gte: cutoff('cyclone') } },
        ],
      },
      { type: 'flood', updatedTime: { $gte: cutoff('flood') } },
      { type: 'wildfire', updatedTime: { $gte: cutoff('wildfire') } },
      {
        type: 'volcano',
        $or: [
          { 'props.status': 'active' },
          { updatedTime: { $gte: cutoff('volcano') } },
        ],
      },
      { type: 'drought', updatedTime: { $gte: cutoff('drought') } },
      { type: 'severe_storm', updatedTime: { $gte: cutoff('severe_storm') } },
      { type: 'landslide', updatedTime: { $gte: cutoff('landslide') } },
      { type: 'sea_lake_ice', updatedTime: { $gte: cutoff('sea_lake_ice') } },
      { type: 'dust_haze', updatedTime: { $gte: cutoff('dust_haze') } },
      { type: 'tsunami', updatedTime: { $gte: cutoff('tsunami') } },
      { type: 'other', updatedTime: { $gte: cutoff('other') } },
    ],
  };
}

export function buildEventsFilter(query: EventsQuery, now: Date = new Date()): Filter<Event> {
  const clauses: Filter<Event>[] = [];

  const rawType = assertOptionalString(query.type, 'type');
  const rawSinceParam = assertOptionalString(query.since, 'since');
  const rawMinSeverity = assertOptionalString(query.minSeverity, 'minSeverity');
  const rawBbox = assertOptionalString(query.bbox, 'bbox');
  const rawIncludeExpired = assertOptionalString(query.includeExpired, 'includeExpired');

  if (rawIncludeExpired !== undefined && rawIncludeExpired !== 'true' && rawIncludeExpired !== 'false') {
    throw new QueryValidationError(
      'Invalid "includeExpired" parameter. Expected "true" or "false".',
    );
  }

  if (rawType !== undefined) {
    const rawParts = rawType
      .split(',')
      .map((item) => item.trim())
      .filter((item) => item.length > 0);

    if (rawParts.length === 0) {
      throw new QueryValidationError('Invalid "type" parameter. Provide at least one event type.');
    }

    const types: EventType[] = [];
    for (const part of rawParts) {
      if (!VALID_EVENT_TYPES.has(part)) {
        throw new QueryValidationError(
          `Invalid "type" parameter "${part}". Expected one of: ${EVENT_TYPES.join(', ')}.`,
        );
      }
      if (!types.includes(part as EventType)) {
        types.push(part as EventType);
      }
    }

    clauses.push({ type: types.length === 1 ? types[0] : { $in: types } });
  }

  if (rawSinceParam !== undefined) {
    const rawSince = rawSinceParam.trim();
    const parsedTime = Date.parse(rawSince);
    if (!ISO_DATE_PATTERN.test(rawSince) || Number.isNaN(parsedTime)) {
      throw new QueryValidationError(
        'Invalid "since" parameter. Expected an ISO 8601 date string (e.g., 2026-11-29T00:00:00Z).',
      );
    }

    clauses.push({ startTime: { $gte: new Date(parsedTime) } });
  } else if (rawIncludeExpired !== 'true') {
    clauses.push(buildDefaultFreshnessFilter(now));
  }

  if (rawMinSeverity !== undefined) {
    const rawSeverity = rawMinSeverity.trim();
    const minSeverity = Number(rawSeverity);
    if (
      rawSeverity.length === 0 ||
      !Number.isFinite(minSeverity) ||
      minSeverity < 0 ||
      minSeverity > 3
    ) {
      throw new QueryValidationError(
        'Invalid "minSeverity" parameter. Expected a number between 0 and 3.',
      );
    }

    clauses.push({ severity: { $gte: minSeverity as Event['severity'] } });
  }

  if (rawBbox !== undefined) {
    const [west, south, east, north] = parseBbox(rawBbox);

    if (west <= east) {
      clauses.push({
        geometry: {
          $geoWithin: {
            $box: [
              [west, south],
              [east, north],
            ],
          },
        },
      });
    } else {
      // Antimeridian-crossing bounding box (e.g., 170,-30,-170,30 across the Pacific)
      clauses.push({
        $or: [
          {
            geometry: {
              $geoWithin: {
                $box: [
                  [west, south],
                  [180, north],
                ],
              },
            },
          },
          {
            geometry: {
              $geoWithin: {
                $box: [
                  [-180, south],
                  [east, north],
                ],
              },
            },
          },
        ],
      });
    }
  }

  if (clauses.length === 0) {
    return {};
  }
  if (clauses.length === 1) {
    return clauses[0];
  }
  return { $and: clauses };
}

function serializeDocument(doc: WithId<Event>): Event {
  const { _id, ...rest } = doc;
  return {
    id: _id.toHexString(),
    ...rest,
  };
}

async function hydrateCycloneModelTracks(
  events: Event[],
  cycloneForecastsCollection?: Collection<CycloneForecastRecord>,
): Promise<Event[]> {
  if (!cycloneForecastsCollection || events.length === 0) {
    return events;
  }

  const cyclones = events.filter((ev) => ev.type === 'cyclone');
  if (cyclones.length === 0) {
    return events;
  }

  const eventIds = Array.from(new Set(cyclones.map((ev) => `${ev.source}:${ev.sourceId}`)));
  const rows = await cycloneForecastsCollection
    .find({ eventId: { $in: eventIds } }, { projection: { _id: 0 } })
    .sort({ initTime: -1 })
    .toArray();

  if (rows.length === 0) {
    return events;
  }

  const byEventAndModel = new Map<string, Map<WeatherModelId, CycloneModelTrack>>();
  for (const row of rows) {
    let modelMap = byEventAndModel.get(row.eventId);
    if (!modelMap) {
      modelMap = new Map();
      byEventAndModel.set(row.eventId, modelMap);
    }
    if (!modelMap.has(row.model)) {
      const initIso =
        row.initTime instanceof Date ? row.initTime.toISOString() : String(row.initTime);
      modelMap.set(row.model, {
        model: row.model,
        initTime: initIso,
        runId: row.runId,
        lostAtLeadH: row.lostAtLeadH,
        points: row.points,
      });
    }
  }

  return events.map((ev) => {
    if (ev.type !== 'cyclone') return ev;
    const modelMap = byEventAndModel.get(`${ev.source}:${ev.sourceId}`);
    if (!modelMap || modelMap.size === 0) return ev;

    const tracks = WEATHER_MODELS.map((m) => modelMap.get(m)).filter(
      (t): t is CycloneModelTrack => Boolean(t),
    );
    if (tracks.length === 0) return ev;

    return {
      ...ev,
      props: {
        ...(ev.props ?? {}),
        modelTracks: tracks,
      },
    };
  });
}

export async function registerEventRoutes(
  app: FastifyInstance,
  eventsCollection: Collection<Event>,
  cycloneForecastsCollection?: Collection<CycloneForecastRecord>,
): Promise<void> {
  app.get('/api/health', async () => {
    return {
      status: 'ok',
      timestamp: new Date().toISOString(),
    };
  });

  app.get<{ Querystring: EventsQuery }>('/api/stats', async (request, reply) => {
    let filter: Filter<Event>;
    try {
      filter = buildEventsFilter(request.query);
    } catch (err) {
      if (err instanceof QueryValidationError) {
        return reply.code(400).send({ error: err.message });
      }
      throw err;
    }

    const [facetResult] = await eventsCollection
      .aggregate<{
        byType: Array<{ _id: EventType; count: number }>;
        bySeverity: Array<{ _id: number; count: number }>;
      }>([
        { $match: filter },
        {
          $facet: {
            byType: [{ $group: { _id: '$type', count: { $sum: 1 } } }],
            bySeverity: [{ $group: { _id: '$severity', count: { $sum: 1 } } }],
          },
        },
      ])
      .toArray();

    const byType: Partial<Record<EventType, number>> = {};
    let total = 0;

    for (const row of facetResult?.byType ?? []) {
      if (row._id) {
        byType[row._id] = row.count;
        total += row.count;
      }
    }

    const bySeverity: EventStats['bySeverity'] = {
      '0': 0,
      '1': 0,
      '2': 0,
      '3': 0,
    };

    for (const row of facetResult?.bySeverity ?? []) {
      const key = String(row._id) as keyof EventStats['bySeverity'];
      if (key in bySeverity) {
        bySeverity[key] = row.count;
      }
    }

    const stats: EventStats = {
      total,
      byType,
      bySeverity,
    };

    return stats;
  });

  app.get<{ Querystring: EventsQuery }>('/api/events', async (request, reply) => {
    let filter: Filter<Event>;
    try {
      filter = buildEventsFilter(request.query);
    } catch (err) {
      if (err instanceof QueryValidationError) {
        return reply.code(400).send({ error: err.message });
      }
      throw err;
    }

    // Keep list responses lightweight: omit raw payload, long descriptions, and detailed timeline metadata.
    // Retain track/forecastTrack LineStrings so cyclones render tracks directly on the globe.
    const docs = (await eventsCollection
      .find(filter, {
        projection: {
          raw: 0,
          'props.description': 0,
          'props.timeline': 0,
        },
      })
      .sort({ startTime: -1 })
      .toArray()) as WithId<Event>[];

    const serialized = docs.map(serializeDocument);
    return hydrateCycloneModelTracks(serialized, cycloneForecastsCollection);
  });

  app.get<{ Params: EventByIdParams }>('/api/events/:id', async (request, reply) => {
    const rawId = typeof request.params.id === 'string' ? request.params.id.trim() : '';
    if (!rawId || rawId.length > 160 || rawId.includes('$') || rawId.includes('\0')) {
      return reply.code(400).send({ error: 'Invalid event id parameter.' });
    }

    let doc: WithId<Event> | null = null;

    if (ObjectId.isValid(rawId) && new ObjectId(rawId).toHexString() === rawId.toLowerCase()) {
      doc = (await eventsCollection.findOne(
        { _id: new ObjectId(rawId) },
        { projection: { raw: 0 } },
      )) as WithId<Event> | null;
    } else if (rawId.includes(':')) {
      const sepIdx = rawId.indexOf(':');
      const source = rawId.slice(0, sepIdx).toLowerCase();
      const sourceId = rawId.slice(sepIdx + 1);
      if (VALID_EVENT_SOURCES.has(source) && VALID_SOURCE_ID_PATTERN.test(sourceId)) {
        doc = (await eventsCollection.findOne(
          { source, sourceId },
          { projection: { raw: 0 } },
        )) as WithId<Event> | null;
      }
    }

    if (!doc) {
      return reply.code(404).send({ error: 'Event not found.' });
    }

    const [hydrated] = await hydrateCycloneModelTracks(
      [serializeDocument(doc)],
      cycloneForecastsCollection,
    );
    return hydrated;
  });
}
