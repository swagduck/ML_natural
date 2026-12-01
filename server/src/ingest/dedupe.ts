import type {
  AlsoReportedByEntry,
  Event,
  EventProps,
  EventSeverity,
  EventType,
} from '@disaster-globe/shared';

const EARTH_RADIUS_KM = 6371.0088;

export interface DedupeRule {
  maxDistanceKm: number;
  maxTimeDiffMs: number;
  useIntervalOverlap: boolean;
}

const MINUTE_MS = 60 * 1000;
const HOUR_MS = 60 * MINUTE_MS;
const DAY_MS = 24 * HOUR_MS;

export const DEDUPE_RULES_BY_TYPE: Partial<Record<EventType, DedupeRule>> = {
  earthquake: {
    maxDistanceKm: 50,
    maxTimeDiffMs: 10 * MINUTE_MS,
    useIntervalOverlap: false,
  },
  cyclone: {
    maxDistanceKm: 500,
    maxTimeDiffMs: 72 * HOUR_MS,
    useIntervalOverlap: true,
  },
  volcano: {
    maxDistanceKm: 30,
    maxTimeDiffMs: 180 * DAY_MS,
    useIntervalOverlap: true,
  },
  wildfire: {
    maxDistanceKm: 50,
    maxTimeDiffMs: 7 * DAY_MS,
    useIntervalOverlap: true,
  },
  flood: {
    maxDistanceKm: 100,
    maxTimeDiffMs: 7 * DAY_MS,
    useIntervalOverlap: true,
  },
  severe_storm: {
    maxDistanceKm: 300,
    maxTimeDiffMs: 48 * HOUR_MS,
    useIntervalOverlap: true,
  },
};

export const DEFAULT_DEDUPE_RULE: DedupeRule = {
  maxDistanceKm: 50,
  maxTimeDiffMs: 48 * HOUR_MS,
  useIntervalOverlap: true,
};

const SOURCE_PRIORITY_BY_TYPE: Partial<Record<EventType, readonly string[]>> = {
  earthquake: ['usgs', 'gdacs', 'eonet'],
  cyclone: ['gdacs', 'eonet', 'usgs'],
  volcano: ['gdacs', 'eonet', 'usgs'],
  wildfire: ['gdacs', 'eonet', 'usgs'],
};

function toRadians(deg: number): number {
  return (deg * Math.PI) / 180;
}

/**
 * Great-circle Haversine distance in kilometers between two [lng, lat] points.
 */
export function haversineDistanceKm(
  a: [number, number] | [number, number, number],
  b: [number, number] | [number, number, number],
): number {
  const dLat = toRadians(b[1] - a[1]);
  const dLng = toRadians(b[0] - a[0]);
  const lat1 = toRadians(a[1]);
  const lat2 = toRadians(b[1]);

  const sinDLat = Math.sin(dLat / 2);
  const sinDLng = Math.sin(dLng / 2);
  const h = sinDLat * sinDLat + Math.cos(lat1) * Math.cos(lat2) * sinDLng * sinDLng;
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}

function getRuleForType(type: EventType): DedupeRule {
  return DEDUPE_RULES_BY_TYPE[type] ?? DEFAULT_DEDUPE_RULE;
}

function computeTimeGapMs(a: Event, b: Event, useIntervalOverlap: boolean): number {
  const aStart = a.startTime.getTime();
  const bStart = b.startTime.getTime();

  if (!useIntervalOverlap) {
    return Math.abs(aStart - bStart);
  }

  const aEnd = Math.max(aStart, a.updatedTime.getTime());
  const bEnd = Math.max(bStart, b.updatedTime.getTime());

  if (aStart <= bEnd && bStart <= aEnd) {
    return 0;
  }
  return Math.min(Math.abs(aStart - bEnd), Math.abs(bStart - aEnd));
}

function getAllSources(event: Event): Set<string> {
  const sources = new Set<string>([event.source]);
  if (event.alsoReportedBy) {
    for (const entry of event.alsoReportedBy) {
      sources.add(entry.source);
    }
  }
  return sources;
}

function hasSourceOverlap(a: Event, b: Event): boolean {
  const sourcesA = getAllSources(a);
  for (const src of getAllSources(b)) {
    if (sourcesA.has(src)) {
      return true;
    }
  }
  return false;
}

/**
 * Determines whether two events represent the same real-world disaster from
 * different sources (same type + within distance threshold + within time window).
 */
export function areCrossSourceDuplicates(a: Event, b: Event): boolean {
  if (a.type !== b.type) {
    return false;
  }

  if (a.source === b.source && a.sourceId === b.sourceId) {
    return true;
  }

  // Never merge distinct events from the same source (e.g., two USGS aftershocks).
  if (hasSourceOverlap(a, b)) {
    return false;
  }

  const rule = getRuleForType(a.type);
  const timeGapMs = computeTimeGapMs(a, b, rule.useIntervalOverlap);
  if (timeGapMs > rule.maxTimeDiffMs) {
    return false;
  }

  const distanceKm = haversineDistanceKm(a.geometry.coordinates, b.geometry.coordinates);
  return distanceKm <= rule.maxDistanceKm;
}

/**
 * Scores how much structured information an event carries so the richest
 * record is kept as the canonical event during cross-source deduplication.
 */
export function scoreEventRichness(event: Event): number {
  let score = 0;

  if (event.magnitude !== undefined) score += 2;
  if (event.track && event.track.coordinates.length >= 2) score += 4;
  if (event.forecastTrack && event.forecastTrack.coordinates.length >= 2) score += 5;
  if (event.url) score += 1;

  const p = event.props;
  if (p) {
    if (p.windKnots !== undefined) score += 2;
    if (p.category) score += 2;
    if (p.pressureHpa !== undefined) score += 2;
    if (p.alertLevel) score += 2;
    if (p.country) score += 1;
    if (p.populationExposed !== undefined) score += 2;
    if (p.depthKm !== undefined) score += 2;
    if (p.areaKm2 !== undefined) score += 2;
    if (p.status) score += 1;
    if (p.description) {
      score += p.description.length > 40 ? 2 : 1;
    }
    if (p.timeline && p.timeline.length > 0) {
      score += 3;
    }
  }

  return score;
}

function getSourcePriorityRank(type: EventType, source: string): number {
  const list = SOURCE_PRIORITY_BY_TYPE[type];
  if (!list) {
    return 99;
  }
  const idx = list.indexOf(source);
  return idx === -1 ? 99 : idx;
}

function pickPrimaryEvent(a: Event, b: Event): [Event, Event] {
  const scoreA = scoreEventRichness(a);
  const scoreB = scoreEventRichness(b);

  if (scoreA !== scoreB) {
    return scoreA > scoreB ? [a, b] : [b, a];
  }

  const rankA = getSourcePriorityRank(a.type, a.source);
  const rankB = getSourcePriorityRank(b.type, b.source);
  if (rankA !== rankB) {
    return rankA < rankB ? [a, b] : [b, a];
  }

  const keyA = `${a.source}:${a.sourceId}`;
  const keyB = `${b.source}:${b.sourceId}`;
  return keyA <= keyB ? [a, b] : [b, a];
}

function mergeProps(primary?: EventProps, secondary?: EventProps): EventProps | undefined {
  if (!primary && !secondary) {
    return undefined;
  }
  const p = primary ?? {};
  const s = secondary ?? {};

  const merged: EventProps = {};

  if (p.windKnots !== undefined || s.windKnots !== undefined) {
    merged.windKnots = p.windKnots ?? s.windKnots;
  }
  if (p.category || s.category) {
    merged.category = p.category || s.category;
  }
  if (p.pressureHpa !== undefined || s.pressureHpa !== undefined) {
    merged.pressureHpa = p.pressureHpa ?? s.pressureHpa;
  }
  if (p.alertLevel || s.alertLevel) {
    merged.alertLevel = p.alertLevel || s.alertLevel;
  }
  if (p.country || s.country) {
    merged.country = p.country || s.country;
  }
  if (p.populationExposed !== undefined || s.populationExposed !== undefined) {
    merged.populationExposed = p.populationExposed ?? s.populationExposed;
  }
  if (p.depthKm !== undefined || s.depthKm !== undefined) {
    merged.depthKm = p.depthKm ?? s.depthKm;
  }
  if (p.areaKm2 !== undefined || s.areaKm2 !== undefined) {
    merged.areaKm2 = p.areaKm2 ?? s.areaKm2;
  }
  if (p.status || s.status) {
    // Prefer 'active' if either source reports the event is still active
    merged.status = p.status === 'active' || s.status === 'active' ? 'active' : (p.status || s.status);
  }

  if (p.description && s.description) {
    merged.description = p.description.length >= s.description.length ? p.description : s.description;
  } else if (p.description || s.description) {
    merged.description = p.description || s.description;
  }

  if (p.timeline && s.timeline) {
    const pHasForecast = p.timeline.some((pt) => pt.forecast);
    const sHasForecast = s.timeline.some((pt) => pt.forecast);
    if (pHasForecast !== sHasForecast) {
      merged.timeline = pHasForecast ? p.timeline : s.timeline;
    } else {
      merged.timeline = p.timeline.length >= s.timeline.length ? p.timeline : s.timeline;
    }
  } else if (p.timeline || s.timeline) {
    merged.timeline = p.timeline || s.timeline;
  }

  return Object.keys(merged).length > 0 ? merged : undefined;
}

function mergeAlsoReportedBy(
  primary: Event,
  secondary: Event,
): AlsoReportedByEntry[] | undefined {
  const map = new Map<string, AlsoReportedByEntry>();
  const primaryKey = `${primary.source}:${primary.sourceId}`;

  const addEntry = (entry: AlsoReportedByEntry): void => {
    const key = `${entry.source}:${entry.sourceId}`;
    if (key !== primaryKey) {
      map.set(key, { source: entry.source, sourceId: entry.sourceId });
    }
  };

  if (primary.alsoReportedBy) {
    for (const entry of primary.alsoReportedBy) addEntry(entry);
  }
  addEntry({ source: secondary.source, sourceId: secondary.sourceId });
  if (secondary.alsoReportedBy) {
    for (const entry of secondary.alsoReportedBy) addEntry(entry);
  }

  if (map.size === 0) {
    return undefined;
  }

  return Array.from(map.entries())
    .sort(([keyA], [keyB]) => keyA.localeCompare(keyB))
    .map(([, entry]) => entry);
}

/**
 * Merges two duplicate events, keeping the richest record as canonical,
 * backfilling any missing attributes from the secondary record, and storing
 * secondary source identifiers in `alsoReportedBy`.
 */
export function mergeDuplicateEvents(a: Event, b: Event): Event {
  const [primary, secondary] = pickPrimaryEvent(a, b);

  const severity = Math.max(primary.severity, secondary.severity) as EventSeverity;
  const startTime =
    primary.startTime.getTime() <= secondary.startTime.getTime()
      ? primary.startTime
      : secondary.startTime;
  const updatedTime =
    primary.updatedTime.getTime() >= secondary.updatedTime.getTime()
      ? primary.updatedTime
      : secondary.updatedTime;

  const track =
    primary.track && secondary.track
      ? primary.track.coordinates.length >= secondary.track.coordinates.length
        ? primary.track
        : secondary.track
      : (primary.track ?? secondary.track);

  const forecastTrack =
    primary.forecastTrack && secondary.forecastTrack
      ? primary.forecastTrack.coordinates.length >= secondary.forecastTrack.coordinates.length
        ? primary.forecastTrack
        : secondary.forecastTrack
      : (primary.forecastTrack ?? secondary.forecastTrack);

  const merged: Event = {
    source: primary.source,
    sourceId: primary.sourceId,
    type: primary.type,
    title: primary.title,
    severity,
    geometry: primary.geometry,
    startTime,
    updatedTime,
    url: primary.url || secondary.url,
  };

  if (primary.id) {
    merged.id = primary.id;
  }

  const magnitude = primary.magnitude ?? secondary.magnitude;
  if (magnitude !== undefined) {
    merged.magnitude = magnitude;
  }
  if (track) {
    merged.track = track;
  }
  if (forecastTrack) {
    merged.forecastTrack = forecastTrack;
  }

  const props = mergeProps(primary.props, secondary.props);
  if (props) {
    merged.props = props;
  }

  const alsoReportedBy = mergeAlsoReportedBy(primary, secondary);
  if (alsoReportedBy) {
    merged.alsoReportedBy = alsoReportedBy;
  }

  if (primary.raw !== undefined) {
    merged.raw = primary.raw;
  }

  return merged;
}

export interface DedupeBatchResult {
  events: Event[];
  mergedCount: number;
}

/**
 * Deduplicates a multi-source batch of events in-memory by same type,
 * distance threshold, and time window.
 */
export function deduplicateEvents(input: readonly Event[]): DedupeBatchResult {
  const byExactKey = new Map<string, Event>();
  for (const event of input) {
    const key = `${event.source}:${event.sourceId}`;
    const existing = byExactKey.get(key);
    byExactKey.set(key, existing ? mergeDuplicateEvents(existing, event) : event);
  }

  const uniqueEvents = Array.from(byExactKey.values());
  const byType = new Map<EventType, Event[]>();
  let mergedCount = 0;

  for (const candidate of uniqueEvents) {
    const bucket = byType.get(candidate.type) ?? [];
    let matchedIndex = -1;

    for (let i = 0; i < bucket.length; i++) {
      if (areCrossSourceDuplicates(bucket[i], candidate)) {
        matchedIndex = i;
        break;
      }
    }

    if (matchedIndex !== -1) {
      bucket[matchedIndex] = mergeDuplicateEvents(bucket[matchedIndex], candidate);
      mergedCount++;
    } else {
      bucket.push(candidate);
      byType.set(candidate.type, bucket);
    }
  }

  const events: Event[] = [];
  for (const bucket of byType.values()) {
    events.push(...bucket);
  }

  return { events, mergedCount };
}
