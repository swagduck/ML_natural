import type { CycloneModelTrack } from './weather.js';

export const EVENT_TYPES = [
  'earthquake',
  'cyclone',
  'flood',
  'volcano',
  'drought',
  'wildfire',
  'severe_storm',
  'landslide',
  'sea_lake_ice',
  'dust_haze',
  'tsunami',
  'other',
] as const;

export type EventType = (typeof EVENT_TYPES)[number];

/**
 * Normalized severity scale shared across all event sources:
 * 0 = Minor / Low
 * 1 = Light / Moderate (GDACS Green)
 * 2 = Strong / High    (GDACS Orange)
 * 3 = Major / Severe   (GDACS Red)
 */
export type EventSeverity = 0 | 1 | 2 | 3;

export type AlertLevel = 'green' | 'yellow' | 'orange' | 'red';

export interface GeoJsonPoint {
  type: 'Point';
  /** [longitude, latitude] or [longitude, latitude, elevation/depth] */
  coordinates: [number, number] | [number, number, number];
}

export interface GeoJsonLineString {
  type: 'LineString';
  coordinates: Array<[number, number] | [number, number, number]>;
}

export interface CycloneTimelinePoint {
  time?: string;
  label?: string;
  coordinates: [number, number];
  windKnots?: number;
  category?: string;
  forecast: boolean;
}

export interface EventProps {
  windKnots?: number;
  category?: string;
  pressureHpa?: number;
  alertLevel?: AlertLevel;
  country?: string;
  populationExposed?: number;
  depthKm?: number;
  areaKm2?: number;
  status?: 'active' | 'ended' | string;
  description?: string;
  timeline?: CycloneTimelinePoint[];
  /** Multi-model cyclone vortex forecast tracks (GFS, IFS, AIFS) */
  modelTracks?: CycloneModelTrack[];
}

export interface AlsoReportedByEntry {
  source: string;
  sourceId: string;
}

/**
 * Normalized disaster/weather Event shared by all ingest adapters,
 * stored in MongoDB, and served by the API.
 */
export interface Event<TTime = Date> {
  /** Stable API identifier for GET /api/events/:id */
  id?: string;
  source: string;
  sourceId: string;
  type: EventType;
  title: string;
  severity: EventSeverity;
  magnitude?: number;
  geometry: GeoJsonPoint;
  /** Past positions track (e.g., tropical cyclones / storms) */
  track?: GeoJsonLineString;
  /** Forecast positions track (e.g., tropical cyclones) */
  forecastTrack?: GeoJsonLineString;
  startTime: TTime;
  updatedTime: TTime;
  url: string;
  props?: EventProps;
  alsoReportedBy?: AlsoReportedByEntry[];
  raw?: Record<string, unknown>;
}

/** JSON-serialized representation of Event returned over HTTP. */
export type SerializedEvent = Event<string>;

/** Summary counts returned by GET /api/stats. */
export interface EventStats {
  total: number;
  byType: Partial<Record<EventType, number>>;
  bySeverity: Record<'0' | '1' | '2' | '3', number>;
}
