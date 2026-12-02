import type {
  CycloneVerificationResponse,
  DriftMonitorResponse,
  EventStats,
  SerializedEvent,
  SerializedWeatherRunManifest,
  StationEvalDomain,
  StationEvalVariable,
  StationEvaluationResponse,
  StationM7EvaluationResponse,
  TrainingReportResponse,
  VerificationRegion,
  VerificationSummaryResponse,
  VerificationVariable,
  WeatherModelId,
  WeatherModelsResponse,
} from '@disaster-globe/shared';

const DEFAULT_API_BASE_URL = 'http://localhost:3001';

export type TimeRangeOption = 'active' | '24h' | '7d' | '30d';

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (configured !== undefined) {
    return configured.trim().replace(/\/+$/, '');
  }
  return import.meta.env.DEV ? DEFAULT_API_BASE_URL : '';
}

function buildTimeRangeParams(timeRange: TimeRangeOption): URLSearchParams {
  const params = new URLSearchParams();
  const now = Date.now();
  const HOUR_MS = 60 * 60 * 1000;

  if (timeRange === '24h') {
    params.set('since', new Date(now - 24 * HOUR_MS).toISOString());
  } else if (timeRange === '7d') {
    params.set('since', new Date(now - 7 * 24 * HOUR_MS).toISOString());
  } else if (timeRange === '30d') {
    params.set('since', new Date(now - 30 * 24 * HOUR_MS).toISOString());
  }
  return params;
}

/**
 * Fetches lightweight active events from GET /api/events.
 */
export async function fetchEvents(
  timeRange: TimeRangeOption,
  signal?: AbortSignal,
): Promise<SerializedEvent[]> {
  const params = buildTimeRangeParams(timeRange);
  const query = params.toString();
  const url = `${getApiBaseUrl()}/api/events${query ? `?${query}` : ''}`;

  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (!response.ok) {
    throw new Error(`Failed to fetch events (HTTP ${response.status})`);
  }

  const data: unknown = await response.json();
  if (!Array.isArray(data)) {
    throw new Error('Unexpected /api/events response: expected a JSON array');
  }

  return data as SerializedEvent[];
}

/**
 * Fetches the full normalized event document (including description, tracks,
 * timeline, modelTracks, and alsoReportedBy) from GET /api/events/:id.
 */
export async function fetchEventById(
  id: string,
  signal?: AbortSignal,
): Promise<SerializedEvent> {
  const url = `${getApiBaseUrl()}/api/events/${encodeURIComponent(id)}`;
  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (!response.ok) {
    throw new Error(`Failed to load event details (HTTP ${response.status})`);
  }

  return (await response.json()) as SerializedEvent;
}

/**
 * Fetches active counts grouped by type and severity from GET /api/stats.
 */
export async function fetchStats(
  timeRange: TimeRangeOption,
  signal?: AbortSignal,
): Promise<EventStats> {
  const params = buildTimeRangeParams(timeRange);
  const query = params.toString();
  const url = `${getApiBaseUrl()}/api/stats${query ? `?${query}` : ''}`;

  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (!response.ok) {
    throw new Error(`Failed to fetch stats (HTTP ${response.status})`);
  }

  return (await response.json()) as EventStats;
}

/**
 * Fetches available weather models and their latest complete run metadata.
 */
export async function fetchWeatherModels(
  signal?: AbortSignal,
): Promise<WeatherModelsResponse> {
  const url = `${getApiBaseUrl()}/api/weather/models`;
  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (!response.ok) {
    throw new Error(`Failed to fetch weather models (HTTP ${response.status})`);
  }

  return (await response.json()) as WeatherModelsResponse;
}

/**
 * Fetches the latest complete run manifest for a given model (default 'gfs').
 * Returns null if no run exists yet (HTTP 404).
 */
export async function fetchWeatherManifest(
  model: WeatherModelId = 'gfs',
  signal?: AbortSignal,
): Promise<SerializedWeatherRunManifest | null> {
  const url = `${getApiBaseUrl()}/api/weather/manifest?model=${encodeURIComponent(model)}`;
  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (response.status === 404) {
    return null;
  }

  if (!response.ok) {
    throw new Error(`Failed to fetch ${model} weather manifest (HTTP ${response.status})`);
  }

  return (await response.json()) as SerializedWeatherRunManifest;
}

export async function fetchVerificationSummary(
  params: {
    region: VerificationRegion;
    variable: VerificationVariable;
    model?: WeatherModelId;
    truth?: string;
  },
  signal?: AbortSignal,
): Promise<VerificationSummaryResponse> {
  const qs = new URLSearchParams({
    region: params.region,
    variable: params.variable,
  });
  if (params.model) qs.set('model', params.model);
  if (params.truth) qs.set('truth', params.truth);

  const url = `${getApiBaseUrl()}/api/verification/summary?${qs.toString()}`;
  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (!response.ok) {
    throw new Error(`Failed to fetch verification summary (HTTP ${response.status})`);
  }

  return (await response.json()) as VerificationSummaryResponse;
}

export async function fetchCycloneVerification(
  params?: { truthLevel?: 'provisional' | 'final'; model?: WeatherModelId },
  signal?: AbortSignal,
): Promise<CycloneVerificationResponse> {
  const qs = new URLSearchParams();
  if (params?.truthLevel) qs.set('truthLevel', params.truthLevel);
  if (params?.model) qs.set('model', params.model);
  const query = qs.toString();

  const url = `${getApiBaseUrl()}/api/verification/cyclones${query ? `?${query}` : ''}`;
  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (!response.ok) {
    throw new Error(`Failed to fetch cyclone verification (HTTP ${response.status})`);
  }

  return (await response.json()) as CycloneVerificationResponse;
}

export async function fetchTrainingReport(
  signal?: AbortSignal,
): Promise<TrainingReportResponse | null> {
  const url = `${getApiBaseUrl()}/api/verification/training-report`;
  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (response.status === 404) {
    return null;
  }

  if (!response.ok) {
    throw new Error(`Failed to fetch ML training report (HTTP ${response.status})`);
  }

  return (await response.json()) as TrainingReportResponse;
}

export async function fetchDriftMonitor(
  signal?: AbortSignal,
): Promise<DriftMonitorResponse | null> {
  const url = `${getApiBaseUrl()}/api/verification/drift`;
  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (response.status === 404) {
    return null;
  }

  if (!response.ok) {
    throw new Error(`Failed to fetch drift monitor report (HTTP ${response.status})`);
  }

  return (await response.json()) as DriftMonitorResponse;
}

export async function fetchStationEvaluation(
  params?: {
    variable?: StationEvalVariable;
    region?: StationEvalDomain;
    stationId?: string;
    includeScatter?: boolean;
  },
  signal?: AbortSignal,
): Promise<StationEvaluationResponse | null> {
  const qs = new URLSearchParams();
  if (params?.variable) qs.set('variable', params.variable);
  if (params?.region) qs.set('region', params.region);
  if (params?.stationId) qs.set('stationId', params.stationId);
  if (params?.includeScatter === false) qs.set('includeScatter', 'false');
  const query = qs.toString();

  const url = `${getApiBaseUrl()}/api/verification/stations${query ? `?${query}` : ''}`;
  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (response.status === 404) {
    return null;
  }

  if (!response.ok) {
    throw new Error(`Failed to fetch station verification report (HTTP ${response.status})`);
  }

  return (await response.json()) as StationEvaluationResponse;
}

export async function fetchStationM7Evaluation(
  signal?: AbortSignal,
): Promise<StationM7EvaluationResponse | null> {
  const url = `${getApiBaseUrl()}/api/verification/stations-m7`;
  const response = await fetch(url, {
    headers: { Accept: 'application/json' },
    signal,
  });

  if (response.status === 404) {
    return null;
  }

  if (!response.ok) {
    throw new Error(`Failed to fetch M7 station-trained report (HTTP ${response.status})`);
  }

  return (await response.json()) as StationM7EvaluationResponse;
}
