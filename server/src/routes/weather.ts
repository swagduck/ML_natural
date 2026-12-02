import type { FastifyInstance } from 'fastify';
import type { Collection, Filter } from 'mongodb';
import {
  WEATHER_MODELS,
  WEATHER_MODEL_CATALOG,
  type WeatherModelId,
  type WeatherModelSummary,
  type WeatherModelsResponse,
  type WeatherRunManifest,
} from '@disaster-globe/shared';

const STALE_THRESHOLD_MS = 12 * 60 * 60 * 1000;

export function parseWeatherModelParam(raw?: string): WeatherModelId | null {
  if (raw === undefined || raw.trim() === '') {
    return 'gfs';
  }
  const normalized = raw.trim().toLowerCase();
  if (normalized === 'gfs' || normalized === 'noaa_gfs' || normalized === 'noaa-gfs') {
    return 'gfs';
  }
  if (normalized === 'ifs' || normalized === 'ecmwf_ifs' || normalized === 'ecmwf-ifs') {
    return 'ifs';
  }
  if (
    normalized === 'aifs' ||
    normalized === 'ecmwf_aifs' ||
    normalized === 'ecmwf-aifs' ||
    normalized === 'aifs-single'
  ) {
    return 'aifs';
  }
  if (normalized === 'gfs_ml' || normalized === 'gfs-ml' || normalized === 'gfsml') {
    return 'gfs_ml';
  }
  if (
    normalized === 'gfs_ml2' ||
    normalized === 'gfs-ml2' ||
    normalized === 'gfsml2' ||
    normalized === 'gfs_ml_v2' ||
    normalized === 'gfs-ml-v2'
  ) {
    return 'gfs_ml2';
  }
  return null;
}

function buildModelFilter(modelId: WeatherModelId): Filter<WeatherRunManifest> {
  if (modelId === 'gfs') {
    // Backward compatibility with legacy Milestone 3 docs storing 'GFS' or omitting model
    return {
      status: 'complete',
      $or: [{ model: 'gfs' }, { model: 'GFS' }, { model: { $exists: false } }],
    };
  }
  if (modelId === 'ifs') {
    return {
      status: 'complete',
      model: { $in: ['ifs', 'IFS', 'ecmwf_ifs'] },
    };
  }
  if (modelId === 'gfs_ml') {
    return {
      status: 'complete',
      model: { $in: ['gfs_ml', 'GFS_ML', 'gfs-ml'] },
    };
  }
  if (modelId === 'gfs_ml2') {
    return {
      status: 'complete',
      model: { $in: ['gfs_ml2', 'GFS_ML2', 'gfs-ml2'] },
    };
  }
  return {
    status: 'complete',
    model: { $in: ['aifs', 'AIFS', 'ecmwf_aifs', 'aifs-single'] },
  };
}

function toIsoString(val: Date | string): string {
  return val instanceof Date ? val.toISOString() : String(val);
}

export async function registerWeatherRoutes(
  app: FastifyInstance,
  weatherRunsCollection: Collection<WeatherRunManifest>,
): Promise<void> {
  app.get('/api/weather/models', async (_request, reply) => {
    const nowMs = Date.now();
    const summaries: WeatherModelSummary[] = [];

    for (const modelId of WEATHER_MODELS) {
      const desc = WEATHER_MODEL_CATALOG[modelId];
      const latestRun = await weatherRunsCollection.findOne(buildModelFilter(modelId), {
        sort: { runTime: -1 },
        projection: {
          _id: 0,
          runId: 1,
          runTime: 1,
          cycle: 1,
          stepHours: 1,
          'frames.validTime': 1,
        },
      });

      if (!latestRun) {
        summaries.push({
          id: desc.id,
          label: desc.label,
          shortLabel: desc.shortLabel,
          kind: desc.kind,
          provider: desc.provider,
          color: desc.color,
          available: false,
          latestRunId: null,
          latestRunTime: null,
          cycle: null,
          stepHours: desc.defaultStepHours,
          frameCount: 0,
          validTimes: [],
          ageHours: null,
          isStale: true,
        });
        continue;
      }

      const runIso = toIsoString(latestRun.runTime);
      const runMs = Date.parse(runIso);
      const ageMs = Number.isNaN(runMs) ? null : Math.max(0, nowMs - runMs);
      const validTimes = (latestRun.frames ?? []).map((f) => toIsoString(f.validTime));

      summaries.push({
        id: desc.id,
        label: desc.label,
        shortLabel: desc.shortLabel,
        kind: desc.kind,
        provider: desc.provider,
        color: desc.color,
        available: validTimes.length > 0,
        latestRunId: latestRun.runId,
        latestRunTime: runIso,
        cycle: latestRun.cycle || `${runIso.slice(11, 13)}Z`,
        stepHours: latestRun.stepHours || desc.defaultStepHours,
        frameCount: validTimes.length,
        validTimes,
        ageHours: ageMs !== null ? Math.round((ageMs / 3_600_000) * 10) / 10 : null,
        isStale: ageMs !== null ? ageMs > STALE_THRESHOLD_MS : false,
      });
    }

    const payload: WeatherModelsResponse = {
      models: summaries,
      generatedAt: new Date(nowMs).toISOString(),
    };

    reply.header('Cache-Control', 'public, max-age=60');
    return payload;
  });

  app.get<{ Querystring: { model?: unknown } }>('/api/weather/manifest', async (request, reply) => {
    if (request.query.model !== undefined && typeof request.query.model !== 'string') {
      return reply.code(400).send({
        error: 'Invalid "model" parameter. Expected a string value.',
      });
    }
    const modelId = parseWeatherModelParam(request.query.model);
    if (!modelId) {
      return reply.code(400).send({
        error: `Invalid "model" parameter "${request.query.model}". Expected one of: gfs, ifs, aifs, gfs_ml.`,
      });
    }

    const latestRun = await weatherRunsCollection.findOne(buildModelFilter(modelId), {
      sort: { runTime: -1 },
      projection: { _id: 0 },
    });

    if (!latestRun) {
      return reply.code(404).send({
        error: `No complete weather run available yet for model "${modelId}".`,
      });
    }

    const desc = WEATHER_MODEL_CATALOG[modelId];
    const enriched: WeatherRunManifest = {
      ...latestRun,
      model: modelId,
      modelLabel: latestRun.modelLabel ?? desc.label,
      modelKind: latestRun.modelKind ?? desc.kind,
      provider: latestRun.provider ?? desc.provider,
    };

    reply.header('Cache-Control', 'public, max-age=60');
    return enriched;
  });
}
