import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { FastifyInstance } from 'fastify';
import type { Collection } from 'mongodb';
import {
  STATION_EVAL_DOMAINS,
  VERIFICATION_REGIONS,
  VERIFICATION_VARIABLES,
  WEATHER_MODELS,
  WEATHER_MODEL_CATALOG,
  type CycloneForecastRecord,
  type CycloneModelTrack,
  type CycloneVerificationModelSeries,
  type CycloneVerificationRecord,
  type CycloneVerificationResponse,
  type StationEvalDomain,
  type StationEvalVariable,
  type StationEvaluationResponse,
  type StationVariableSuite,
  type VerificationModelSeries,
  type VerificationRecord,
  type VerificationRegion,
  type VerificationSummaryResponse,
  type VerificationVariable,
  type WeatherModelId,
} from '@disaster-globe/shared';
import { parseWeatherModelParam } from './weather.js';

const DEFAULT_OWN_ANALYSIS_NOTE =
  "Note: scoring a forecast against its own center's analysis favors that model; multi-center mean (GFS+IFS) or ERA5 reduces single-center bias.";

const UNIT_BY_VAR: Record<VerificationVariable, string> = {
  temp: 'K',
  wind: 'm/s',
  pressure: 'hPa',
};

function toIsoOrNull(val: Date | string | null | undefined): string | null {
  if (!val) return null;
  return val instanceof Date ? val.toISOString() : String(val);
}

const TRUTH_ID_PATTERN = /^[a-z0-9_-]{1,40}$/i;
const STATION_ID_PATTERN = /^[A-Za-z0-9_-]{4,24}$/;
const STATION_EVAL_VARIABLES: readonly StationEvalVariable[] = ['t2m', 't2m_raw', 'wind'];

interface VerificationStationsQuery {
  variable?: unknown;
  region?: unknown;
  stationId?: unknown;
  includeScatter?: unknown;
}

function filterStationSuiteForQuery(
  suite: StationVariableSuite,
  region: StationEvalDomain | null,
  stationId: string | null,
  includeScatter: boolean,
): StationVariableSuite {
  const { perStation: origPerStation, scatterByStation: origScatter, ...rest } = suite;
  let perStation = origPerStation;
  if (perStation && region && region !== 'box') {
    perStation = perStation.filter((st) => {
      if (region === 'vietnam') return st.isVietnam;
      if (region === 'rest_of_box') return !st.isVietnam;
      if (region === 'inland_only') return !st.isCoastalOrIsland;
      if (region === 'coastal_island_only') return st.isCoastalOrIsland;
      if (region === 'vietnam_inland_only') return st.isVietnam && !st.isCoastalOrIsland;
      return st.region === region;
    });
  }
  if (perStation && stationId) {
    perStation = perStation.filter((st) => st.id === stationId);
  }

  let scatterByStation = origScatter;
  if (!includeScatter) {
    scatterByStation = undefined;
  } else if (scatterByStation && stationId) {
    scatterByStation = scatterByStation[stationId]
      ? { [stationId]: scatterByStation[stationId] }
      : {};
  } else if (scatterByStation && perStation && region && region !== 'box') {
    const allowed = new Set(perStation.map((s) => s.id));
    scatterByStation = Object.fromEntries(
      Object.entries(scatterByStation).filter(([id]) => allowed.has(id)),
    );
  }

  return {
    ...rest,
    ...(perStation !== undefined ? { perStation } : {}),
    ...(scatterByStation !== undefined ? { scatterByStation } : {}),
  };
}

interface VerificationSummaryQuery {
  model?: unknown;
  region?: unknown;
  variable?: unknown;
  truth?: unknown;
}

interface VerificationCyclonesQuery {
  model?: unknown;
  truthLevel?: unknown;
}

export async function registerVerificationRoutes(
  app: FastifyInstance,
  verificationCollection: Collection<VerificationRecord>,
  cycloneVerificationCollection: Collection<CycloneVerificationRecord>,
  cycloneForecastsCollection?: Collection<CycloneForecastRecord>,
): Promise<void> {
  app.get<{ Querystring: VerificationSummaryQuery }>(
    '/api/verification/summary',
    async (request, reply) => {
      for (const key of ['region', 'variable', 'model', 'truth'] as const) {
        const val = request.query[key];
        if (val !== undefined && typeof val !== 'string') {
          return reply.code(400).send({
            error: `Invalid "${key}" parameter. Expected a string value.`,
          });
        }
      }

      const rawRegion = ((request.query.region as string | undefined) ?? 'global')
        .trim()
        .toLowerCase();
      if (!VERIFICATION_REGIONS.includes(rawRegion as VerificationRegion)) {
        return reply.code(400).send({
          error: `Invalid "region" parameter. Expected one of: ${VERIFICATION_REGIONS.join(', ')}.`,
        });
      }
      const region = rawRegion as VerificationRegion;

      const rawVar = ((request.query.variable as string | undefined) ?? 'temp')
        .trim()
        .toLowerCase();
      if (!VERIFICATION_VARIABLES.includes(rawVar as VerificationVariable)) {
        return reply.code(400).send({
          error: `Invalid "variable" parameter. Expected one of: ${VERIFICATION_VARIABLES.join(', ')}.`,
        });
      }
      const variable = rawVar as VerificationVariable;

      const rawModelQuery = request.query.model as string | undefined;
      let requestedModels: WeatherModelId[] = [...WEATHER_MODELS];
      if (rawModelQuery && rawModelQuery.trim() !== '') {
        const parsedModels: WeatherModelId[] = [];
        for (const part of rawModelQuery.split(',')) {
          const m = parseWeatherModelParam(part);
          if (!m) {
            return reply.code(400).send({
              error: `Invalid "model" parameter "${part.trim()}". Expected one of: gfs, ifs, aifs, gfs_ml, gfs_ml2.`,
            });
          }
          if (!parsedModels.includes(m)) {
            parsedModels.push(m);
          }
        }
        requestedModels = parsedModels;
      }

      const rawTruthQuery = request.query.truth as string | undefined;
      if (rawTruthQuery !== undefined && rawTruthQuery.trim() !== '') {
        if (!TRUTH_ID_PATTERN.test(rawTruthQuery.trim())) {
          return reply.code(400).send({
            error: 'Invalid "truth" parameter.',
          });
        }
      }

      // Fetch all records matching region + variable + requested models so we can list available truth sources
      const allDocs = await verificationCollection
        .find(
          {
            region,
            variable,
            model: { $in: requestedModels },
          },
          { projection: { _id: 0 } },
        )
        .sort({ leadHour: 1 })
        .toArray();

      const truthLabelById = new Map<string, string>();
      for (const doc of allDocs) {
        if (!truthLabelById.has(doc.truthSource)) {
          truthLabelById.set(doc.truthSource, doc.truthLabel || doc.truthSource);
        }
      }

      const availableTruthSources = Array.from(truthLabelById.entries()).map(([id, label]) => ({
        id,
        label,
      }));

      // Default truth selection: prefer ERA5 when available, else GFS+IFS consensus mean, else first available
      let selectedTruth: string | null = null;
      if (rawTruthQuery && rawTruthQuery.trim() !== '') {
        const reqTruth = rawTruthQuery.trim();
        selectedTruth = truthLabelById.has(reqTruth) ? reqTruth : reqTruth;
      } else if (truthLabelById.has('era5')) {
        selectedTruth = 'era5';
      } else if (truthLabelById.has('consensus_gfs_ifs')) {
        selectedTruth = 'consensus_gfs_ifs';
      } else if (availableTruthSources.length > 0) {
        selectedTruth = availableTruthSources[0].id;
      }

      const filtered = selectedTruth
        ? allDocs.filter((doc) => doc.truthSource === selectedTruth)
        : [];

      let periodStartMs: number | null = null;
      let periodEndMs: number | null = null;
      let maxSampleRuns = 0;
      let biasNote = DEFAULT_OWN_ANALYSIS_NOTE;

      const byModel = new Map<WeatherModelId, VerificationRecord[]>();
      for (const m of requestedModels) {
        byModel.set(m, []);
      }

      for (const doc of filtered) {
        byModel.get(doc.model)?.push(doc);
        if (doc.n > maxSampleRuns) {
          maxSampleRuns = doc.n;
        }
        if (doc.ownAnalysisBiasNote) {
          biasNote = doc.ownAnalysisBiasNote;
        }
        const ps = toIsoOrNull(doc.periodStart);
        const pe = toIsoOrNull(doc.periodEnd);
        if (ps) {
          const ms = Date.parse(ps);
          if (!Number.isNaN(ms) && (periodStartMs === null || ms < periodStartMs)) {
            periodStartMs = ms;
          }
        }
        if (pe) {
          const ms = Date.parse(pe);
          if (!Number.isNaN(ms) && (periodEndMs === null || ms > periodEndMs)) {
            periodEndMs = ms;
          }
        }
      }

      const series: VerificationModelSeries[] = requestedModels.map((modelId) => {
        const desc = WEATHER_MODEL_CATALOG[modelId];
        const rows = (byModel.get(modelId) ?? []).sort((a, b) => a.leadHour - b.leadHour);
        return {
          model: desc.id,
          label: desc.label,
          shortLabel: desc.shortLabel,
          kind: desc.kind,
          color: desc.color,
          points: rows.map((r) => ({
            leadHour: r.leadHour,
            rmse: r.rmse,
            persistenceRmse: r.persistenceRmse,
            bias: r.bias,
            skillScore: r.skillScore,
            n: r.n,
          })),
        };
      });

      const response: VerificationSummaryResponse = {
        region,
        variable,
        unit: filtered[0]?.unit ?? UNIT_BY_VAR[variable],
        truthSource: selectedTruth,
        truthLabel:
          (selectedTruth && truthLabelById.get(selectedTruth)) ??
          'GFS + IFS Analysis Mean (pending runs)',
        availableTruthSources,
        ownAnalysisBiasNote: biasNote,
        periodStart: periodStartMs !== null ? new Date(periodStartMs).toISOString() : null,
        periodEnd: periodEndMs !== null ? new Date(periodEndMs).toISOString() : null,
        maxSampleRuns,
        smallSampleWarning: maxSampleRuns < 10,
        series,
      };

      reply.header('Cache-Control', 'public, max-age=60');
      return response;
    },
  );

  app.get<{ Querystring: VerificationCyclonesQuery }>(
    '/api/verification/cyclones',
    async (request, reply) => {
      for (const key of ['model', 'truthLevel'] as const) {
        const val = request.query[key];
        if (val !== undefined && typeof val !== 'string') {
          return reply.code(400).send({
            error: `Invalid "${key}" parameter. Expected a string value.`,
          });
        }
      }

      const rawModelQuery = request.query.model as string | undefined;
      let requestedModels: WeatherModelId[] = [...WEATHER_MODELS];
      if (rawModelQuery && rawModelQuery.trim() !== '') {
        const parsedModels: WeatherModelId[] = [];
        for (const part of rawModelQuery.split(',')) {
          const m = parseWeatherModelParam(part);
          if (!m) {
            return reply.code(400).send({
              error: `Invalid "model" parameter "${part.trim()}". Expected one of: gfs, ifs, aifs, gfs_ml, gfs_ml2.`,
            });
          }
          if (!parsedModels.includes(m)) {
            parsedModels.push(m);
          }
        }
        requestedModels = parsedModels;
      }

      const rawLevel = (request.query.truthLevel as string | undefined)?.trim().toLowerCase();
      if (rawLevel && rawLevel !== 'provisional' && rawLevel !== 'final') {
        return reply.code(400).send({
          error: 'Invalid "truthLevel" parameter. Expected "provisional" or "final".',
        });
      }

      const allDocs = await cycloneVerificationCollection
        .find({ model: { $in: requestedModels } }, { projection: { _id: 0 } })
        .sort({ leadHour: 1 })
        .toArray();

      const levelsSet = new Set<'provisional' | 'final'>();
      for (const doc of allDocs) {
        if (doc.truthLevel === 'provisional' || doc.truthLevel === 'final') {
          levelsSet.add(doc.truthLevel);
        }
      }
      const availableTruthLevels = Array.from(levelsSet);

      let selectedLevel: 'provisional' | 'final' | null = null;
      if (rawLevel === 'provisional' || rawLevel === 'final') {
        selectedLevel = rawLevel;
      } else if (levelsSet.has('final')) {
        selectedLevel = 'final';
      } else if (levelsSet.has('provisional')) {
        selectedLevel = 'provisional';
      }

      const filtered = selectedLevel
        ? allDocs.filter((d) => d.truthLevel === selectedLevel)
        : [];

      const stormSet = new Set<string>();
      let maxSamples = 0;
      let periodStartMs: number | null = null;
      let periodEndMs: number | null = null;

      const byModel = new Map<WeatherModelId, CycloneVerificationRecord[]>();
      for (const m of requestedModels) {
        byModel.set(m, []);
      }

      for (const doc of filtered) {
        byModel.get(doc.model)?.push(doc);
        if (doc.n > maxSamples) {
          maxSamples = doc.n;
        }
        for (const sid of doc.stormIds ?? []) {
          stormSet.add(sid);
        }
        const ps = toIsoOrNull(doc.periodStart);
        const pe = toIsoOrNull(doc.periodEnd);
        if (ps) {
          const ms = Date.parse(ps);
          if (!Number.isNaN(ms) && (periodStartMs === null || ms < periodStartMs)) {
            periodStartMs = ms;
          }
        }
        if (pe) {
          const ms = Date.parse(pe);
          if (!Number.isNaN(ms) && (periodEndMs === null || ms > periodEndMs)) {
            periodEndMs = ms;
          }
        }
      }

      const series: CycloneVerificationModelSeries[] = requestedModels.map((modelId) => {
        const desc = WEATHER_MODEL_CATALOG[modelId];
        const rows = (byModel.get(modelId) ?? []).sort((a, b) => a.leadHour - b.leadHour);
        return {
          model: desc.id,
          label: desc.label,
          shortLabel: desc.shortLabel,
          kind: desc.kind,
          color: desc.color,
          points: rows.map((r) => ({
            leadHour: r.leadHour,
            meanErrorKm: r.meanErrorKm,
            medianErrorKm: r.medianErrorKm,
            n: r.n,
            nStorms: r.nStorms,
          })),
        };
      });

      // Also include latest tracked storms & their per-model tracks for inspection
      const trackedStorms: CycloneVerificationResponse['trackedStorms'] = [];
      if (cycloneForecastsCollection) {
        const recentForecasts = await cycloneForecastsCollection
          .find({}, { projection: { _id: 0 } })
          .sort({ initTime: -1 })
          .limit(60)
          .toArray();

        const stormMap = new Map<
          string,
          { eventId: string; stormName: string; byModel: Map<WeatherModelId, CycloneModelTrack> }
        >();

        for (const fc of recentForecasts) {
          let entry = stormMap.get(fc.eventId);
          if (!entry) {
            entry = {
              eventId: fc.eventId,
              stormName: fc.stormName,
              byModel: new Map(),
            };
            stormMap.set(fc.eventId, entry);
          }
          if (!entry.byModel.has(fc.model)) {
            entry.byModel.set(fc.model, {
              model: fc.model,
              initTime: toIsoOrNull(fc.initTime) ?? '',
              runId: fc.runId,
              lostAtLeadH: fc.lostAtLeadH,
              points: fc.points,
            });
          }
        }

        for (const entry of stormMap.values()) {
          trackedStorms.push({
            eventId: entry.eventId,
            stormName: entry.stormName,
            models: WEATHER_MODELS.map((m) => entry.byModel.get(m)).filter(
              (t): t is CycloneModelTrack => Boolean(t),
            ),
          });
        }
      }

      const totalStorms = stormSet.size;
      const response: CycloneVerificationResponse = {
        truthLevel: selectedLevel,
        truthSource:
          filtered[0]?.truthSource ??
          (selectedLevel === 'final'
            ? 'NOAA NCEI IBTrACS v04r01 (final)'
            : 'GDACS observed track (provisional)'),
        availableTruthLevels,
        periodStart: periodStartMs !== null ? new Date(periodStartMs).toISOString() : null,
        periodEnd: periodEndMs !== null ? new Date(periodEndMs).toISOString() : null,
        totalStorms,
        maxSamples,
        smallSampleWarning: totalStorms < 5,
        series,
        trackedStorms,
      };

      reply.header('Cache-Control', 'public, max-age=60');
      return response;
    },
  );

  // Serve Milestone 5 SE Asia ML Training & Evaluation Report JSON (runtime weather dir, else committed ml/models bundle)
  const routeDir = path.dirname(fileURLToPath(import.meta.url));
  const trainingReportPath = path.resolve(routeDir, '../../public/weather/training_report.json');
  const bundledTrainingReportPath = path.resolve(routeDir, '../../../ml/models/evaluation_report.json');
  const driftMonitorPath = path.resolve(routeDir, '../../public/weather/drift_monitor.json');
  const stationReportPath = path.resolve(routeDir, '../../public/weather/station_evaluation.json');
  const bundledStationReportPath = path.resolve(routeDir, '../../../ml/models/station_evaluation.json');
  const stationM7ReportPath = path.resolve(routeDir, '../../public/weather/station_m7_evaluation.json');
  const bundledStationM7ReportPath = path.resolve(routeDir, '../../../ml/models/station_m7_evaluation.json');

  app.get('/api/verification/training-report', async (_request, reply) => {
    for (const candidate of [trainingReportPath, bundledTrainingReportPath]) {
      try {
        const raw = await fs.readFile(candidate, 'utf-8');
        const parsed = JSON.parse(raw);
        reply.header('Cache-Control', 'public, max-age=60');
        return parsed;
      } catch (err) {
        const code = (err as NodeJS.ErrnoException)?.code;
        if (code === 'ENOENT') {
          continue;
        }
        throw err;
      }
    }
    return reply.code(404).send({
      error: 'ML training report not yet generated.',
    });
  });

  // Serve rolling 14-day / 30-day GFS-ML vs raw GFS closeness-to-ERA5 drift monitor JSON
  app.get('/api/verification/drift', async (_request, reply) => {
    try {
      const raw = await fs.readFile(driftMonitorPath, 'utf-8');
      const parsed = JSON.parse(raw);
      reply.header('Cache-Control', 'public, max-age=60');
      return parsed;
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code === 'ENOENT') {
        return reply.code(404).send({
          error: 'Drift monitor report not yet generated.',
        });
      }
      throw err;
    }
  });

  // Serve Milestone 6 NOAA GHCNh weather-station verification report (aggregated metrics & station metadata only; zero raw obs)
  app.get<{ Querystring: VerificationStationsQuery }>(
    '/api/verification/stations',
    async (request, reply) => {
      for (const key of ['variable', 'region', 'stationId', 'includeScatter'] as const) {
        const val = request.query[key];
        if (val !== undefined && typeof val !== 'string') {
          return reply.code(400).send({
            error: `Invalid "${key}" parameter. Expected a string value.`,
          });
        }
      }

      const rawVar = (request.query.variable as string | undefined)?.trim().toLowerCase();
      let filterVar: StationEvalVariable | null = null;
      if (rawVar && rawVar !== '') {
        if (!STATION_EVAL_VARIABLES.includes(rawVar as StationEvalVariable)) {
          return reply.code(400).send({
            error: `Invalid "variable" parameter. Expected one of: ${STATION_EVAL_VARIABLES.join(', ')}.`,
          });
        }
        filterVar = rawVar as StationEvalVariable;
      }

      const rawRegion = (request.query.region as string | undefined)?.trim().toLowerCase();
      let filterRegion: StationEvalDomain | null = null;
      if (rawRegion && rawRegion !== '') {
        if (!STATION_EVAL_DOMAINS.includes(rawRegion as StationEvalDomain)) {
          return reply.code(400).send({
            error: `Invalid "region" parameter. Expected one of: ${STATION_EVAL_DOMAINS.join(', ')}.`,
          });
        }
        filterRegion = rawRegion as StationEvalDomain;
      }

      const rawStationId = (request.query.stationId as string | undefined)?.trim();
      let filterStationId: string | null = null;
      if (rawStationId && rawStationId !== '') {
        if (!STATION_ID_PATTERN.test(rawStationId)) {
          return reply.code(400).send({
            error: 'Invalid "stationId" parameter.',
          });
        }
        filterStationId = rawStationId.toUpperCase();
      }

      const rawIncludeScatter = (request.query.includeScatter as string | undefined)?.trim().toLowerCase();
      let includeScatter = true;
      if (rawIncludeScatter && rawIncludeScatter !== '') {
        if (rawIncludeScatter === 'true' || rawIncludeScatter === '1') {
          includeScatter = true;
        } else if (rawIncludeScatter === 'false' || rawIncludeScatter === '0') {
          includeScatter = false;
        } else {
          return reply.code(400).send({
            error: 'Invalid "includeScatter" parameter. Expected "true" or "false".',
          });
        }
      }

      let parsed: StationEvaluationResponse | null = null;
      for (const candidate of [stationReportPath, bundledStationReportPath]) {
        try {
          const raw = await fs.readFile(candidate, 'utf-8');
          parsed = JSON.parse(raw) as StationEvaluationResponse;
          break;
        } catch (err) {
          const code = (err as NodeJS.ErrnoException)?.code;
          if (code === 'ENOENT') {
            continue;
          }
          throw err;
        }
      }

      if (!parsed) {
        return reply.code(404).send({
          error: 'Station verification report not yet generated.',
        });
      }

      reply.header('Cache-Control', 'public, max-age=60');
      if (!filterVar && !filterRegion && !filterStationId && includeScatter) {
        return parsed;
      }

      const nextVars: Partial<Record<StationEvalVariable, StationVariableSuite>> = {};
      const targetVars: StationEvalVariable[] = filterVar ? [filterVar] : ['t2m', 't2m_raw', 'wind'];
      for (const vk of targetVars) {
        const suite = parsed.variables[vk];
        if (suite) {
          nextVars[vk] = filterStationSuiteForQuery(suite, filterRegion, filterStationId, includeScatter);
        }
      }

      return {
        ...parsed,
        variables: nextVars,
      };
    },
  );

  // Serve Milestone 7 station-trained multi-cycle evaluation report (S1/S2 CIs, LST & distance charts, gate outcomes)
  app.get<{ Querystring: { variable?: unknown } }>(
    '/api/verification/stations-m7',
    async (request, reply) => {
      const rawVarVal = request.query.variable;
      if (rawVarVal !== undefined && typeof rawVarVal !== 'string') {
        return reply.code(400).send({
          error: 'Invalid "variable" parameter. Expected a string value.',
        });
      }
      const rawVar = rawVarVal?.trim().toLowerCase();
      let filterVar: 't2m' | 'wind' | null = null;
      if (rawVar && rawVar !== '') {
        if (rawVar !== 't2m' && rawVar !== 'wind') {
          return reply.code(400).send({
            error: 'Invalid "variable" parameter. Expected one of: t2m, wind.',
          });
        }
        filterVar = rawVar;
      }

      let parsed: Record<string, unknown> | null = null;
      for (const candidate of [stationM7ReportPath, bundledStationM7ReportPath]) {
        try {
          const raw = await fs.readFile(candidate, 'utf-8');
          parsed = JSON.parse(raw) as Record<string, unknown>;
          break;
        } catch (err) {
          const code = (err as NodeJS.ErrnoException)?.code;
          if (code === 'ENOENT') {
            continue;
          }
          throw err;
        }
      }

      if (!parsed) {
        return reply.code(404).send({
          error: 'Milestone 7 station-trained verification report not yet generated.',
        });
      }

      reply.header('Cache-Control', 'public, max-age=60');
      if (!filterVar) {
        return parsed;
      }
      const vars = (parsed.variables ?? {}) as Record<string, unknown>;
      return {
        ...parsed,
        variables: vars[filterVar] ? { [filterVar]: vars[filterVar] } : {},
      };
    },
  );
}
