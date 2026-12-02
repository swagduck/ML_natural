import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { MongoMemoryServer } from 'mongodb-memory-server';
import type { FastifyInstance } from 'fastify';
import type {
  CycloneVerificationResponse,
  SerializedWeatherRunManifest,
  VerificationSummaryResponse,
  WeatherModelsResponse,
  WeatherRunManifest,
} from '@disaster-globe/shared';
import { connectDatabase, type DatabaseContext } from '../src/db.js';
import { buildServer } from '../src/app.js';

function makeModelRun(
  model: 'gfs' | 'ifs' | 'aifs' | 'gfs_ml',
  runIso: string,
  stepHours: number,
): WeatherRunManifest {
  const runTime = new Date(runIso);
  const runId = runIso.replace(/:/g, '-');
  const frames = [0, stepHours].map((fh) => ({
    forecastHour: fh,
    validTime: new Date(runTime.getTime() + fh * 3_600_000),
    files: {
      wind: {
        texture: `/weather/${model}/${runId}/wind_f${String(fh).padStart(3, '0')}.png`,
        meta: `/weather/${model}/${runId}/wind_f${String(fh).padStart(3, '0')}.json`,
        unit: 'm/s',
        uMin: -30,
        uMax: 30,
        vMin: -30,
        vMax: 30,
        speedMax: 42,
      },
      temp: {
        texture: `/weather/${model}/${runId}/temp_f${String(fh).padStart(3, '0')}.png`,
        meta: `/weather/${model}/${runId}/temp_f${String(fh).padStart(3, '0')}.json`,
        unit: '°C',
        min: -40,
        max: 45,
      },
      clouds: {
        texture: `/weather/${model}/${runId}/clouds_f${String(fh).padStart(3, '0')}.png`,
        meta: `/weather/${model}/${runId}/clouds_f${String(fh).padStart(3, '0')}.json`,
        unit: '%',
        min: 0,
        max: 100,
      },
      precip: {
        texture: `/weather/${model}/${runId}/precip_f${String(fh).padStart(3, '0')}.png`,
        meta: `/weather/${model}/${runId}/precip_f${String(fh).padStart(3, '0')}.json`,
        unit: 'mm/h',
        min: 0,
        max: 25,
      },
      pressure: {
        texture: `/weather/${model}/${runId}/pressure_f${String(fh).padStart(3, '0')}.png`,
        meta: `/weather/${model}/${runId}/pressure_f${String(fh).padStart(3, '0')}.json`,
        unit: 'hPa',
        min: 950,
        max: 1055,
      },
    },
  }));

  return {
    runId,
    runTime,
    model,
    cycle: `${runIso.slice(11, 13)}Z`,
    status: 'complete',
    resolutionDeg: 0.5,
    grid: {
      width: 720,
      height: 361,
      resolutionDeg: 0.5,
      lonMin: -180,
      lonMax: 179.5,
      latMin: -90,
      latMax: 90,
    },
    variables: ['wind', 'temp', 'clouds', 'precip', 'pressure'],
    stepHours,
    frames,
    createdAt: new Date(),
  };
}

describe('Multi-model weather & verification API endpoints', () => {
  let mongod: MongoMemoryServer;
  let dbContext: DatabaseContext;
  let app: FastifyInstance;
  let tempWeatherDir: string;

  beforeAll(async () => {
    mongod = await MongoMemoryServer.create();
    tempWeatherDir = fs.mkdtempSync(path.join(os.tmpdir(), 'weather-multi-test-'));
    dbContext = await connectDatabase(mongod.getUri(), 'disaster_globe_m4_test');
    app = await buildServer({
      eventsCollection: dbContext.eventsCollection,
      weatherRunsCollection: dbContext.weatherRunsCollection,
      verificationCollection: dbContext.verificationCollection,
      cycloneForecastsCollection: dbContext.cycloneForecastsCollection,
      cycloneVerificationCollection: dbContext.cycloneVerificationCollection,
      weatherStaticDir: tempWeatherDir,
      corsOrigin: ['http://localhost:5173'],
      logger: false,
    });
  });

  afterAll(async () => {
    await app?.close();
    await dbContext?.client.close();
    await mongod?.stop();
    if (tempWeatherDir) {
      fs.rmSync(tempWeatherDir, { recursive: true, force: true });
    }
  });

  beforeEach(async () => {
    await Promise.all([
      dbContext.weatherRunsCollection.deleteMany({}),
      dbContext.verificationCollection.deleteMany({}),
      dbContext.cycloneForecastsCollection.deleteMany({}),
      dbContext.cycloneVerificationCollection.deleteMany({}),
    ]);
  });

  it('enforces compound unique (model, runTime) index allowing identical runTime across models', async () => {
    const indexes = await dbContext.weatherRunsCollection.indexes();
    const compoundIdx = indexes.find((i) => i.name === 'idx_weather_model_runTime_unique');
    expect(compoundIdx).toBeDefined();
    expect(compoundIdx?.unique).toBe(true);
    expect(compoundIdx?.key).toEqual({ model: 1, runTime: -1 });

    // Insert all 5 models with the EXACT same runTime -> must succeed without E11000
    const sameIso = '2026-11-30T00:00:00Z';
    await dbContext.weatherRunsCollection.insertMany([
      makeModelRun('gfs', sameIso, 3),
      makeModelRun('ifs', sameIso, 6),
      makeModelRun('aifs', sameIso, 6),
      makeModelRun('gfs_ml', sameIso, 3),
      makeModelRun('gfs_ml2', sameIso, 3),
    ]);

    expect(await dbContext.weatherRunsCollection.countDocuments()).toBe(5);

    // GET /api/weather/models returns all 5 models with metadata and valid times
    const modelsRes = await app.inject({ method: 'GET', url: '/api/weather/models' });
    expect(modelsRes.statusCode).toBe(200);
    const modelsBody = modelsRes.json<WeatherModelsResponse>();
    expect(modelsBody.models.map((m) => m.id)).toEqual(['gfs', 'ifs', 'aifs', 'gfs_ml', 'gfs_ml2']);
    expect(modelsBody.models.every((m) => m.available)).toBe(true);
    expect(modelsBody.models.find((m) => m.id === 'aifs')?.kind).toBe('ml');
    expect(modelsBody.models.find((m) => m.id === 'ifs')?.kind).toBe('physics');
    expect(modelsBody.models.find((m) => m.id === 'gfs_ml')?.kind).toBe('hybrid');
    expect(modelsBody.models.find((m) => m.id === 'gfs_ml2')?.kind).toBe('hybrid');
    expect(modelsBody.models.find((m) => m.id === 'gfs')?.stepHours).toBe(3);
    expect(modelsBody.models.find((m) => m.id === 'aifs')?.stepHours).toBe(6);

    // GET /api/weather/manifest defaults to gfs and supports ?model=ifs, ?model=aifs, ?model=gfs_ml, ?model=gfs_ml2
    const defRes = await app.inject({ method: 'GET', url: '/api/weather/manifest' });
    expect(defRes.statusCode).toBe(200);
    expect(defRes.json<SerializedWeatherRunManifest>().model).toBe('gfs');

    const ifsRes = await app.inject({ method: 'GET', url: '/api/weather/manifest?model=ifs' });
    expect(ifsRes.statusCode).toBe(200);
    expect(ifsRes.json<SerializedWeatherRunManifest>().model).toBe('ifs');
    expect(ifsRes.json<SerializedWeatherRunManifest>().modelKind).toBe('physics');

    const aifsRes = await app.inject({ method: 'GET', url: '/api/weather/manifest?model=aifs' });
    expect(aifsRes.statusCode).toBe(200);
    expect(aifsRes.json<SerializedWeatherRunManifest>().model).toBe('aifs');
    expect(aifsRes.json<SerializedWeatherRunManifest>().modelKind).toBe('ml');

    const gfsMlRes = await app.inject({ method: 'GET', url: '/api/weather/manifest?model=gfs_ml' });
    expect(gfsMlRes.statusCode).toBe(200);
    expect(gfsMlRes.json<SerializedWeatherRunManifest>().model).toBe('gfs_ml');
    expect(gfsMlRes.json<SerializedWeatherRunManifest>().modelKind).toBe('hybrid');

    const gfsMl2Res = await app.inject({ method: 'GET', url: '/api/weather/manifest?model=gfs_ml2' });
    expect(gfsMl2Res.statusCode).toBe(200);
    expect(gfsMl2Res.json<SerializedWeatherRunManifest>().model).toBe('gfs_ml2');
    expect(gfsMl2Res.json<SerializedWeatherRunManifest>().modelKind).toBe('hybrid');

    // Invalid model returns 400
    const badRes = await app.inject({ method: 'GET', url: '/api/weather/manifest?model=unknown' });
    expect(badRes.statusCode).toBe(400);

    // Immutable cache headers on nested /weather/<model>/<runISO>/ static files
    const aifsDir = path.join(tempWeatherDir, 'aifs', '2026-11-30T00-00-00Z');
    fs.mkdirSync(aifsDir, { recursive: true });
    fs.writeFileSync(path.join(aifsDir, 'temp_f000.json'), JSON.stringify({ model: 'aifs', pad: 'z'.repeat(2048) }));
    const staticRes = await app.inject({
      method: 'GET',
      url: '/weather/aifs/2026-11-30T00-00-00Z/temp_f000.json',
      headers: { 'accept-encoding': 'gzip' },
    });
    expect(staticRes.statusCode).toBe(200);
    expect(staticRes.headers['cache-control']).toContain('immutable');
    expect(staticRes.headers['content-encoding']).toBe('gzip');
  });

  it('serves GET /api/verification/summary with ERA5 preference, small-sample flag, and param validation', async () => {
    const tStart = new Date('2026-11-28T00:00:00Z');
    const tEnd = new Date('2026-11-29T12:00:00Z');
    await dbContext.verificationCollection.insertMany([
      {
        model: 'gfs',
        truthSource: 'consensus_gfs_ifs',
        truthLabel: 'GFS + IFS Analysis Mean',
        region: 'global',
        variable: 'temp',
        unit: 'K',
        leadHour: 24,
        rmse: 1.42,
        persistenceRmse: 2.85,
        bias: 0.11,
        skillScore: 0.5018,
        n: 4,
        periodStart: tStart,
        periodEnd: tEnd,
        updatedAt: tEnd,
      },
      {
        model: 'ifs',
        truthSource: 'consensus_gfs_ifs',
        truthLabel: 'GFS + IFS Analysis Mean',
        region: 'global',
        variable: 'temp',
        unit: 'K',
        leadHour: 24,
        rmse: 1.18,
        persistenceRmse: 2.85,
        bias: -0.04,
        skillScore: 0.586,
        n: 4,
        periodStart: tStart,
        periodEnd: tEnd,
        updatedAt: tEnd,
      },
      {
        model: 'aifs',
        truthSource: 'consensus_gfs_ifs',
        truthLabel: 'GFS + IFS Analysis Mean',
        region: 'global',
        variable: 'temp',
        unit: 'K',
        leadHour: 24,
        rmse: 1.09,
        persistenceRmse: 2.85,
        bias: -0.02,
        skillScore: 0.6175,
        n: 4,
        periodStart: tStart,
        periodEnd: tEnd,
        updatedAt: tEnd,
      },
    ]);

    const res = await app.inject({
      method: 'GET',
      url: '/api/verification/summary?region=global&variable=temp',
    });
    expect(res.statusCode).toBe(200);
    const body = res.json<VerificationSummaryResponse>();
    expect(body.truthSource).toBe('consensus_gfs_ifs');
    expect(body.maxSampleRuns).toBe(4);
    expect(body.smallSampleWarning).toBe(true);
    expect(body.ownAnalysisBiasNote).toContain('own center');
    expect(body.series).toHaveLength(5);
    expect(body.series.find((s) => s.model === 'aifs')?.points[0].rmse).toBe(1.09);

    // Filter single model
    const gfsOnly = await app.inject({
      method: 'GET',
      url: '/api/verification/summary?model=gfs&region=global&variable=temp',
    });
    expect(gfsOnly.statusCode).toBe(200);
    expect(gfsOnly.json<VerificationSummaryResponse>().series).toHaveLength(1);

    // Validation errors
    expect((await app.inject({ method: 'GET', url: '/api/verification/summary?region=mars' })).statusCode).toBe(400);
    expect((await app.inject({ method: 'GET', url: '/api/verification/summary?variable=precip' })).statusCode).toBe(400);
  });

  it('serves GET /api/verification/cyclones with provisional vs final truth labels and tracked storms', async () => {
    const now = new Date('2026-11-30T00:00:00Z');
    await dbContext.cycloneVerificationCollection.insertMany([
      {
        model: 'gfs',
        leadHour: 24,
        truthLevel: 'provisional',
        truthSource: 'GDACS observed track (provisional)',
        meanErrorKm: 92.4,
        medianErrorKm: 88.0,
        n: 3,
        nStorms: 2,
        stormIds: ['gdacs:TC-1', 'gdacs:TC-2'],
        periodStart: new Date('2026-11-28T00:00:00Z'),
        periodEnd: now,
        updatedAt: now,
      },
      {
        model: 'aifs',
        leadHour: 24,
        truthLevel: 'provisional',
        truthSource: 'GDACS observed track (provisional)',
        meanErrorKm: 74.1,
        medianErrorKm: 70.5,
        n: 3,
        nStorms: 2,
        stormIds: ['gdacs:TC-1', 'gdacs:TC-2'],
        periodStart: new Date('2026-11-28T00:00:00Z'),
        periodEnd: now,
        updatedAt: now,
      },
    ]);

    await dbContext.cycloneForecastsCollection.insertOne({
      eventId: 'gdacs:TC-1',
      stormName: 'Typhoon Test',
      model: 'ifs',
      initTime: now,
      runId: '2026-11-30T00-00-00Z',
      seedLat: 15.0,
      seedLon: 130.0,
      points: [
        { leadH: 0, lat: 15.0, lon: 130.0, mslpHpa: 978 },
        { leadH: 24, lat: 16.5, lon: 127.0, mslpHpa: 972, errorKm: 65.2, errorTruthLevel: 'provisional' },
      ],
      lostAtLeadH: null,
      updatedAt: now,
    });

    // Also verify GET /api/events and GET /api/events/:id hydrate props.modelTracks from cyclone_forecasts
    await dbContext.eventsCollection.deleteMany({});
    await dbContext.eventsCollection.insertOne({
      source: 'gdacs',
      sourceId: 'TC-1',
      type: 'cyclone',
      title: 'Typhoon Test',
      severity: 2,
      geometry: { type: 'Point', coordinates: [130.0, 15.0] },
      startTime: now,
      updatedTime: now,
      url: '',
      props: { status: 'active' },
    });

    const listEv = await app.inject({ method: 'GET', url: '/api/events' });
    expect(listEv.statusCode).toBe(200);
    const listArr = listEv.json<Array<{ props?: { modelTracks?: Array<{ model: string }> } }>>();
    expect(listArr[0]?.props?.modelTracks?.[0]?.model).toBe('ifs');

    const detailEv = await app.inject({ method: 'GET', url: '/api/events/gdacs:TC-1' });
    expect(detailEv.statusCode).toBe(200);
    expect(detailEv.json<{ props?: { modelTracks?: Array<{ model: string }> } }>().props?.modelTracks?.[0]?.model).toBe('ifs');

    const res = await app.inject({ method: 'GET', url: '/api/verification/cyclones' });
    expect(res.statusCode).toBe(200);
    const body = res.json<CycloneVerificationResponse>();
    expect(body.truthLevel).toBe('provisional');
    expect(body.truthSource).toContain('provisional');
    expect(body.totalStorms).toBe(2);
    expect(body.smallSampleWarning).toBe(true);
    expect(body.trackedStorms).toHaveLength(1);
    expect(body.trackedStorms[0].models[0].model).toBe('ifs');
  });

  it('validates GET /api/verification/stations query params and serves only aggregated metrics', async () => {
    // Reject invalid query values and non-string operator injection attempts
    expect(
      (await app.inject({ method: 'GET', url: '/api/verification/stations?variable=precip' })).statusCode,
    ).toBe(400);
    expect(
      (await app.inject({ method: 'GET', url: '/api/verification/stations?region=mars' })).statusCode,
    ).toBe(400);
    expect(
      (await app.inject({ method: 'GET', url: '/api/verification/stations?stationId=../../etc/passwd' })).statusCode,
    ).toBe(400);
    expect(
      (await app.inject({ method: 'GET', url: '/api/verification/stations?includeScatter=maybe' })).statusCode,
    ).toBe(400);

    // Valid request returns either 200 (when precomputed JSON exists) or 404 (cleanly before generation)
    const res = await app.inject({
      method: 'GET',
      url: '/api/verification/stations?variable=t2m&region=vietnam&includeScatter=false',
    });
    expect([200, 404]).toContain(res.statusCode);
    if (res.statusCode === 200) {
      const payload = res.json<Record<string, unknown>>();
      expect(payload).toHaveProperty('variables');
      expect(payload).toHaveProperty('localTimeLimitationNote');
      const vars = payload.variables as Record<string, Record<string, unknown>>;
      expect(vars).toHaveProperty('t2m');
      expect(vars).not.toHaveProperty('wind');
      expect(vars.t2m).not.toHaveProperty('scatterByStation');
      // Must never expose raw observation arrays or raw timestamps
      const serialized = JSON.stringify(payload);
      expect(serialized).not.toContain('timestamps');
    }
  });

  it('validates GET /api/verification/stations-m7 query params and serves M7 S1/S2 report', async () => {
    expect(
      (await app.inject({ method: 'GET', url: '/api/verification/stations-m7?variable=precip' })).statusCode,
    ).toBe(400);

    const res = await app.inject({
      method: 'GET',
      url: '/api/verification/stations-m7?variable=t2m',
    });
    expect(res.statusCode).toBe(200);
    const payload = res.json<Record<string, unknown>>();
    expect(payload).toHaveProperty('gateSummary');
    const gate = payload.gateSummary as Record<string, unknown>;
    expect(gate.t2mDecision).toBe('INTEGRATE');
    expect(gate.windDecision).toBe('DO_NOT_INTEGRATE');
    const vars = payload.variables as Record<string, unknown>;
    expect(vars).toHaveProperty('t2m');
    expect(vars).not.toHaveProperty('wind');
  });
});
