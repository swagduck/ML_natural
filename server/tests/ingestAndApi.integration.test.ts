import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { MongoMemoryServer } from 'mongodb-memory-server';
import type { FastifyInstance } from 'fastify';
import type {
  Event,
  EventStats,
  SerializedEvent,
  SerializedWeatherRunManifest,
  WeatherRunManifest,
} from '@disaster-globe/shared';
import { connectDatabase, type DatabaseContext } from '../src/db.js';
import { runIngestCycle, upsertEvents } from '../src/ingest/ingestService.js';
import type { IngestAdapter } from '../src/adapters/types.js';
import { buildServer } from '../src/app.js';

function makeSampleEvents(): Event[] {
  const now = Date.now();
  return [
    {
      source: 'usgs',
      sourceId: 'eq-tokyo',
      type: 'earthquake',
      title: 'M 6.2 - Near East Coast of Honshu, Japan',
      severity: 3,
      magnitude: 6.2,
      geometry: { type: 'Point', coordinates: [140.5, 35.8] },
      startTime: new Date(now - 2 * 60 * 60 * 1000),
      updatedTime: new Date(now - 90 * 60 * 1000),
      url: 'https://earthquake.usgs.gov/earthquakes/eventpage/eq-tokyo',
      props: {
        depthKm: 24.5,
        country: 'Japan',
        description: 'Detailed seismological report for the Honshu M 6.2 earthquake.',
      },
      raw: { id: 'eq-tokyo', hugeRawBlob: true },
    },
    {
      source: 'usgs',
      sourceId: 'eq-ca',
      type: 'earthquake',
      title: 'M 2.1 - 8 km NW of The Geysers, CA',
      severity: 0,
      magnitude: 2.1,
      geometry: { type: 'Point', coordinates: [-122.8, 38.8] },
      startTime: new Date(now - 10 * 60 * 60 * 1000),
      updatedTime: new Date(now - 9 * 60 * 60 * 1000),
      url: 'https://earthquake.usgs.gov/earthquakes/eventpage/eq-ca',
      props: { depthKm: 3.1, country: 'CA' },
      raw: { id: 'eq-ca' },
    },
    {
      source: 'usgs',
      sourceId: 'eq-fiji',
      type: 'earthquake',
      title: 'M 5.1 - South of the Fiji Islands',
      severity: 2,
      magnitude: 5.1,
      geometry: { type: 'Point', coordinates: [-178.2, -21.5] },
      startTime: new Date(now - 30 * 60 * 60 * 1000),
      updatedTime: new Date(now - 29 * 60 * 60 * 1000),
      url: 'https://earthquake.usgs.gov/earthquakes/eventpage/eq-fiji',
      raw: { id: 'eq-fiji' },
    },
    {
      source: 'gdacs',
      sourceId: 'TC-1001',
      type: 'cyclone',
      title: 'Tropical Cyclone Alpha',
      severity: 2,
      geometry: { type: 'Point', coordinates: [-65.0, 18.5] },
      track: {
        type: 'LineString',
        coordinates: [
          [-60.0, 16.0],
          [-65.0, 18.5],
        ],
      },
      forecastTrack: {
        type: 'LineString',
        coordinates: [
          [-65.0, 18.5],
          [-69.0, 21.0],
        ],
      },
      startTime: new Date(now - 4 * 60 * 60 * 1000),
      updatedTime: new Date(now - 3 * 60 * 60 * 1000),
      url: 'https://www.gdacs.org/report.aspx?eventid=1001&eventtype=TC',
      props: {
        windKnots: 82,
        category: 'Category 1',
        pressureHpa: 974,
        alertLevel: 'orange',
        country: 'Puerto Rico',
        status: 'active',
        description: 'Active Tropical Cyclone Alpha moving WNW with sustained winds of 82 knots.',
        timeline: [
          { label: 'Past 1', coordinates: [-60.0, 16.0], windKnots: 65, forecast: false },
          { label: 'Now', coordinates: [-65.0, 18.5], windKnots: 82, forecast: false },
          { label: '+24h', coordinates: [-69.0, 21.0], windKnots: 90, forecast: true },
        ],
      },
      raw: { id: 'TC-1001' },
    },
  ];
}

describe('MongoDB indexes, multi-source dedupe ingest, and API endpoints', () => {
  let mongod: MongoMemoryServer;
  let dbContext: DatabaseContext;
  let app: FastifyInstance;
  let tempWeatherDir: string;

  beforeAll(async () => {
    mongod = await MongoMemoryServer.create();
    tempWeatherDir = fs.mkdtempSync(path.join(os.tmpdir(), 'weather-static-test-'));
    dbContext = await connectDatabase(mongod.getUri(), 'disaster_globe_test');
    app = await buildServer({
      eventsCollection: dbContext.eventsCollection,
      weatherRunsCollection: dbContext.weatherRunsCollection,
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
    await dbContext.eventsCollection.deleteMany({});
    await dbContext.weatherRunsCollection.deleteMany({});
  });

  it('creates unique (source, sourceId), 2dsphere geometry, startTime, and alsoReportedBy indexes', async () => {
    const indexes = await dbContext.eventsCollection.indexes();

    const uniqueSourceIdx = indexes.find((idx) => idx.name === 'idx_source_sourceId_unique');
    expect(uniqueSourceIdx).toBeDefined();
    expect(uniqueSourceIdx?.unique).toBe(true);
    expect(uniqueSourceIdx?.key).toEqual({ source: 1, sourceId: 1 });

    const geoIdx = indexes.find((idx) => idx.name === 'idx_geometry_2dsphere');
    expect(geoIdx).toBeDefined();
    expect(geoIdx?.key).toEqual({ geometry: '2dsphere' });

    const timeIdx = indexes.find((idx) => idx.name === 'idx_startTime');
    expect(timeIdx).toBeDefined();
    expect(timeIdx?.key).toEqual({ startTime: -1 });

    const alsoIdx = indexes.find((idx) => idx.name === 'idx_alsoReportedBy');
    expect(alsoIdx).toBeDefined();
  });

  it('produces zero duplicates across two multi-source ingest runs and isolates adapter failures', async () => {
    const now = Date.now();
    const usgsAdapter: IngestAdapter = {
      source: 'usgs',
      fetch: async () => [
        {
          source: 'usgs',
          sourceId: 'us-dup-1',
          type: 'earthquake',
          title: 'M 5.9 - Near Honshu, Japan',
          severity: 2,
          magnitude: 5.9,
          geometry: { type: 'Point', coordinates: [141.0, 37.0] },
          startTime: new Date(now - 60_000),
          updatedTime: new Date(now - 30_000),
          url: '',
          props: { depthKm: 22.1, country: 'Japan', description: 'USGS detailed quake report' },
          raw: { id: 'us-dup-1' },
        },
      ],
    };

    const gdacsAdapter: IngestAdapter = {
      source: 'gdacs',
      fetch: async () => [
        {
          source: 'gdacs',
          sourceId: 'EQ-999',
          type: 'earthquake',
          title: 'Earthquake in Japan',
          severity: 2,
          magnitude: 5.8,
          geometry: { type: 'Point', coordinates: [141.08, 37.05] }, // ~9 km away
          startTime: new Date(now - 55_000),
          updatedTime: new Date(now - 20_000),
          url: '',
          props: { alertLevel: 'orange', populationExposed: 120_000, country: 'Japan' },
          raw: { id: 'EQ-999' },
        },
        {
          source: 'gdacs',
          sourceId: 'VO-500',
          type: 'volcano',
          title: 'Eruption Mayon',
          severity: 2,
          geometry: { type: 'Point', coordinates: [123.685, 13.257] },
          startTime: new Date(now - 2 * 24 * 60 * 60 * 1000),
          updatedTime: new Date(now - 60_000),
          url: '',
          props: { alertLevel: 'orange', country: 'Philippines', status: 'active' },
          raw: { id: 'VO-500' },
        },
      ],
    };

    const eonetAdapter: IngestAdapter = {
      source: 'eonet',
      fetch: async () => [
        {
          source: 'eonet',
          sourceId: 'EONET_VO_500',
          type: 'volcano',
          title: 'Mayon Volcano, Philippines',
          severity: 1,
          geometry: { type: 'Point', coordinates: [123.686, 13.258] },
          startTime: new Date(now - 5 * 24 * 60 * 60 * 1000),
          updatedTime: new Date(now - 120_000),
          url: '',
          props: { status: 'active' },
          raw: { id: 'EONET_VO_500' },
        },
        {
          source: 'eonet',
          sourceId: 'EONET_ICE_1',
          type: 'sea_lake_ice',
          title: 'Iceberg A-81',
          severity: 0,
          geometry: { type: 'Point', coordinates: [-40, -61] },
          startTime: new Date(now - 24 * 60 * 60 * 1000),
          updatedTime: new Date(now - 60_000),
          url: '',
          props: { status: 'active' },
          raw: { id: 'EONET_ICE_1' },
        },
      ],
    };

    const logger = { info: vi.fn(), error: vi.fn() };

    // Run 1: 5 raw events across 3 sources -> 3 unique canonical docs after dedupe
    const run1 = await runIngestCycle(
      dbContext.eventsCollection,
      [usgsAdapter, gdacsAdapter, eonetAdapter],
      logger,
    );
    expect(run1[0].inserted).toBe(3);
    expect(run1[0].merged).toBe(2);
    expect(await dbContext.eventsCollection.countDocuments()).toBe(3);

    // Run 2: identical ingest -> 0 inserted, 0 updated, 3 unchanged, still 3 docs
    const run2 = await runIngestCycle(
      dbContext.eventsCollection,
      [usgsAdapter, gdacsAdapter, eonetAdapter],
      logger,
    );
    expect(run2[0].inserted).toBe(0);
    expect(run2[0].updated).toBe(0);
    expect(run2[0].unchanged).toBe(3);
    expect(await dbContext.eventsCollection.countDocuments()).toBe(3);

    // Run 3: USGS fails while GDACS + EONET succeed -> failure isolated & still 3 docs (no GDACS duplicate created!)
    const failingUsgs: IngestAdapter = {
      source: 'usgs',
      fetch: async () => {
        throw new Error('USGS network timeout');
      },
    };
    await runIngestCycle(
      dbContext.eventsCollection,
      [failingUsgs, gdacsAdapter, eonetAdapter],
      logger,
    );
    expect(logger.error).toHaveBeenCalled();
    expect(await dbContext.eventsCollection.countDocuments()).toBe(3);
  });

  it('keeps GET /api/events lightweight, serves full event on GET /api/events/:id, and serves GET /api/stats', async () => {
    const events = makeSampleEvents();
    await upsertEvents(dbContext.eventsCollection, events, 'test');

    // Lightweight GET /api/events
    const listRes = await app.inject({
      method: 'GET',
      url: '/api/events',
      headers: { origin: 'http://localhost:5173' },
    });
    expect(listRes.statusCode).toBe(200);
    expect(listRes.headers['access-control-allow-origin']).toBe('http://localhost:5173');
    const listBody = listRes.json<SerializedEvent[]>();
    expect(listBody).toHaveLength(4);
    expect(listBody[0].sourceId).toBe('eq-tokyo');
    expect(listBody[0].id).toBeTruthy();
    expect('_id' in listBody[0]).toBe(false);
    expect(listBody[0].raw).toBeUndefined();
    expect(listBody[0].props?.description).toBeUndefined();

    // Full GET /api/events/:id for cyclone
    const cycloneSummary = listBody.find((e) => e.sourceId === 'TC-1001');
    expect(cycloneSummary?.id).toBeTruthy();
    const detailRes = await app.inject({
      method: 'GET',
      url: `/api/events/${cycloneSummary!.id}`,
    });
    expect(detailRes.statusCode).toBe(200);
    const fullCyclone = detailRes.json<SerializedEvent>();
    expect(fullCyclone.sourceId).toBe('TC-1001');
    expect(fullCyclone.props?.description).toContain('Active Tropical Cyclone Alpha');
    expect(fullCyclone.track?.coordinates).toHaveLength(2);
    expect(fullCyclone.forecastTrack?.coordinates).toHaveLength(2);
    expect(fullCyclone.props?.timeline).toHaveLength(3);
    expect(fullCyclone.raw).toBeUndefined();

    // Unknown id returns 404
    const missingRes = await app.inject({
      method: 'GET',
      url: '/api/events/000000000000000000000000',
    });
    expect(missingRes.statusCode).toBe(404);

    // GET /api/stats returns exact counts per type and per severity
    const statsRes = await app.inject({ method: 'GET', url: '/api/stats' });
    expect(statsRes.statusCode).toBe(200);
    const stats = statsRes.json<EventStats>();
    expect(stats).toEqual({
      total: 4,
      byType: {
        earthquake: 3,
        cyclone: 1,
      },
      bySeverity: {
        '0': 1,
        '1': 0,
        '2': 2,
        '3': 1,
      },
    });
  });

  it('excludes expired events by per-type max age from default response (old earthquakes >7d, ended cyclones)', async () => {
    const now = Date.now();
    const DAY = 24 * 60 * 60 * 1000;

    await upsertEvents(
      dbContext.eventsCollection,
      [
        {
          source: 'usgs',
          sourceId: 'eq-fresh',
          type: 'earthquake',
          title: 'Fresh Quake',
          severity: 1,
          magnitude: 3.2,
          geometry: { type: 'Point', coordinates: [-120, 37] },
          startTime: new Date(now - 2 * DAY),
          updatedTime: new Date(now - 2 * DAY),
          url: '',
        },
        {
          source: 'usgs',
          sourceId: 'eq-old',
          type: 'earthquake',
          title: '10-Day-Old Quake',
          severity: 2,
          magnitude: 5.0,
          geometry: { type: 'Point', coordinates: [-121, 38] },
          startTime: new Date(now - 10 * DAY),
          updatedTime: new Date(now - 10 * DAY),
          url: '',
        },
        {
          source: 'gdacs',
          sourceId: 'TC-active',
          type: 'cyclone',
          title: 'Active Cyclone',
          severity: 3,
          geometry: { type: 'Point', coordinates: [140, 20] },
          startTime: new Date(now - 12 * DAY),
          updatedTime: new Date(now - 1 * DAY),
          url: '',
          props: { status: 'active' },
        },
        {
          source: 'gdacs',
          sourceId: 'TC-ended',
          type: 'cyclone',
          title: 'Ended Cyclone',
          severity: 2,
          geometry: { type: 'Point', coordinates: [130, 15] },
          startTime: new Date(now - 5 * DAY),
          updatedTime: new Date(now - 1 * DAY),
          url: '',
          props: { status: 'ended' },
        },
      ],
      'test',
    );

    const res = await app.inject({ method: 'GET', url: '/api/events' });
    expect(res.statusCode).toBe(200);
    const ids = res.json<SerializedEvent[]>().map((e) => e.sourceId);
    expect(ids).toEqual(['eq-fresh', 'TC-active']);

    const statsRes = await app.inject({ method: 'GET', url: '/api/stats' });
    expect(statsRes.json<EventStats>().total).toBe(2);
  });

  it('filters GET /api/events by type, since, minSeverity, bbox, and returns 400 on invalid params', async () => {
    const events = makeSampleEvents();
    await upsertEvents(dbContext.eventsCollection, events, 'test');

    const eqRes = await app.inject({ method: 'GET', url: '/api/events?type=earthquake' });
    expect(eqRes.json<SerializedEvent[]>().map((e) => e.sourceId)).toEqual([
      'eq-tokyo',
      'eq-ca',
      'eq-fiji',
    ]);

    const since24h = new Date(Date.now() - 24 * 60 * 60 * 1000).toISOString();
    const sinceRes = await app.inject({
      method: 'GET',
      url: `/api/events?type=earthquake&since=${encodeURIComponent(since24h)}`,
    });
    expect(sinceRes.json<SerializedEvent[]>().map((e) => e.sourceId)).toEqual([
      'eq-tokyo',
      'eq-ca',
    ]);

    const sevRes = await app.inject({
      method: 'GET',
      url: '/api/events?type=earthquake&minSeverity=2',
    });
    expect(sevRes.json<SerializedEvent[]>().map((e) => e.sourceId)).toEqual([
      'eq-tokyo',
      'eq-fiji',
    ]);

    const japanRes = await app.inject({
      method: 'GET',
      url: '/api/events?bbox=130,30,150,45',
    });
    expect(japanRes.json<SerializedEvent[]>().map((e) => e.sourceId)).toEqual(['eq-tokyo']);

    const fijiRes = await app.inject({
      method: 'GET',
      url: '/api/events?bbox=175,-30,-175,-10',
    });
    expect(fijiRes.json<SerializedEvent[]>().map((e) => e.sourceId)).toEqual(['eq-fiji']);

    expect((await app.inject({ method: 'GET', url: '/api/events?since=bad' })).statusCode).toBe(400);
    expect((await app.inject({ method: 'GET', url: '/api/events?minSeverity=5' })).statusCode).toBe(400);
    expect((await app.inject({ method: 'GET', url: '/api/events?bbox=1,2,3' })).statusCode).toBe(400);
    expect((await app.inject({ method: 'GET', url: '/api/events?type=unknown_hazard' })).statusCode).toBe(400);
    expect((await app.inject({ method: 'GET', url: '/api/events?type=earthquake&type=cyclone' })).statusCode).toBe(400);
    expect((await app.inject({ method: 'GET', url: '/api/events?includeExpired=maybe' })).statusCode).toBe(400);
    expect((await app.inject({ method: 'GET', url: '/api/events/$ne:bad' })).statusCode).toBe(400);
  });

  it('enforces API rate limits and hides internal 5xx error details in production mode', async () => {
    const prodApp = await buildServer({
      eventsCollection: dbContext.eventsCollection,
      corsOrigin: ['https://globe.example.org'],
      isProduction: true,
      rateLimit: { max: 2, timeWindow: 60_000 },
      logger: false,
    });
    prodApp.get('/api/test-boom', async () => {
      throw new Error(
        'Database failure on mongodb+srv://example-user:secretPwd@cluster0.example.mongodb.net/',
      );
    });

    try {
      const r1 = await prodApp.inject({ method: 'GET', url: '/api/events' });
      expect(r1.statusCode).toBe(200);
      expect(r1.headers['x-ratelimit-limit']).toBe('2');

      const r2 = await prodApp.inject({ method: 'GET', url: '/api/events' });
      expect(r2.statusCode).toBe(200);

      // 3rd API call within window triggers 429
      const r3 = await prodApp.inject({ method: 'GET', url: '/api/events' });
      expect(r3.statusCode).toBe(429);

      // /api/health is allow-listed from rate limits
      const health = await prodApp.inject({ method: 'GET', url: '/api/health' });
      expect(health.statusCode).toBe(200);

      // Verify production 5xx handler omits stack traces & secret strings
      const prodApp2 = await buildServer({
        eventsCollection: dbContext.eventsCollection,
        corsOrigin: false,
        isProduction: true,
        rateLimit: false,
        logger: false,
      });
      prodApp2.get('/api/test-boom', async () => {
        throw new Error(
          'Database failure on mongodb+srv://example-user:secretPwd@cluster0.example.mongodb.net/',
        );
      });
      try {
        const boom = await prodApp2.inject({ method: 'GET', url: '/api/test-boom' });
        expect(boom.statusCode).toBe(500);
        const body = boom.json<{ error: string; stack?: string }>();
        expect(body).toEqual({ error: 'Internal server error' });
        expect(body.stack).toBeUndefined();
      } finally {
        await prodApp2.close();
      }
    } finally {
      await prodApp.close();
    }
  });

  it('serves GET /api/weather/manifest and immutable /weather static assets', async () => {
    const emptyRes = await app.inject({ method: 'GET', url: '/api/weather/manifest' });
    expect(emptyRes.statusCode).toBe(404);

    const runId = '2026-11-30T00-00-00Z';
    const sampleRun: WeatherRunManifest = {
      runId,
      runTime: new Date('2026-11-30T00:00:00Z'),
      model: 'GFS',
      cycle: '00Z',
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
      stepHours: 3,
      frames: [
        {
          forecastHour: 0,
          validTime: new Date('2026-11-30T00:00:00Z'),
          files: {
            wind: { texture: `/weather/${runId}/wind_f000.png`, meta: `/weather/${runId}/wind_f000.json`, unit: 'm/s', uMin: -30, uMax: 30, vMin: -30, vMax: 30, speedMax: 42 },
            temp: { texture: `/weather/${runId}/temp_f000.png`, meta: `/weather/${runId}/temp_f000.json`, unit: '°C', min: -40, max: 45 },
            clouds: { texture: `/weather/${runId}/clouds_f000.png`, meta: `/weather/${runId}/clouds_f000.json`, unit: '%', min: 0, max: 100 },
            precip: { texture: `/weather/${runId}/precip_f000.png`, meta: `/weather/${runId}/precip_f000.json`, unit: 'mm/h', min: 0, max: 25 },
            pressure: { texture: `/weather/${runId}/pressure_f000.png`, meta: `/weather/${runId}/pressure_f000.json`, unit: 'hPa', min: 950, max: 1055 },
          },
        },
      ],
      createdAt: new Date(),
    };

    await dbContext.weatherRunsCollection.insertOne(sampleRun);

    const manifestRes = await app.inject({
      method: 'GET',
      url: '/api/weather/manifest',
      headers: { origin: 'http://localhost:5173' },
    });
    expect(manifestRes.statusCode).toBe(200);
    expect(manifestRes.headers['access-control-allow-origin']).toBe('http://localhost:5173');
    const body = manifestRes.json<SerializedWeatherRunManifest>();
    expect(body.runId).toBe(runId);
    expect(body.frames).toHaveLength(1);
    expect(body.frames[0].files.wind.texture).toBe(`/weather/${runId}/wind_f000.png`);

    // Verify /weather static serving returns long-lived immutable cache headers
    const runDir = path.join(tempWeatherDir, runId);
    fs.mkdirSync(runDir, { recursive: true });
    fs.writeFileSync(path.join(runDir, 'temp_f000.json'), JSON.stringify({ variable: 'temp', payload: 'x'.repeat(2048) }));

    const staticRes = await app.inject({
      method: 'GET',
      url: `/weather/${runId}/temp_f000.json`,
      headers: { 'accept-encoding': 'gzip', origin: 'http://localhost:5173' },
    });
    expect(staticRes.statusCode).toBe(200);
    expect(staticRes.headers['cache-control']).toContain('immutable');
    expect(staticRes.headers['cache-control']).toContain('max-age=31536000');
    expect(staticRes.headers['content-encoding']).toBe('gzip');
  });
});
