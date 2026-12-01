import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { FastifyInstance } from 'fastify';
import { MongoClient } from 'mongodb';
import { MongoMemoryServer } from 'mongodb-memory-server';
import type { Event } from '@disaster-globe/shared';
import { buildServer } from '../src/app.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

describe('Offline GeoNames Static Route (/geo/cities15000.min.json)', () => {
  let mongod: MongoMemoryServer;
  let client: MongoClient;
  let app: FastifyInstance;

  beforeAll(async () => {
    mongod = await MongoMemoryServer.create();
    client = new MongoClient(mongod.getUri());
    await client.connect();
    const db = client.db('geo_static_test');
    app = await buildServer({
      eventsCollection: db.collection<Event>('events'),
      geoStaticDir: path.resolve(__dirname, '..', 'public', 'geo'),
      corsOrigin: true,
      logger: false,
    });
  });

  afterAll(async () => {
    await app.close();
    await client.close();
    await mongod.stop();
  });

  it('serves cities15000.min.json with immutable caching and gzip compression', async () => {
    const res = await app.inject({
      method: 'GET',
      url: '/geo/cities15000.min.json',
      headers: {
        'accept-encoding': 'gzip',
      },
    });

    expect(res.statusCode).toBe(200);
    expect(res.headers['cache-control']).toBe('public, max-age=31536000, immutable');
    expect(res.headers['content-encoding']).toBe('gzip');

    // Also fetch uncompressed to validate JSON schema
    const plain = await app.inject({
      method: 'GET',
      url: '/geo/cities15000.min.json',
      headers: { 'accept-encoding': 'identity' },
    });
    expect(plain.statusCode).toBe(200);
    const body = plain.json() as { source: string; count: number; cities: unknown[] };
    expect(body.source).toContain('GeoNames');
    expect(body.source).toContain('CC BY 4.0');
    expect(body.count).toBeGreaterThan(20_000);
    expect(Array.isArray(body.cities)).toBe(true);
  });
});
