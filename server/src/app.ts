import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import Fastify, { type FastifyError, type FastifyInstance } from 'fastify';
import cors from '@fastify/cors';
import compress from '@fastify/compress';
import rateLimit from '@fastify/rate-limit';
import fastifyStatic from '@fastify/static';
import type { Collection } from 'mongodb';
import type {
  CycloneForecastRecord,
  CycloneVerificationRecord,
  Event,
  VerificationRecord,
  WeatherRunManifest,
} from '@disaster-globe/shared';
import {
  DEFAULT_RATE_LIMIT_MAX,
  DEFAULT_RATE_LIMIT_WINDOW_MS,
  maskSecretsInText,
} from './config.js';
import { registerEventRoutes } from './routes/events.js';
import { registerWeatherRoutes } from './routes/weather.js';
import { registerVerificationRoutes } from './routes/verification.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_WEATHER_STATIC_DIR = path.resolve(__dirname, '..', 'public', 'weather');
const DEFAULT_GEO_STATIC_DIR = path.resolve(__dirname, '..', 'public', 'geo');

export interface BuildServerOptions {
  eventsCollection: Collection<Event>;
  weatherRunsCollection?: Collection<WeatherRunManifest>;
  verificationCollection?: Collection<VerificationRecord>;
  cycloneForecastsCollection?: Collection<CycloneForecastRecord>;
  cycloneVerificationCollection?: Collection<CycloneVerificationRecord>;
  weatherStaticDir?: string;
  geoStaticDir?: string;
  corsOrigin: boolean | string[];
  isProduction?: boolean;
  rateLimit?: false | { max?: number; timeWindow?: number };
  logger?: boolean;
}

export async function buildServer(options: BuildServerOptions): Promise<FastifyInstance> {
  const isProduction =
    options.isProduction ?? (process.env.NODE_ENV?.trim().toLowerCase() === 'production');

  const app = Fastify({
    logger: options.logger ?? true,
    bodyLimit: 64 * 1024,
    connectionTimeout: 10_000,
    requestTimeout: 15_000,
    routerOptions: {
      maxParamLength: 200,
    },
  });

  app.setErrorHandler((err: FastifyError, request, reply) => {
    const rawStatus = typeof err.statusCode === 'number' ? err.statusCode : 500;
    const statusCode = rawStatus >= 400 && rawStatus < 600 ? rawStatus : 500;
    const safeMessage = maskSecretsInText(err.message || 'Internal server error');

    if (statusCode >= 500) {
      request.log.error(
        { statusCode, errName: err.name, errMessage: safeMessage },
        'Unhandled server error',
      );
      return reply.code(statusCode).send({
        error: isProduction ? 'Internal server error' : safeMessage,
      });
    }

    return reply.code(statusCode).send({
      error: safeMessage,
    });
  });

  await app.register(cors, {
    origin: options.corsOrigin,
    methods: ['GET', 'HEAD', 'OPTIONS'],
  });

  if (options.rateLimit !== false) {
    await app.register(rateLimit, {
      global: true,
      max: options.rateLimit?.max ?? DEFAULT_RATE_LIMIT_MAX,
      timeWindow: options.rateLimit?.timeWindow ?? DEFAULT_RATE_LIMIT_WINDOW_MS,
      allowList: (req) => !req.url.startsWith('/api/') || req.url.startsWith('/api/health'),
      errorResponseBuilder: (_req, context) => ({
        statusCode: 429,
        error: `Rate limit exceeded. Try again in ${context.after}.`,
      }),
    });
  }

  await app.register(compress, {
    global: true,
    threshold: 1024,
  });

  const weatherDir = options.weatherStaticDir ?? DEFAULT_WEATHER_STATIC_DIR;
  fs.mkdirSync(weatherDir, { recursive: true });

  await app.register(fastifyStatic, {
    root: weatherDir,
    prefix: '/weather/',
    immutable: true,
    maxAge: '365d',
    decorateReply: false,
    setHeaders: (reply) => {
      reply.header('Cache-Control', 'public, max-age=31536000, immutable');
    },
  });

  const geoDir = options.geoStaticDir ?? DEFAULT_GEO_STATIC_DIR;
  fs.mkdirSync(geoDir, { recursive: true });

  await app.register(fastifyStatic, {
    root: geoDir,
    prefix: '/geo/',
    immutable: true,
    maxAge: '365d',
    decorateReply: false,
    setHeaders: (reply) => {
      reply.header('Cache-Control', 'public, max-age=31536000, immutable');
    },
  });

  await registerEventRoutes(app, options.eventsCollection, options.cycloneForecastsCollection);

  if (options.weatherRunsCollection) {
    await registerWeatherRoutes(app, options.weatherRunsCollection);
  }

  if (options.verificationCollection && options.cycloneVerificationCollection) {
    await registerVerificationRoutes(
      app,
      options.verificationCollection,
      options.cycloneVerificationCollection,
      options.cycloneForecastsCollection,
    );
  }

  return app;
}
