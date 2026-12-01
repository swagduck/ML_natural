import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

/**
 * Loads environment variables from server/.env and/or monorepo root .env
 * without overriding variables already set in process.env.
 */
export function loadEnvFiles(): void {
  const candidates = [
    path.resolve(__dirname, '..', '.env'),
    path.resolve(__dirname, '..', '..', '.env'),
  ];

  for (const envPath of candidates) {
    if (fs.existsSync(envPath)) {
      dotenv.config({ path: envPath, override: false });
    }
  }
}

export interface ServerConfig {
  mongodbUri: string;
  mongodbDb: string;
  isProduction: boolean;
  port: number;
  host: string;
  corsOrigin: boolean | string[];
  rateLimitMax: number;
  rateLimitWindowMs: number;
  usgsFeedUrl: string;
  ingestIntervalMs: number;
  enableWeatherPipelineScheduler: boolean;
  weatherPipelineIntervalMs: number;
  weatherPythonExecutable: string;
}

export const DEFAULT_USGS_FEED_URL =
  'https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson';
export const DEFAULT_INGEST_INTERVAL_MS = 5 * 60 * 1000;
export const DEFAULT_WEATHER_INTERVAL_MS = 6 * 60 * 60 * 1000;
export const DEFAULT_RATE_LIMIT_MAX = 120;
export const DEFAULT_RATE_LIMIT_WINDOW_MS = 60 * 1000;

const PLACEHOLDER_URI_PATTERN =
  /<db_password>|%3cdb_password%3e|<user>|%3cuser%3e|<cluster>|%3ccluster%3e/i;

/**
 * Masks the password in any mongodb:// or mongodb+srv:// connection string
 * so credentials are never printed or logged.
 */
export function maskMongoUri(uri: string): string {
  return uri.replace(
    /(mongodb(?:\+srv)?:\/\/[^:/?#\s]+):([^/?#\s]*)@/gi,
    '$1:***@',
  );
}

/**
 * Masks any MongoDB URI credentials that may appear inside an arbitrary log or error string.
 */
export function maskSecretsInText(text: string): string {
  return maskMongoUri(text);
}

export function parseCorsOrigin(raw?: string, nodeEnv?: string): boolean | string[] {
  const isProd = (nodeEnv ?? '').trim().toLowerCase() === 'production';
  const trimmed = raw?.trim() ?? '';

  if (!trimmed) {
    // In production, never open CORS by default; require explicit CORS_ORIGIN configuration.
    return isProd ? false : ['http://localhost:5173', 'http://127.0.0.1:5173'];
  }

  if (trimmed === '*') {
    if (isProd) {
      throw new Error(
        'Wildcard CORS_ORIGIN="*" is not permitted when NODE_ENV=production. Set CORS_ORIGIN to an explicit comma-separated list of allowed origins.',
      );
    }
    return true;
  }

  const origins = trimmed
    .split(',')
    .map((origin) => origin.trim())
    .filter((origin) => origin.length > 0);

  return origins.length > 0 ? origins : false;
}

export function loadConfig(env: NodeJS.ProcessEnv = process.env): ServerConfig {
  if (env === process.env) {
    loadEnvFiles();
  }

  const mongodbUri = env.MONGODB_URI?.trim();
  if (!mongodbUri) {
    throw new Error(
      'Missing required environment variable MONGODB_URI. Set MONGODB_URI in server/.env (see server/.env.example).',
    );
  }

  if (PLACEHOLDER_URI_PATTERN.test(mongodbUri)) {
    throw new Error(
      'MONGODB_URI still contains an unedited placeholder (<user>, <db_password>, or <cluster>). Replace placeholders in server/.env before starting the server.',
    );
  }

  const mongodbDb = env.MONGODB_DB?.trim();
  if (!mongodbDb) {
    throw new Error(
      'Missing required environment variable MONGODB_DB. Set MONGODB_DB in server/.env (e.g., disaster_globe).',
    );
  }

  const isProduction = (env.NODE_ENV?.trim().toLowerCase() ?? '') === 'production';

  const rawPort = env.PORT?.trim() || '3001';
  const port = Number(rawPort);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Invalid PORT "${rawPort}". Expected an integer between 1 and 65535.`);
  }

  const host = env.HOST?.trim() || '0.0.0.0';
  const corsOrigin = parseCorsOrigin(env.CORS_ORIGIN, env.NODE_ENV);

  const rawRateLimitMax = env.RATE_LIMIT_MAX?.trim();
  const rateLimitMax = rawRateLimitMax ? Number(rawRateLimitMax) : DEFAULT_RATE_LIMIT_MAX;
  if (!Number.isInteger(rateLimitMax) || rateLimitMax < 1) {
    throw new Error(`Invalid RATE_LIMIT_MAX "${rawRateLimitMax}". Expected an integer >= 1.`);
  }

  const rawRateLimitWindow = env.RATE_LIMIT_WINDOW_MS?.trim();
  const rateLimitWindowMs = rawRateLimitWindow
    ? Number(rawRateLimitWindow)
    : DEFAULT_RATE_LIMIT_WINDOW_MS;
  if (!Number.isInteger(rateLimitWindowMs) || rateLimitWindowMs < 1000) {
    throw new Error(
      `Invalid RATE_LIMIT_WINDOW_MS "${rawRateLimitWindow}". Expected an integer >= 1000 milliseconds.`,
    );
  }

  const usgsFeedUrl = env.USGS_FEED_URL?.trim() || DEFAULT_USGS_FEED_URL;

  const rawInterval = env.INGEST_INTERVAL_MS?.trim();
  const ingestIntervalMs = rawInterval ? Number(rawInterval) : DEFAULT_INGEST_INTERVAL_MS;
  if (!Number.isFinite(ingestIntervalMs) || ingestIntervalMs < 1000) {
    throw new Error(
      `Invalid INGEST_INTERVAL_MS "${rawInterval}". Expected a number >= 1000 milliseconds.`,
    );
  }

  const enableWeatherPipelineScheduler =
    (env.ENABLE_WEATHER_PIPELINE_SCHEDULER?.trim().toLowerCase() ?? 'false') === 'true';
  const rawWeatherInterval = env.WEATHER_PIPELINE_INTERVAL_MS?.trim();
  const weatherPipelineIntervalMs = rawWeatherInterval
    ? Number(rawWeatherInterval)
    : DEFAULT_WEATHER_INTERVAL_MS;
  if (!Number.isFinite(weatherPipelineIntervalMs) || weatherPipelineIntervalMs < 60_000) {
    throw new Error(
      `Invalid WEATHER_PIPELINE_INTERVAL_MS "${rawWeatherInterval}". Expected >= 60000 milliseconds.`,
    );
  }
  const weatherPythonExecutable = env.WEATHER_PYTHON_BIN?.trim() || 'python';

  return {
    mongodbUri,
    mongodbDb,
    isProduction,
    port,
    host,
    corsOrigin,
    rateLimitMax,
    rateLimitWindowMs,
    usgsFeedUrl,
    ingestIntervalMs,
    enableWeatherPipelineScheduler,
    weatherPipelineIntervalMs,
    weatherPythonExecutable,
  };
}
