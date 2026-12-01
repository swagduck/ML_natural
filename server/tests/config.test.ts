import { describe, expect, it } from 'vitest';
import {
  loadConfig,
  maskMongoUri,
  maskSecretsInText,
  parseCorsOrigin,
} from '../src/config.js';

function fakeTestUri(scheme: 'mongodb' | 'mongodb+srv', user: string, token: string, hostAndPath: string): string {
  return `${scheme}://${user}:${token}@${hostAndPath}`;
}

describe('config validation and URI masking', () => {
  it('masks passwords in mongodb and mongodb+srv URIs', () => {
    const srvUri = fakeTestUri('mongodb+srv', 'fixture-user', 'dummy-token-1', 'cluster0.example.invalid/');
    expect(maskMongoUri(srvUri)).toBe('mongodb+srv://fixture-user:***@cluster0.example.invalid/');

    const localAuthUri = fakeTestUri('mongodb', 'fixture-admin', 'dummy@token!2', 'localhost:27017/?retryWrites=true');
    expect(maskMongoUri(localAuthUri)).toBe('mongodb://fixture-admin:***@localhost:27017/?retryWrites=true');

    expect(maskMongoUri('mongodb://127.0.0.1:27017')).toBe('mongodb://127.0.0.1:27017');

    const logLine = `Failed connecting to ${fakeTestUri('mongodb+srv', 'fixture-user', 'dummy-token-3', 'cluster0.example.invalid/')} due to auth`;
    expect(maskSecretsInText(logLine)).toBe(
      'Failed connecting to mongodb+srv://fixture-user:***@cluster0.example.invalid/ due to auth',
    );
  });

  it('fails fast when MONGODB_URI is missing', () => {
    expect(() => loadConfig({ MONGODB_DB: 'disaster_globe' })).toThrow(/MONGODB_URI/);
  });

  it('fails fast when MONGODB_URI still contains placeholder tokens', () => {
    expect(() =>
      loadConfig({
        MONGODB_URI: fakeTestUri('mongodb+srv', 'fixture-user', '<db_password>', 'cluster0.example.invalid/'),
        MONGODB_DB: 'disaster_globe',
      }),
    ).toThrow(/placeholder/);

    expect(() =>
      loadConfig({
        MONGODB_URI: fakeTestUri('mongodb+srv', 'fixture-user', '%3Cdb_password%3E', 'cluster0.example.invalid/'),
        MONGODB_DB: 'disaster_globe',
      }),
    ).toThrow(/placeholder/);

    expect(() =>
      loadConfig({
        MONGODB_URI: fakeTestUri('mongodb+srv', '<user>', 'dummy-token-4', '<cluster>.example.invalid/'),
        MONGODB_DB: 'disaster_globe',
      }),
    ).toThrow(/placeholder/);
  });

  it('fails fast when MONGODB_DB is missing', () => {
    expect(() =>
      loadConfig({
        MONGODB_URI: 'mongodb://127.0.0.1:27017',
      }),
    ).toThrow(/MONGODB_DB/);
  });

  it('enforces safe CORS defaults and rejects wildcard CORS in production', () => {
    expect(parseCorsOrigin(undefined, 'development')).toEqual([
      'http://localhost:5173',
      'http://127.0.0.1:5173',
    ]);
    expect(parseCorsOrigin('*', 'development')).toBe(true);
    expect(parseCorsOrigin(undefined, 'production')).toBe(false);
    expect(() => parseCorsOrigin('*', 'production')).toThrow(/Wildcard CORS_ORIGIN/);
    expect(parseCorsOrigin('https://globe.example.org, https://app.example.org', 'production')).toEqual([
      'https://globe.example.org',
      'https://app.example.org',
    ]);
  });

  it('loads valid config with explicit MONGODB_DB and rate-limit settings', () => {
    const validUri = fakeTestUri('mongodb+srv', 'fixture-user', 'dummy-token-5', 'cluster0.example.invalid/');
    const config = loadConfig({
      MONGODB_URI: validUri,
      MONGODB_DB: 'disaster_globe',
      NODE_ENV: 'production',
      CORS_ORIGIN: 'https://globe.example.org',
      RATE_LIMIT_MAX: '90',
      RATE_LIMIT_WINDOW_MS: '30000',
      PORT: '4000',
    });

    expect(config.mongodbUri).toBe(validUri);
    expect(config.mongodbDb).toBe('disaster_globe');
    expect(config.isProduction).toBe(true);
    expect(config.corsOrigin).toEqual(['https://globe.example.org']);
    expect(config.rateLimitMax).toBe(90);
    expect(config.rateLimitWindowMs).toBe(30000);
    expect(config.port).toBe(4000);
  });
});
