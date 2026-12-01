import { describe, expect, it } from 'vitest';
import {
  loadConfig,
  maskMongoUri,
  maskSecretsInText,
  parseCorsOrigin,
} from '../src/config.js';

describe('config validation and URI masking', () => {
  it('masks passwords in mongodb and mongodb+srv URIs', () => {
    expect(
      maskMongoUri('mongodb+srv://example-user:superSecret123@cluster0.example.mongodb.net/'),
    ).toBe('mongodb+srv://example-user:***@cluster0.example.mongodb.net/');

    expect(
      maskMongoUri('mongodb://admin:p@ss!word@localhost:27017/?retryWrites=true'),
    ).toBe('mongodb://admin:***@localhost:27017/?retryWrites=true');

    expect(maskMongoUri('mongodb://127.0.0.1:27017')).toBe('mongodb://127.0.0.1:27017');

    expect(
      maskSecretsInText(
        'Failed connecting to mongodb+srv://example-user:topSecret@cluster0.example.mongodb.net/ due to auth',
      ),
    ).toBe(
      'Failed connecting to mongodb+srv://example-user:***@cluster0.example.mongodb.net/ due to auth',
    );
  });

  it('fails fast when MONGODB_URI is missing', () => {
    expect(() => loadConfig({ MONGODB_DB: 'disaster_globe' })).toThrow(/MONGODB_URI/);
  });

  it('fails fast when MONGODB_URI still contains placeholder tokens', () => {
    expect(() =>
      loadConfig({
        MONGODB_URI: 'mongodb+srv://example-user:<db_password>@cluster0.example.mongodb.net/',
        MONGODB_DB: 'disaster_globe',
      }),
    ).toThrow(/placeholder/);

    expect(() =>
      loadConfig({
        MONGODB_URI: 'mongodb+srv://example-user:%3Cdb_password%3E@cluster0.example.mongodb.net/',
        MONGODB_DB: 'disaster_globe',
      }),
    ).toThrow(/placeholder/);

    expect(() =>
      loadConfig({
        MONGODB_URI: 'mongodb+srv://<user>:realPass@<cluster>.mongodb.net/',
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
    const config = loadConfig({
      MONGODB_URI: 'mongodb+srv://example-user:realPass@cluster0.example.mongodb.net/',
      MONGODB_DB: 'disaster_globe',
      NODE_ENV: 'production',
      CORS_ORIGIN: 'https://globe.example.org',
      RATE_LIMIT_MAX: '90',
      RATE_LIMIT_WINDOW_MS: '30000',
      PORT: '4000',
    });

    expect(config.mongodbUri).toBe(
      'mongodb+srv://example-user:realPass@cluster0.example.mongodb.net/',
    );
    expect(config.mongodbDb).toBe('disaster_globe');
    expect(config.isProduction).toBe(true);
    expect(config.corsOrigin).toEqual(['https://globe.example.org']);
    expect(config.rateLimitMax).toBe(90);
    expect(config.rateLimitWindowMs).toBe(30000);
    expect(config.port).toBe(4000);
  });
});
