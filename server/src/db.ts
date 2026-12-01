import { MongoClient, type Collection, type Db } from 'mongodb';
import type {
  CycloneForecastRecord,
  CycloneVerificationRecord,
  Event,
  VerificationRecord,
  WeatherRunManifest,
} from '@disaster-globe/shared';

export const EVENTS_COLLECTION_NAME = 'events';
export const WEATHER_RUNS_COLLECTION_NAME = 'weather_runs';
export const VERIFICATION_COLLECTION_NAME = 'verification';
export const CYCLONE_FORECASTS_COLLECTION_NAME = 'cyclone_forecasts';
export const CYCLONE_VERIFICATION_COLLECTION_NAME = 'cyclone_verification';

export interface DatabaseContext {
  client: MongoClient;
  db: Db;
  eventsCollection: Collection<Event>;
  weatherRunsCollection: Collection<WeatherRunManifest>;
  verificationCollection: Collection<VerificationRecord>;
  cycloneForecastsCollection: Collection<CycloneForecastRecord>;
  cycloneVerificationCollection: Collection<CycloneVerificationRecord>;
}

/**
 * Ensures required indexes exist on the "events" collection:
 *  - unique compound index on (source, sourceId)
 *  - 2dsphere geospatial index on geometry
 *  - index on startTime (descending for recent-first queries)
 *  - multikey index on alsoReportedBy (for fast cross-source dedupe reconciliation)
 */
export async function ensureEventIndexes(collection: Collection<Event>): Promise<void> {
  await collection.createIndexes([
    {
      key: { source: 1, sourceId: 1 },
      unique: true,
      name: 'idx_source_sourceId_unique',
    },
    {
      key: { geometry: '2dsphere' },
      name: 'idx_geometry_2dsphere',
    },
    {
      key: { startTime: -1 },
      name: 'idx_startTime',
    },
    {
      key: { 'alsoReportedBy.source': 1, 'alsoReportedBy.sourceId': 1 },
      name: 'idx_alsoReportedBy',
    },
  ]);
}

/**
 * Migrates legacy Milestone 3 weather_runs documents (missing `model` or uppercase
 * `model: "GFS"`) to canonical `model: "gfs"`, drops the legacy single-field unique
 * `runTime` index if present, and ensures the compound unique index `(model, runTime)`.
 */
export async function ensureWeatherRunIndexes(
  collection: Collection<WeatherRunManifest>,
): Promise<void> {
  try {
    const indexes = await collection.indexes();
    if (indexes.some((idx) => idx.name === 'idx_weather_runTime_unique')) {
      await collection.dropIndex('idx_weather_runTime_unique');
    }
  } catch {
    // Collection may not exist yet on first boot; safe to ignore
  }

  // Migrate legacy GFS docs without touching already-canonical documents
  await collection.updateMany(
    { $or: [{ model: { $exists: false } }, { model: 'GFS' }] },
    { $set: { model: 'gfs' } },
  );

  await collection.createIndexes([
    {
      key: { model: 1, runTime: -1 },
      unique: true,
      name: 'idx_weather_model_runTime_unique',
    },
    {
      key: { model: 1, status: 1, runTime: -1 },
      name: 'idx_weather_model_status_runTime',
    },
  ]);
}

export async function ensureVerificationIndexes(
  verificationCollection: Collection<VerificationRecord>,
  cycloneForecastsCollection: Collection<CycloneForecastRecord>,
  cycloneVerificationCollection: Collection<CycloneVerificationRecord>,
): Promise<void> {
  await Promise.all([
    verificationCollection.createIndexes([
      {
        key: { model: 1, truthSource: 1, region: 1, variable: 1, leadHour: 1 },
        unique: true,
        name: 'idx_verification_key_unique',
      },
      {
        key: { region: 1, variable: 1, truthSource: 1 },
        name: 'idx_verification_query',
      },
    ]),
    cycloneForecastsCollection.createIndexes([
      {
        key: { eventId: 1, model: 1, initTime: -1 },
        unique: true,
        name: 'idx_cyclone_fc_event_model_init_unique',
      },
      {
        key: { initTime: -1 },
        name: 'idx_cyclone_fc_initTime',
      },
    ]),
    cycloneVerificationCollection.createIndexes([
      {
        key: { model: 1, leadHour: 1, truthLevel: 1 },
        unique: true,
        name: 'idx_cyclone_ver_model_lead_level_unique',
      },
    ]),
  ]);
}

export async function connectDatabase(
  uri: string,
  dbName: string,
): Promise<DatabaseContext> {
  const client = new MongoClient(uri);
  await client.connect();

  // Pass database name explicitly because the connection URI has no default database.
  const db = client.db(dbName);
  const eventsCollection = db.collection<Event>(EVENTS_COLLECTION_NAME);
  const weatherRunsCollection = db.collection<WeatherRunManifest>(WEATHER_RUNS_COLLECTION_NAME);
  const verificationCollection = db.collection<VerificationRecord>(VERIFICATION_COLLECTION_NAME);
  const cycloneForecastsCollection = db.collection<CycloneForecastRecord>(
    CYCLONE_FORECASTS_COLLECTION_NAME,
  );
  const cycloneVerificationCollection = db.collection<CycloneVerificationRecord>(
    CYCLONE_VERIFICATION_COLLECTION_NAME,
  );

  await Promise.all([
    ensureEventIndexes(eventsCollection),
    ensureWeatherRunIndexes(weatherRunsCollection),
    ensureVerificationIndexes(
      verificationCollection,
      cycloneForecastsCollection,
      cycloneVerificationCollection,
    ),
  ]);

  return {
    client,
    db,
    eventsCollection,
    weatherRunsCollection,
    verificationCollection,
    cycloneForecastsCollection,
    cycloneVerificationCollection,
  };
}
