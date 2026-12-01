import { loadConfig, maskMongoUri, maskSecretsInText } from './config.js';
import { connectDatabase } from './db.js';
import { createUsgsEarthquakeAdapter } from './adapters/usgsEarthquakes.js';
import { createGdacsAdapter } from './adapters/gdacs.js';
import { createEonetAdapter } from './adapters/eonet.js';
import { createIngestScheduler } from './ingest/scheduler.js';
import { createWeatherPipelineScheduler } from './ingest/weatherScheduler.js';
import { buildServer } from './app.js';

async function main(): Promise<void> {
  const config = loadConfig();

  const dbContext = await connectDatabase(config.mongodbUri, config.mongodbDb);

  const app = await buildServer({
    eventsCollection: dbContext.eventsCollection,
    weatherRunsCollection: dbContext.weatherRunsCollection,
    verificationCollection: dbContext.verificationCollection,
    cycloneForecastsCollection: dbContext.cycloneForecastsCollection,
    cycloneVerificationCollection: dbContext.cycloneVerificationCollection,
    corsOrigin: config.corsOrigin,
    isProduction: config.isProduction,
    rateLimit: {
      max: config.rateLimitMax,
      timeWindow: config.rateLimitWindowMs,
    },
    logger: true,
  });

  app.log.info(
    {
      mongodbUri: maskMongoUri(config.mongodbUri),
      dbName: config.mongodbDb,
      usgsFeedUrl: config.usgsFeedUrl,
      ingestIntervalMs: config.ingestIntervalMs,
      weatherSchedulerEnabled: config.enableWeatherPipelineScheduler,
    },
    'Connected to MongoDB and ensured events + weather_runs collection indexes',
  );

  const adapters = [
    createUsgsEarthquakeAdapter({
      feedUrl: config.usgsFeedUrl,
      logger: app.log,
    }),
    createGdacsAdapter({
      logger: app.log,
    }),
    createEonetAdapter({
      logger: app.log,
    }),
  ];

  const scheduler = createIngestScheduler({
    collection: dbContext.eventsCollection,
    adapters,
    intervalMs: config.ingestIntervalMs,
    logger: app.log,
  });

  const weatherScheduler = createWeatherPipelineScheduler({
    enabled: config.enableWeatherPipelineScheduler,
    intervalMs: config.weatherPipelineIntervalMs,
    pythonExecutable: config.weatherPythonExecutable,
    runOnStartup: false,
    logger: app.log,
  });

  let shuttingDown = false;
  const shutdown = async (signal: string): Promise<void> => {
    if (shuttingDown) {
      return;
    }
    shuttingDown = true;
    app.log.info({ signal }, 'Shutting down server');
    scheduler.stop();
    weatherScheduler.stop();
    await app.close();
    await dbContext.client.close();
    process.exit(0);
  };

  process.on('SIGINT', () => void shutdown('SIGINT'));
  process.on('SIGTERM', () => void shutdown('SIGTERM'));

  await scheduler.start();
  weatherScheduler.start();

  await app.listen({ port: config.port, host: config.host });
}

main().catch((err) => {
  const message =
    err instanceof Error ? maskSecretsInText(err.message) : maskSecretsInText(String(err));
  console.error(`Fatal server startup error: ${message}`);
  process.exit(1);
});
