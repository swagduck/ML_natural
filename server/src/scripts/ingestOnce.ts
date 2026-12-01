import { loadConfig, maskMongoUri, maskSecretsInText } from '../config.js';
import { connectDatabase } from '../db.js';
import { createUsgsEarthquakeAdapter } from '../adapters/usgsEarthquakes.js';
import { createGdacsAdapter } from '../adapters/gdacs.js';
import { createEonetAdapter } from '../adapters/eonet.js';
import { runIngestCycle } from '../ingest/ingestService.js';

/**
 * Runs a single multi-source disaster ingest pass (USGS + GDACS + NASA EONET)
 * into MongoDB and exits cleanly without starting the HTTP server.
 */
async function main(): Promise<void> {
  const config = loadConfig();
  console.log(`Connecting to MongoDB (${maskMongoUri(config.mongodbUri)}) db=${config.mongodbDb}`);

  const dbContext = await connectDatabase(config.mongodbUri, config.mongodbDb);
  const logger = {
    info: (obj: unknown, msg?: string) => console.log(msg ? `${msg} ${JSON.stringify(obj)}` : obj),
    warn: (obj: unknown, msg?: string) => console.warn(msg ? `${msg} ${JSON.stringify(obj)}` : obj),
    error: (obj: unknown, msg?: string) =>
      console.error(msg ? `${msg} ${JSON.stringify(obj)}` : obj),
  };

  try {
    const adapters = [
      createUsgsEarthquakeAdapter({ feedUrl: config.usgsFeedUrl, logger }),
      createGdacsAdapter({ logger }),
      createEonetAdapter({ logger }),
    ];
    const results = await runIngestCycle(dbContext.eventsCollection, adapters, logger);
    const totalDocs = await dbContext.eventsCollection.countDocuments();
    console.log(
      `Ingest complete: ${JSON.stringify(results)} (total events in collection: ${totalDocs})`,
    );
  } finally {
    await dbContext.client.close();
  }
}

main().catch((err) => {
  const message =
    err instanceof Error ? maskSecretsInText(err.message) : maskSecretsInText(String(err));
  console.error(`One-shot ingest failed: ${message}`);
  process.exit(1);
});
