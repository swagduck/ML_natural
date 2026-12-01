import { MongoClient, MongoServerError } from 'mongodb';
import { loadConfig, maskMongoUri, maskSecretsInText } from '../config.js';
import { EVENTS_COLLECTION_NAME } from '../db.js';

async function main(): Promise<void> {
  const config = loadConfig();
  const maskedUri = maskMongoUri(config.mongodbUri);

  console.log(`Connecting to MongoDB (${maskedUri})...`);
  console.log(`Database: ${config.mongodbDb}`);

  const client = new MongoClient(config.mongodbUri, {
    serverSelectionTimeoutMS: 10_000,
  });

  try {
    await client.connect();

    // Pass database name explicitly because the URI has no default database.
    const db = client.db(config.mongodbDb);
    const pingResult = await db.command({ ping: 1 });
    console.log(`Ping: ${pingResult.ok === 1 ? 'OK' : JSON.stringify(pingResult)}`);

    try {
      const indexes = await db.collection(EVENTS_COLLECTION_NAME).indexes();
      console.log(`Indexes on "${EVENTS_COLLECTION_NAME}" (${indexes.length}):`);
      for (const idx of indexes) {
        const flags = idx.unique ? ' [unique]' : '';
        console.log(`  - ${idx.name}: ${JSON.stringify(idx.key)}${flags}`);
      }
    } catch (err) {
      if (err instanceof MongoServerError && err.code === 26) {
        console.log(
          `Indexes on "${EVENTS_COLLECTION_NAME}": collection does not exist yet (start the server once to create indexes).`,
        );
      } else {
        throw err;
      }
    }
  } finally {
    await client.close();
  }
}

main().catch((err) => {
  const message =
    err instanceof Error ? maskSecretsInText(err.message) : maskSecretsInText(String(err));
  console.error(`MongoDB check failed: ${message}`);
  process.exit(1);
});
