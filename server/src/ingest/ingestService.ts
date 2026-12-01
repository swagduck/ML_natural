import type { AnyBulkWriteOperation, Collection, ObjectId, WithId } from 'mongodb';
import type { Event } from '@disaster-globe/shared';
import type { IngestAdapter } from '../adapters/types.js';
import {
  areCrossSourceDuplicates,
  deduplicateEvents,
  mergeDuplicateEvents,
} from './dedupe.js';

export interface IngestResult {
  source: string;
  fetched: number;
  inserted: number;
  updated: number;
  unchanged: number;
  merged?: number;
}

export interface IngestLogger {
  info(obj: Record<string, unknown>, msg?: string): void;
  error(obj: Record<string, unknown>, msg?: string): void;
}

function stripUndefinedProps<T extends object>(obj: T): T {
  const result: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(obj)) {
    if (value !== undefined) {
      result[key] = value;
    }
  }
  return result as T;
}

function buildUpsertOperation(event: Event): AnyBulkWriteOperation<Event> {
  const setFields: Partial<Event> = {
    source: event.source,
    sourceId: event.sourceId,
    type: event.type,
    title: event.title,
    severity: event.severity,
    geometry: event.geometry,
    startTime: event.startTime,
    updatedTime: event.updatedTime,
    url: event.url,
  };

  if (event.raw !== undefined) {
    setFields.raw = event.raw;
  }

  const unsetFields: Partial<
    Record<'magnitude' | 'track' | 'forecastTrack' | 'props' | 'alsoReportedBy', ''>
  > = {};

  if (event.magnitude !== undefined) {
    setFields.magnitude = event.magnitude;
  } else {
    unsetFields.magnitude = '';
  }

  if (event.track !== undefined) {
    setFields.track = event.track;
  } else {
    unsetFields.track = '';
  }

  if (event.forecastTrack !== undefined) {
    setFields.forecastTrack = event.forecastTrack;
  } else {
    unsetFields.forecastTrack = '';
  }

  if (event.props !== undefined && Object.keys(stripUndefinedProps(event.props)).length > 0) {
    setFields.props = stripUndefinedProps(event.props);
  } else {
    unsetFields.props = '';
  }

  if (event.alsoReportedBy && event.alsoReportedBy.length > 0) {
    setFields.alsoReportedBy = event.alsoReportedBy;
  } else {
    unsetFields.alsoReportedBy = '';
  }

  const update: Record<string, unknown> = { $set: setFields };
  if (Object.keys(unsetFields).length > 0) {
    update.$unset = unsetFields;
  }

  return {
    updateOne: {
      filter: { source: event.source, sourceId: event.sourceId },
      update,
      upsert: true,
    },
  };
}

/**
 * Reconciles an already in-memory-deduped batch against existing MongoDB documents
 * so partial ingest runs or source order changes never create cross-source duplicates.
 */
async function reconcileAgainstExistingDb(
  collection: Collection<Event>,
  incomingEvents: Event[],
): Promise<{ eventsToUpsert: Event[]; staleIdsToDelete: ObjectId[]; dbMergedCount: number }> {
  if (incomingEvents.length === 0) {
    return { eventsToUpsert: [], staleIdsToDelete: [], dbMergedCount: 0 };
  }

  const incomingTypes = Array.from(new Set(incomingEvents.map((ev) => ev.type)));

  // Fetch existing docs of the same types (without heavy `raw` field) for fast reconciliation.
  const existingDocs = (await collection
    .find({ type: { $in: incomingTypes } }, { projection: { raw: 0 } })
    .toArray()) as WithId<Event>[];

  if (existingDocs.length === 0) {
    return { eventsToUpsert: incomingEvents, staleIdsToDelete: [], dbMergedCount: 0 };
  }

  const existingByKey = new Map<string, WithId<Event>>();
  const existingByAlsoKey = new Map<string, WithId<Event>>();
  const existingByType = new Map<string, WithId<Event>[]>();

  for (const doc of existingDocs) {
    existingByKey.set(`${doc.source}:${doc.sourceId}`, doc);
    if (doc.alsoReportedBy) {
      for (const alias of doc.alsoReportedBy) {
        existingByAlsoKey.set(`${alias.source}:${alias.sourceId}`, doc);
      }
    }
    const bucket = existingByType.get(doc.type) ?? [];
    bucket.push(doc);
    existingByType.set(doc.type, bucket);
  }

  const staleIdsMap = new Map<string, ObjectId>();
  const finalByKey = new Map<string, Event>();
  let dbMergedCount = 0;

  for (const incoming of incomingEvents) {
    const incomingKey = `${incoming.source}:${incoming.sourceId}`;

    // 1. If incoming event carries aliases in alsoReportedBy that exist as standalone DB docs, mark those stale docs for removal.
    if (incoming.alsoReportedBy) {
      for (const alias of incoming.alsoReportedBy) {
        const aliasDoc = existingByKey.get(`${alias.source}:${alias.sourceId}`);
        if (aliasDoc) {
          staleIdsMap.set(aliasDoc._id.toHexString(), aliasDoc._id);
        }
      }
    }

    // 2. If exact primary doc already exists in DB, preserve any alsoReportedBy entries from other sources not in this batch.
    const exactDoc = existingByKey.get(incomingKey);
    if (exactDoc) {
      if (exactDoc.alsoReportedBy && exactDoc.alsoReportedBy.length > 0 && !incoming.alsoReportedBy) {
        // Check if existing aliases still belong to other sources
        const merged = mergeDuplicateEvents(incoming, {
          ...exactDoc,
          // Keep incoming's fresh data while preserving prior cross-source attribution
          source: incoming.source,
          sourceId: incoming.sourceId,
          alsoReportedBy: exactDoc.alsoReportedBy,
        });
        finalByKey.set(incomingKey, merged);
      } else {
        finalByKey.set(incomingKey, incoming);
      }
      continue;
    }

    // 3. Check if incoming (source, sourceId) is already recorded in an existing primary doc's alsoReportedBy
    const parentViaAlias = existingByAlsoKey.get(incomingKey);
    if (parentViaAlias && !staleIdsMap.has(parentViaAlias._id.toHexString())) {
      const merged = mergeDuplicateEvents(parentViaAlias, incoming);
      if (merged.source !== parentViaAlias.source || merged.sourceId !== parentViaAlias.sourceId) {
        staleIdsMap.set(parentViaAlias._id.toHexString(), parentViaAlias._id);
      }
      const key = `${merged.source}:${merged.sourceId}`;
      const prior = finalByKey.get(key);
      finalByKey.set(key, prior ? mergeDuplicateEvents(prior, merged) : merged);
      dbMergedCount++;
      continue;
    }

    // 4. Spatial + temporal cross-source check against existing DB docs of the same type
    const candidates = existingByType.get(incoming.type) ?? [];
    let matchedExisting: WithId<Event> | undefined;
    for (const candidate of candidates) {
      if (staleIdsMap.has(candidate._id.toHexString())) {
        continue;
      }
      if (areCrossSourceDuplicates(candidate, incoming)) {
        matchedExisting = candidate;
        break;
      }
    }

    if (matchedExisting) {
      const merged = mergeDuplicateEvents(matchedExisting, incoming);
      if (
        merged.source !== matchedExisting.source ||
        merged.sourceId !== matchedExisting.sourceId
      ) {
        staleIdsMap.set(matchedExisting._id.toHexString(), matchedExisting._id);
      }
      const key = `${merged.source}:${merged.sourceId}`;
      const prior = finalByKey.get(key);
      finalByKey.set(key, prior ? mergeDuplicateEvents(prior, merged) : merged);
      dbMergedCount++;
      continue;
    }

    finalByKey.set(incomingKey, incoming);
  }

  return {
    eventsToUpsert: Array.from(finalByKey.values()),
    staleIdsToDelete: Array.from(staleIdsMap.values()),
    dbMergedCount,
  };
}

/**
 * Deduplicates and upserts normalized events into MongoDB keyed by (source, sourceId).
 * Returns exact inserted, updated, unchanged, and merged counts.
 */
export async function upsertEvents(
  collection: Collection<Event>,
  events: Event[],
  source = 'unknown',
): Promise<IngestResult> {
  if (events.length === 0) {
    return {
      source,
      fetched: 0,
      inserted: 0,
      updated: 0,
      unchanged: 0,
      merged: 0,
    };
  }

  const { events: batchDeduped, mergedCount: batchMerged } = deduplicateEvents(events);
  const { eventsToUpsert, staleIdsToDelete, dbMergedCount } = await reconcileAgainstExistingDb(
    collection,
    batchDeduped,
  );

  if (staleIdsToDelete.length > 0) {
    await collection.deleteMany({ _id: { $in: staleIdsToDelete } });
  }

  if (eventsToUpsert.length === 0) {
    return {
      source,
      fetched: events.length,
      inserted: 0,
      updated: 0,
      unchanged: 0,
      merged: batchMerged + dbMergedCount,
    };
  }

  const ops = eventsToUpsert.map(buildUpsertOperation);
  const result = await collection.bulkWrite(ops, { ordered: false });

  const inserted = result.upsertedCount;
  const updated = result.modifiedCount;
  const unchanged = Math.max(0, result.matchedCount - result.modifiedCount);

  return {
    source,
    fetched: events.length,
    inserted,
    updated,
    unchanged,
    merged: batchMerged + dbMergedCount,
  };
}

/**
 * Runs all configured adapters concurrently; one failing source never prevents
 * the remaining sources from being deduplicated and upserted.
 */
export async function runIngestCycle(
  collection: Collection<Event>,
  adapters: readonly IngestAdapter[],
  logger: IngestLogger,
): Promise<IngestResult[]> {
  const startedAt = Date.now();
  const perSourceFetched = new Map<string, number>();
  const allFetchedEvents: Event[] = [];

  const settled = await Promise.allSettled(
    adapters.map(async (adapter) => {
      const adapterStart = Date.now();
      const events = await adapter.fetch();
      return { source: adapter.source, events, durationMs: Date.now() - adapterStart };
    }),
  );

  for (let i = 0; i < settled.length; i++) {
    const adapter = adapters[i];
    const outcome = settled[i];

    if (outcome.status === 'fulfilled') {
      perSourceFetched.set(outcome.value.source, outcome.value.events.length);
      allFetchedEvents.push(...outcome.value.events);
      logger.info(
        {
          source: outcome.value.source,
          fetched: outcome.value.events.length,
          durationMs: outcome.value.durationMs,
        },
        `Fetched ${outcome.value.events.length} events from ${outcome.value.source}`,
      );
    } else {
      logger.error(
        {
          source: adapter.source,
          err: outcome.reason instanceof Error ? outcome.reason.message : String(outcome.reason),
        },
        `Ingest fetch failed for ${adapter.source}; continuing with remaining sources`,
      );
    }
  }

  if (allFetchedEvents.length === 0) {
    return [];
  }

  const sourceLabel = Array.from(perSourceFetched.keys()).join('+');
  const summary = await upsertEvents(collection, allFetchedEvents, sourceLabel);
  const durationMs = Date.now() - startedAt;

  logger.info(
    {
      sources: Object.fromEntries(perSourceFetched),
      fetched: summary.fetched,
      inserted: summary.inserted,
      updated: summary.updated,
      unchanged: summary.unchanged,
      merged: summary.merged ?? 0,
      durationMs,
    },
    `Ingest completed (${sourceLabel}): fetched=${summary.fetched}, merged=${summary.merged ?? 0}, inserted=${summary.inserted}, updated=${summary.updated}, unchanged=${summary.unchanged}`,
  );

  return [summary];
}
