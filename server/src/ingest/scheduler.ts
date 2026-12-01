import type { Collection } from 'mongodb';
import type { Event } from '@disaster-globe/shared';
import type { IngestAdapter } from '../adapters/types.js';
import { runIngestCycle, type IngestLogger, type IngestResult } from './ingestService.js';

export interface SchedulerLogger extends IngestLogger {
  warn(obj: Record<string, unknown>, msg?: string): void;
}

export interface IngestSchedulerOptions {
  collection: Collection<Event>;
  adapters: readonly IngestAdapter[];
  intervalMs: number;
  logger: SchedulerLogger;
}

export interface IngestScheduler {
  start(): Promise<IngestResult[]>;
  stop(): void;
  triggerOnce(): Promise<IngestResult[]>;
}

/**
 * Runs all configured ingest adapters immediately on startup and then on a
 * fixed interval (default 5 minutes), guarding against overlapping runs.
 */
export function createIngestScheduler(options: IngestSchedulerOptions): IngestScheduler {
  const { collection, adapters, intervalMs, logger } = options;

  let timer: NodeJS.Timeout | null = null;
  let inFlight = false;

  async function triggerOnce(): Promise<IngestResult[]> {
    if (inFlight) {
      logger.warn({ intervalMs }, 'Skipping scheduled ingest because previous run is still active');
      return [];
    }

    inFlight = true;
    try {
      return await runIngestCycle(collection, adapters, logger);
    } finally {
      inFlight = false;
    }
  }

  return {
    async start(): Promise<IngestResult[]> {
      if (timer) {
        return [];
      }

      const initialResults = await triggerOnce();

      timer = setInterval(() => {
        void triggerOnce();
      }, intervalMs);

      logger.info(
        {
          intervalMs,
          sources: adapters.map((adapter) => adapter.source),
        },
        `Ingest scheduler started (running every ${Math.round(intervalMs / 1000)}s)`,
      );

      return initialResults;
    },

    stop(): void {
      if (timer) {
        clearInterval(timer);
        timer = null;
        logger.info({}, 'Ingest scheduler stopped');
      }
    },

    triggerOnce,
  };
}
