import type { Event } from '@disaster-globe/shared';

/**
 * Standard interface implemented by every data-source ingest adapter.
 * Additional sources (cyclones, wildfires, volcanoes, etc.) implement
 * this same contract so the ingest pipeline stays source-agnostic.
 */
export interface IngestAdapter {
  readonly source: string;
  fetch(): Promise<Event[]>;
}
