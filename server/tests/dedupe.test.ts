import { describe, expect, it } from 'vitest';
import type { Event } from '@disaster-globe/shared';
import {
  areCrossSourceDuplicates,
  deduplicateEvents,
  haversineDistanceKm,
  mergeDuplicateEvents,
} from '../src/ingest/dedupe.js';

function makeEvent(overrides: Partial<Event> & Pick<Event, 'source' | 'sourceId' | 'type'>): Event {
  return {
    title: `${overrides.type} ${overrides.sourceId}`,
    severity: 1,
    geometry: { type: 'Point', coordinates: [0, 0] },
    startTime: new Date('2026-11-30T00:00:00Z'),
    updatedTime: new Date('2026-11-30T00:00:00Z'),
    url: '',
    ...overrides,
  };
}

describe('cross-source deduplication', () => {
  it('computes accurate Haversine distances', () => {
    // Tokyo to Yokohama (~28 km)
    const dist = haversineDistanceKm([139.6917, 35.6895], [139.638, 35.4437]);
    expect(dist).toBeGreaterThan(25);
    expect(dist).toBeLessThan(32);
  });

  it('merges USGS and GDACS earthquakes within distance & time window and keeps richest record', () => {
    const usgsEq = makeEvent({
      source: 'usgs',
      sourceId: 'us6000abc',
      type: 'earthquake',
      title: 'M 6.1 - 45 km E of Honshu, Japan',
      severity: 3,
      magnitude: 6.1,
      geometry: { type: 'Point', coordinates: [141.2, 37.5] },
      startTime: new Date('2026-11-30T01:00:00Z'),
      updatedTime: new Date('2026-11-30T01:15:00Z'),
      props: {
        depthKm: 32.4,
        country: 'Japan',
        status: 'reviewed',
        description: 'Magnitude 6.1 earthquake near Honshu, Japan at a depth of 32.4 km.',
      },
    });

    const gdacsEq = makeEvent({
      source: 'gdacs',
      sourceId: 'EQ-1580999',
      type: 'earthquake',
      title: 'Earthquake in Japan',
      severity: 2,
      magnitude: 6.0,
      geometry: { type: 'Point', coordinates: [141.32, 37.58] }, // ~14 km away
      startTime: new Date('2026-11-30T01:00:12Z'), // 12 seconds later
      updatedTime: new Date('2026-11-30T01:20:00Z'),
      props: {
        alertLevel: 'orange',
        populationExposed: 250_000,
        country: 'Japan',
      },
    });

    expect(areCrossSourceDuplicates(usgsEq, gdacsEq)).toBe(true);

    const { events, mergedCount } = deduplicateEvents([gdacsEq, usgsEq]);
    expect(mergedCount).toBe(1);
    expect(events).toHaveLength(1);

    const merged = events[0];
    expect(merged.source).toBe('usgs');
    expect(merged.sourceId).toBe('us6000abc');
    expect(merged.severity).toBe(3);
    expect(merged.props?.depthKm).toBe(32.4);
    // Enriched with GDACS-only fields
    expect(merged.props?.alertLevel).toBe('orange');
    expect(merged.props?.populationExposed).toBe(250_000);
    expect(merged.alsoReportedBy).toEqual([{ source: 'gdacs', sourceId: 'EQ-1580999' }]);
  });

  it('does NOT merge two distinct aftershocks from the same source', () => {
    const mainshock = makeEvent({
      source: 'usgs',
      sourceId: 'us1',
      type: 'earthquake',
      geometry: { type: 'Point', coordinates: [141.2, 37.5] },
      startTime: new Date('2026-11-30T01:00:00Z'),
    });
    const aftershock = makeEvent({
      source: 'usgs',
      sourceId: 'us2',
      type: 'earthquake',
      geometry: { type: 'Point', coordinates: [141.21, 37.51] },
      startTime: new Date('2026-11-30T01:03:00Z'),
    });

    expect(areCrossSourceDuplicates(mainshock, aftershock)).toBe(false);
    const { events, mergedCount } = deduplicateEvents([mainshock, aftershock]);
    expect(mergedCount).toBe(0);
    expect(events).toHaveLength(2);
  });

  it('does NOT merge earthquakes outside distance or time thresholds', () => {
    const usgsEq = makeEvent({
      source: 'usgs',
      sourceId: 'us1',
      type: 'earthquake',
      geometry: { type: 'Point', coordinates: [141.2, 37.5] },
      startTime: new Date('2026-11-30T01:00:00Z'),
    });
    const farGdacs = makeEvent({
      source: 'gdacs',
      sourceId: 'EQ-far',
      type: 'earthquake',
      geometry: { type: 'Point', coordinates: [143.0, 38.5] }, // >190 km away
      startTime: new Date('2026-11-30T01:00:05Z'),
    });
    const laterGdacs = makeEvent({
      source: 'gdacs',
      sourceId: 'EQ-late',
      type: 'earthquake',
      geometry: { type: 'Point', coordinates: [141.21, 37.51] },
      startTime: new Date('2026-11-30T02:00:00Z'), // 1 hour later (> 10 min)
    });

    expect(areCrossSourceDuplicates(usgsEq, farGdacs)).toBe(false);
    expect(areCrossSourceDuplicates(usgsEq, laterGdacs)).toBe(false);
  });

  it('merges GDACS and EONET tropical cyclones and keeps the richer GDACS record with forecastTrack', () => {
    const gdacsCyclone = makeEvent({
      source: 'gdacs',
      sourceId: 'TC-1001346',
      type: 'cyclone',
      title: 'Tropical Cyclone MURASU-26',
      severity: 3,
      geometry: { type: 'Point', coordinates: [85.2, 13.4] },
      track: {
        type: 'LineString',
        coordinates: [
          [87.0, 11.5],
          [85.2, 13.4],
        ],
      },
      forecastTrack: {
        type: 'LineString',
        coordinates: [
          [85.2, 13.4],
          [82.5, 15.0],
        ],
      },
      startTime: new Date('2026-11-27T00:00:00Z'),
      updatedTime: new Date('2026-11-30T00:00:00Z'),
      props: {
        windKnots: 95,
        category: 'Category 2',
        alertLevel: 'red',
        country: 'India',
        populationExposed: 800_000,
        status: 'active',
      },
    });

    const eonetCyclone = makeEvent({
      source: 'eonet',
      sourceId: 'EONET_TC_88',
      type: 'cyclone',
      title: 'Tropical Cyclone Murasu',
      severity: 2,
      geometry: { type: 'Point', coordinates: [85.8, 13.0] }, // ~79 km away
      track: {
        type: 'LineString',
        coordinates: [
          [88.0, 10.5],
          [87.0, 11.5],
          [85.8, 13.0],
        ],
      },
      startTime: new Date('2026-11-26T18:00:00Z'),
      updatedTime: new Date('2026-11-29T18:00:00Z'),
      props: {
        windKnots: 90,
        pressureHpa: 965,
        status: 'active',
      },
    });

    const merged = mergeDuplicateEvents(eonetCyclone, gdacsCyclone);
    expect(merged.source).toBe('gdacs');
    expect(merged.sourceId).toBe('TC-1001346');
    expect(merged.forecastTrack?.coordinates).toHaveLength(2);
    // Keeps longer track (3 coords from EONET) and backfills pressureHpa
    expect(merged.track?.coordinates).toHaveLength(3);
    expect(merged.props?.pressureHpa).toBe(965);
    expect(merged.alsoReportedBy).toEqual([{ source: 'eonet', sourceId: 'EONET_TC_88' }]);
  });

  it('merges GDACS and EONET reports of the same volcano', () => {
    const gdacsVolcano = makeEvent({
      source: 'gdacs',
      sourceId: 'VO-1000153',
      type: 'volcano',
      title: 'Eruption Mayon',
      severity: 2,
      geometry: { type: 'Point', coordinates: [123.685, 13.257] },
      startTime: new Date('2026-10-30T18:05:00Z'),
      updatedTime: new Date('2026-11-28T00:00:00Z'),
      props: { alertLevel: 'orange', country: 'Philippines', status: 'active' },
    });
    const eonetVolcano = makeEvent({
      source: 'eonet',
      sourceId: 'EONET_20799',
      type: 'volcano',
      title: 'Mayon Volcano, Philippines',
      severity: 1,
      geometry: { type: 'Point', coordinates: [123.686, 13.258] }, // <1 km away
      startTime: new Date('2026-09-15T00:00:00Z'),
      updatedTime: new Date('2026-11-25T00:00:00Z'),
      props: { status: 'active' },
    });

    const { events, mergedCount } = deduplicateEvents([gdacsVolcano, eonetVolcano]);
    expect(mergedCount).toBe(1);
    expect(events).toHaveLength(1);
    expect(events[0].source).toBe('gdacs');
    expect(events[0].alsoReportedBy).toEqual([{ source: 'eonet', sourceId: 'EONET_20799' }]);
  });

  it('never merges events of different types even at identical coordinates and times', () => {
    const eq = makeEvent({
      source: 'usgs',
      sourceId: 'us1',
      type: 'earthquake',
      geometry: { type: 'Point', coordinates: [123.685, 13.257] },
    });
    const vo = makeEvent({
      source: 'eonet',
      sourceId: 'EONET_VO',
      type: 'volcano',
      geometry: { type: 'Point', coordinates: [123.685, 13.257] },
    });
    expect(areCrossSourceDuplicates(eq, vo)).toBe(false);
  });
});
