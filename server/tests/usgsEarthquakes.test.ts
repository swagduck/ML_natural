import { describe, expect, it, vi } from 'vitest';
import {
  USGS_FEEDS,
  USGS_SOURCE,
  createUsgsEarthquakeAdapter,
  mapUsgsFeatureToEvent,
  normalizeEarthquakeSeverity,
  type UsgsFeatureCollection,
  type UsgsGeoJsonFeature,
} from '../src/adapters/usgsEarthquakes.js';

function makeUsgsFeature(overrides: Partial<UsgsGeoJsonFeature> = {}): UsgsGeoJsonFeature {
  return {
    type: 'Feature',
    id: 'us6000ueea',
    properties: {
      mag: 5.4,
      place: '284 km ESE of Attu Station, Alaska',
      time: 1796008691468,
      updated: 1796009607040,
      url: 'https://earthquake.usgs.gov/earthquakes/eventpage/us6000ueea',
      alert: null,
      status: 'reviewed',
      tsunami: 0,
      sig: 449,
      code: '6000ueea',
      type: 'earthquake',
      title: 'M 5.4 - 284 km ESE of Attu Station, Alaska',
    },
    geometry: {
      type: 'Point',
      coordinates: [176.7658, 51.5397, 19.348],
    },
    ...overrides,
  };
}

describe('normalizeEarthquakeSeverity', () => {
  it('maps magnitude bands into normalized 0-3 severity', () => {
    expect(normalizeEarthquakeSeverity(undefined)).toBe(0);
    expect(normalizeEarthquakeSeverity(-0.4)).toBe(0);
    expect(normalizeEarthquakeSeverity(2.49)).toBe(0);
    expect(normalizeEarthquakeSeverity(2.5)).toBe(1);
    expect(normalizeEarthquakeSeverity(4.49)).toBe(1);
    expect(normalizeEarthquakeSeverity(4.5)).toBe(2);
    expect(normalizeEarthquakeSeverity(5.99)).toBe(2);
    expect(normalizeEarthquakeSeverity(6.0)).toBe(3);
    expect(normalizeEarthquakeSeverity(8.2)).toBe(3);
  });

  it('escalates severity when USGS PAGER alert indicates higher impact', () => {
    expect(normalizeEarthquakeSeverity(2.0, 'yellow')).toBe(1);
    expect(normalizeEarthquakeSeverity(3.5, 'orange')).toBe(2);
    expect(normalizeEarthquakeSeverity(5.2, 'red')).toBe(3);
    expect(normalizeEarthquakeSeverity(6.5, 'green')).toBe(3);
  });
});

describe('mapUsgsFeatureToEvent', () => {
  it('maps a valid USGS GeoJSON earthquake feature into a normalized Event', () => {
    const feature = makeUsgsFeature();
    const event = mapUsgsFeatureToEvent(feature);

    expect(event).not.toBeNull();
    expect(event).toMatchObject({
      source: USGS_SOURCE,
      sourceId: 'us6000ueea',
      type: 'earthquake',
      title: 'M 5.4 - 284 km ESE of Attu Station, Alaska',
      severity: 2,
      magnitude: 5.4,
      geometry: {
        type: 'Point',
        coordinates: [176.7658, 51.5397],
      },
      startTime: new Date(1796008691468),
      updatedTime: new Date(1796009607040),
      url: 'https://earthquake.usgs.gov/earthquakes/eventpage/us6000ueea',
      props: {
        depthKm: 19.3,
        country: 'Alaska',
        status: 'reviewed',
      },
      raw: feature,
    });
    expect(event?.props?.description).toContain('Magnitude 5.4');
    expect(event?.props?.description).toContain('19.3 km');
  });

  it('omits magnitude and builds fallback title when mag and title are null', () => {
    const feature = makeUsgsFeature({
      id: 'nc12345',
      properties: {
        mag: null,
        place: '10 km N of Ridgecrest, CA',
        time: 1796000000000,
        updated: null,
        url: 'https://earthquake.usgs.gov/earthquakes/eventpage/nc12345',
        type: 'earthquake',
        title: null,
      },
    });

    const event = mapUsgsFeatureToEvent(feature);
    expect(event).not.toBeNull();
    expect(event?.magnitude).toBeUndefined();
    expect('magnitude' in (event ?? {})).toBe(false);
    expect(event?.severity).toBe(0);
    expect(event?.title).toBe('Earthquake - 10 km N of Ridgecrest, CA');
    expect(event?.updatedTime).toEqual(new Date(1796000000000));
  });

  it('skips non-earthquake seismic events such as quarry blasts', () => {
    const quarryBlast = makeUsgsFeature({
      properties: {
        ...makeUsgsFeature().properties,
        type: 'quarry blast',
      },
    });

    expect(mapUsgsFeatureToEvent(quarryBlast)).toBeNull();
  });

  it('skips malformed features with missing geometry, id, or invalid coordinates', () => {
    expect(mapUsgsFeatureToEvent(makeUsgsFeature({ geometry: null }))).toBeNull();
    expect(
      mapUsgsFeatureToEvent(
        makeUsgsFeature({
          id: '',
          properties: { ...makeUsgsFeature().properties, code: null },
        }),
      ),
    ).toBeNull();
    expect(
      mapUsgsFeatureToEvent(
        makeUsgsFeature({
          geometry: { type: 'Point', coordinates: [120, 95, 10] },
        }),
      ),
    ).toBeNull();
  });

  it('normalizes out-of-range longitudes into [-180, 180]', () => {
    const feature = makeUsgsFeature({
      geometry: { type: 'Point', coordinates: [181.5, -15.2, 10] },
    });

    const event = mapUsgsFeatureToEvent(feature);
    expect(event?.geometry.coordinates[0]).toBeCloseTo(-178.5, 6);
    expect(event?.geometry.coordinates[1]).toBe(-15.2);
  });
});

describe('createUsgsEarthquakeAdapter', () => {
  it('exposes the standard fetch() -> Event[] interface and parses a FeatureCollection', async () => {
    const collection: UsgsFeatureCollection = {
      type: 'FeatureCollection',
      features: [
        makeUsgsFeature({ id: 'eq1' }),
        makeUsgsFeature({
          id: 'qb1',
          properties: { ...makeUsgsFeature().properties, type: 'quarry blast' },
        }),
      ],
    };

    const fetchFn = vi.fn<typeof globalThis.fetch>().mockResolvedValue(
      new Response(JSON.stringify(collection), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );

    const adapter = createUsgsEarthquakeAdapter({
      feedUrl: USGS_FEEDS.allDay,
      fetchFn,
    });

    const events = await adapter.fetch();

    expect(adapter.source).toBe('usgs');
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(events).toHaveLength(1);
    expect(events[0].sourceId).toBe('eq1');
  });

  it('retries with backoff on transient network and 5xx errors', async () => {
    const collection: UsgsFeatureCollection = {
      type: 'FeatureCollection',
      features: [makeUsgsFeature({ id: 'eq-recovered' })],
    };

    const fetchFn = vi
      .fn<typeof globalThis.fetch>()
      .mockRejectedValueOnce(new TypeError('network reset'))
      .mockResolvedValueOnce(new Response('Service Unavailable', { status: 503 }))
      .mockResolvedValueOnce(
        new Response(JSON.stringify(collection), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      );

    const sleepFn = vi.fn<(ms: number) => Promise<void>>().mockResolvedValue();

    const adapter = createUsgsEarthquakeAdapter({
      fetchFn,
      sleepFn,
      maxRetries: 3,
      initialDelayMs: 100,
      backoffFactor: 2,
    });

    const events = await adapter.fetch();

    expect(events).toHaveLength(1);
    expect(events[0].sourceId).toBe('eq-recovered');
    expect(fetchFn).toHaveBeenCalledTimes(3);
    expect(sleepFn).toHaveBeenCalledTimes(2);
    expect(sleepFn.mock.calls[0][0]).toBeGreaterThanOrEqual(100);
    expect(sleepFn.mock.calls[1][0]).toBe(200);
  });

  it('does not retry on non-retryable 404 responses', async () => {
    const fetchFn = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValue(new Response('Not Found', { status: 404, statusText: 'Not Found' }));
    const sleepFn = vi.fn<(ms: number) => Promise<void>>().mockResolvedValue();

    const adapter = createUsgsEarthquakeAdapter({
      fetchFn,
      sleepFn,
      maxRetries: 3,
      initialDelayMs: 50,
    });

    await expect(adapter.fetch()).rejects.toThrow(/HTTP 404/);
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(sleepFn).not.toHaveBeenCalled();
  });
});
