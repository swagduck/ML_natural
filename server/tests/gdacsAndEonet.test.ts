import { describe, expect, it, vi } from 'vitest';
import {
  GDACS_SOURCE,
  createGdacsAdapter,
  extractGdacsCycloneTracks,
  mapGdacsAlertLevelToSeverity,
  mapGdacsFeatureToEvent,
  type GdacsFeatureCollection,
  type GdacsGeoJsonFeature,
} from '../src/adapters/gdacs.js';
import {
  EONET_SOURCE,
  createEonetAdapter,
  mapEonetEventToEvent,
  type EonetEventsResponse,
  type EonetRawEvent,
} from '../src/adapters/eonet.js';

describe('GDACS adapter', () => {
  it('maps GDACS green/orange/red alert levels to severity 1-3', () => {
    expect(mapGdacsAlertLevelToSeverity('Green')).toEqual({ severity: 1, alertLevel: 'green' });
    expect(mapGdacsAlertLevelToSeverity('Orange')).toEqual({ severity: 2, alertLevel: 'orange' });
    expect(mapGdacsAlertLevelToSeverity('Red')).toEqual({ severity: 3, alertLevel: 'red' });
  });

  it('maps EQ, TC, FL, VO, DR, and WF features with normalized props', () => {
    const eq: GdacsGeoJsonFeature = {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [-154.585, 57.44] },
      properties: {
        eventtype: 'EQ',
        eventid: 1580037,
        name: 'Earthquake in United States',
        htmldescription: 'Orange M 5.8 Earthquake in United States.',
        alertlevel: 'Orange',
        iscurrent: 'true',
        country: 'United States',
        fromdate: '2026-11-30T03:51:59',
        datemodified: '2026-11-30T03:56:49',
        severitydata: {
          severity: 5.8,
          severitytext: 'Magnitude 5.8M, Depth:27.8km',
          severityunit: 'M',
        },
        url: { report: 'https://www.gdacs.org/report.aspx?eventid=1580037&eventtype=EQ' },
      },
    };

    const mappedEq = mapGdacsFeatureToEvent(eq);
    expect(mappedEq).toMatchObject({
      source: GDACS_SOURCE,
      sourceId: 'EQ-1580037',
      type: 'earthquake',
      severity: 2,
      magnitude: 5.8,
      props: {
        alertLevel: 'orange',
        depthKm: 27.8,
        country: 'United States',
        status: 'active',
      },
    });
    expect(mappedEq?.startTime.toISOString()).toBe('2026-11-30T03:51:59.000Z');

    const tc: GdacsGeoJsonFeature = {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [135.2, 18.4] },
      properties: {
        eventtype: 'TC',
        eventid: 1001346,
        name: 'Tropical Cyclone MURASU-26',
        htmldescription: 'Red Tropical Cyclone MURASU-26 affecting 1.5 million people.',
        alertlevel: 'Red',
        iscurrent: 'true',
        country: 'India',
        fromdate: '2026-11-28T06:00:00',
        datemodified: '2026-11-30T00:00:00',
        pressure: 952,
        severitydata: {
          severity: 185.2,
          severitytext: 'Hurricane/Typhoon (maximum wind speed of 185 km/h)',
          severityunit: 'km/h',
        },
      },
    };

    const mappedTc = mapGdacsFeatureToEvent(tc);
    expect(mappedTc).toMatchObject({
      source: GDACS_SOURCE,
      sourceId: 'TC-1001346',
      type: 'cyclone',
      severity: 3,
      props: {
        alertLevel: 'red',
        windKnots: 100,
        category: 'Category 3',
        pressureHpa: 952,
        country: 'India',
        populationExposed: 1_500_000,
        status: 'active',
      },
    });

    const wf: GdacsGeoJsonFeature = {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [122.23, -19.13] },
      properties: {
        eventtype: 'WF',
        eventid: 1033859,
        name: 'Forest fires in Australia',
        alertlevel: 'Green',
        iscurrent: 'true',
        country: 'Australia',
        fromdate: '2026-11-14T00:00:00',
        datemodified: '2026-11-29T20:43:56',
        severitydata: { severity: 84129, severityunit: 'ha', severitytext: '84129 ha' },
      },
    };
    expect(mapGdacsFeatureToEvent(wf)?.props?.areaKm2).toBe(841.29);

    const dr: GdacsGeoJsonFeature = {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [48.95, -16.16] },
      properties: {
        eventtype: 'DR',
        eventid: 1018431,
        name: 'Drought in Madagascar',
        alertlevel: 'Green',
        iscurrent: 'false',
        country: 'Madagascar',
        fromdate: '2026-09-01T00:00:00',
        datemodified: '2026-11-29T05:57:17',
        severitydata: { severity: 64447, severityunit: 'km2' },
      },
    };
    expect(mapGdacsFeatureToEvent(dr)).toMatchObject({
      type: 'drought',
      severity: 1,
      props: { areaKm2: 64447, status: 'ended', country: 'Madagascar' },
    });

    const fl: GdacsGeoJsonFeature = {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [-43.82, -19.88] },
      properties: {
        eventtype: 'FL',
        eventid: 1104216,
        name: 'Flood in Brazil',
        alertlevel: 'Orange',
        iscurrent: 'true',
        country: 'Brazil',
        fromdate: '2026-11-25T00:00:00',
      },
    };
    expect(mapGdacsFeatureToEvent(fl)).toMatchObject({ type: 'flood', severity: 2 });

    const vo: GdacsGeoJsonFeature = {
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [123.685, 13.257] },
      properties: {
        eventtype: 'VO',
        eventid: 1000153,
        name: 'Eruption Mayon',
        alertlevel: 'Green',
        iscurrent: 'true',
        country: 'Philippines',
        fromdate: '2026-11-20T00:00:00',
      },
    };
    expect(mapGdacsFeatureToEvent(vo)).toMatchObject({ type: 'volcano', severity: 1 });
  });

  it('extracts past track, forecastTrack, and timeline from GDACS TC geometry', () => {
    const geomCollection: GdacsFeatureCollection = {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [130.0, 14.0],
              [131.5, 15.2],
            ],
          },
          properties: { Class: 'Line_Line_0', forecast: false, polygonlabel: 'TS' },
        },
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [131.5, 15.2],
              [133.0, 16.5],
            ],
          },
          properties: { Class: 'Line_Line_1', forecast: false, polygonlabel: 'HU' },
        },
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [133.0, 16.5],
              [135.0, 18.0],
            ],
          },
          properties: { Class: 'Line_Line_2', forecast: true, polygonlabel: 'HU' },
        },
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [135.0, 18.0],
              [137.0, 19.5],
            ],
          },
          properties: { Class: 'Line_Line_3', forecast: true, polygonlabel: 'CAT2' },
        },
      ],
    };

    const extracted = extractGdacsCycloneTracks(geomCollection);
    expect(extracted.track).toEqual({
      type: 'LineString',
      coordinates: [
        [130.0, 14.0],
        [131.5, 15.2],
        [133.0, 16.5],
      ],
    });
    expect(extracted.forecastTrack).toEqual({
      type: 'LineString',
      coordinates: [
        [133.0, 16.5],
        [135.0, 18.0],
        [137.0, 19.5],
      ],
    });
    expect(extracted.timeline?.some((p) => !p.forecast)).toBe(true);
    expect(extracted.timeline?.some((p) => p.forecast)).toBe(true);
  });

  it('retries transient errors and handles 204 empty responses cleanly', async () => {
    const fetchFn = vi
      .fn<typeof globalThis.fetch>()
      .mockRejectedValueOnce(new TypeError('socket hang up'))
      .mockResolvedValueOnce(new Response(null, { status: 204 }));
    const sleepFn = vi.fn<(ms: number) => Promise<void>>().mockResolvedValue();

    const adapter = createGdacsAdapter({
      eventCodes: ['VO'],
      includeCycloneTracks: false,
      fetchFn,
      sleepFn,
      initialDelayMs: 50,
    });

    const events = await adapter.fetch();
    expect(events).toEqual([]);
    expect(fetchFn).toHaveBeenCalledTimes(2);
    expect(sleepFn).toHaveBeenCalledTimes(1);
  });
});

describe('NASA EONET v3 adapter', () => {
  it('skips closed events and unsupported categories', () => {
    const closedWildfire: EonetRawEvent = {
      id: 'EONET_CLOSED',
      title: 'Old Wildfire',
      closed: '2026-11-20T00:00:00Z',
      categories: [{ id: 'wildfires', title: 'Wildfires' }],
      geometry: [{ date: '2026-11-18T00:00:00Z', type: 'Point', coordinates: [-120, 38] }],
    };
    expect(mapEonetEventToEvent(closedWildfire)).toBeNull();

    const closedStatus: EonetRawEvent = {
      id: 'EONET_CLOSED_STATUS',
      title: 'Closed by status',
      closed: null,
      status: 'closed',
      categories: [{ id: 'volcanoes', title: 'Volcanoes' }],
      geometry: [{ date: '2026-11-18T00:00:00Z', type: 'Point', coordinates: [120, 10] }],
    };
    expect(mapEonetEventToEvent(closedStatus)).toBeNull();

    const unsupportedFlood: EonetRawEvent = {
      id: 'EONET_FLOOD',
      title: 'Flood',
      closed: null,
      categories: [{ id: 'floods', title: 'Floods' }],
      geometry: [{ date: '2026-11-25T00:00:00Z', type: 'Point', coordinates: [10, 10] }],
    };
    expect(mapEonetEventToEvent(unsupportedFlood)).toBeNull();
  });

  it('maps open tropical storms (with track), wildfires, volcanoes, sea/lake ice polygons, landslides, and dust/haze', () => {
    const cyclone: EonetRawEvent = {
      id: 'EONET_TC_1',
      title: 'Tropical Cyclone Akvan',
      closed: null,
      categories: [{ id: 'severeStorms', title: 'Severe Storms' }],
      sources: [{ id: 'JTWC', url: 'https://www.metoc.navy.mil/jtwc/' }],
      geometry: [
        { magnitudeValue: 40, magnitudeUnit: 'kts', date: '2026-11-28T00:00:00Z', type: 'Point', coordinates: [86.8, 11.4] },
        { magnitudeValue: 75, magnitudeUnit: 'kts', date: '2026-11-29T00:00:00Z', type: 'Point', coordinates: [87.3, 13.1] },
      ],
    };

    const mappedCyclone = mapEonetEventToEvent(cyclone);
    expect(mappedCyclone).toMatchObject({
      source: EONET_SOURCE,
      sourceId: 'EONET_TC_1',
      type: 'cyclone',
      severity: 2,
      geometry: { type: 'Point', coordinates: [87.3, 13.1] },
      track: {
        type: 'LineString',
        coordinates: [
          [86.8, 11.4],
          [87.3, 13.1],
        ],
      },
      props: {
        windKnots: 75,
        category: 'Category 1',
        status: 'active',
      },
    });
    expect(mappedCyclone?.props?.timeline).toHaveLength(2);

    const icePolygon: EonetRawEvent = {
      id: 'EONET_ICE_1',
      title: 'Iceberg A-81, Southern Ocean',
      closed: null,
      categories: [{ id: 'seaLakeIce', title: 'Sea and Lake Ice' }],
      geometry: [
        {
          magnitudeValue: 100,
          magnitudeUnit: 'NM^2',
          date: '2026-11-25T00:00:00Z',
          type: 'Polygon',
          coordinates: [
            [
              [-40, -60],
              [-38, -60],
              [-38, -62],
              [-40, -62],
            ],
          ],
        },
      ],
    };
    const mappedIce = mapEonetEventToEvent(icePolygon);
    expect(mappedIce).toMatchObject({
      type: 'sea_lake_ice',
      geometry: { type: 'Point', coordinates: [-39, -61] },
      props: { country: 'Southern Ocean', status: 'active' },
    });
    expect(mappedIce?.props?.areaKm2).toBeCloseTo(342.99, 1);

    const wildfire: EonetRawEvent = {
      id: 'EONET_WF_1',
      title: 'Wildfire Little Ridge, Virginia',
      description: '12 Miles SW from Monterey, VA',
      closed: null,
      categories: [{ id: 'wildfires', title: 'Wildfires' }],
      geometry: [
        { magnitudeValue: 15000, magnitudeUnit: 'acres', date: '2026-11-28T00:00:00Z', type: 'Point', coordinates: [-79.79, 38.31] },
      ],
    };
    const mappedWf = mapEonetEventToEvent(wildfire);
    expect(mappedWf?.type).toBe('wildfire');
    expect(mappedWf?.severity).toBe(2);
    expect(mappedWf?.props?.areaKm2).toBeCloseTo(60.7, 1);

    const dust: EonetRawEvent = {
      id: 'EONET_DUST_1',
      title: 'Saharan Dust Plume',
      closed: null,
      categories: [{ id: 'dustHaze', title: 'Dust and Haze' }],
      geometry: [{ date: '2026-11-29T00:00:00Z', type: 'Point', coordinates: [-16, 18] }],
    };
    expect(mapEonetEventToEvent(dust)?.type).toBe('dust_haze');

    const landslide: EonetRawEvent = {
      id: 'EONET_LS_1',
      title: 'Landslide in Cusco, Peru',
      closed: null,
      categories: [{ id: 'landslides', title: 'Landslides' }],
      geometry: [{ date: '2026-11-29T00:00:00Z', type: 'Point', coordinates: [-71.97, -13.53] }],
    };
    expect(mapEonetEventToEvent(landslide)?.type).toBe('landslide');
  });

  it('fetches via retry/backoff and combines recent categories + volcanoes', async () => {
    const respRecent: EonetEventsResponse = {
      events: [
        {
          id: 'EONET_WF_9',
          title: 'Active Fire',
          closed: null,
          categories: [{ id: 'wildfires' }],
          geometry: [{ date: '2026-11-29T00:00:00Z', type: 'Point', coordinates: [-120, 39] }],
        },
      ],
    };
    const respVolcano: EonetEventsResponse = {
      events: [
        {
          id: 'EONET_VO_9',
          title: 'Mount Etna, Italy',
          closed: null,
          categories: [{ id: 'volcanoes' }],
          geometry: [{ date: '2026-11-20T00:00:00Z', type: 'Point', coordinates: [15.0, 37.75] }],
        },
      ],
    };

    const fetchFn = vi.fn<typeof globalThis.fetch>().mockImplementation(async (url) => {
      const u = String(url);
      if (u.includes('category=volcanoes')) {
        return new Response(JSON.stringify(respVolcano), { status: 200 });
      }
      return new Response(JSON.stringify(respRecent), { status: 200 });
    });

    const adapter = createEonetAdapter({ fetchFn, initialDelayMs: 10 });
    const events = await adapter.fetch();

    expect(events).toHaveLength(2);
    expect(events.map((e) => e.sourceId).sort()).toEqual(['EONET_VO_9', 'EONET_WF_9']);
  });
});
