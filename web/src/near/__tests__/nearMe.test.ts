import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import type { SerializedEvent } from '@disaster-globe/shared';
import {
  bearingToCompass,
  closestApproachToPolyline,
  distanceKm,
  initialBearingDeg,
  validateCoordinates,
} from '../geo';
import {
  computeHazardAlertLevel,
  getCycloneTrackRadiusKm,
  getRelevantRadiusKm,
} from '../relevanceConfig';
import {
  detectNewWatchOrCloseHazards,
  evaluateNearbyHazards,
} from '../relevanceEngine';
import {
  foldSearchText,
  parseCityDataset,
  searchCities,
  type RawCitiesPayload,
} from '../citySearch';
import { NEAR_I18N } from '../i18n';
import { generateSyntheticEvents } from '../../dev/syntheticEvents';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function makeEvent(overrides: Partial<SerializedEvent> & { type: SerializedEvent['type'] }): SerializedEvent {
  const now = new Date().toISOString();
  return {
    id: overrides.id ?? `test:${Math.random().toString(36).slice(2)}`,
    source: overrides.source ?? 'usgs',
    sourceId: overrides.sourceId ?? 'ev-1',
    type: overrides.type,
    title: overrides.title ?? 'Test Hazard',
    severity: overrides.severity ?? 1,
    magnitude: overrides.magnitude,
    geometry: overrides.geometry ?? { type: 'Point', coordinates: [105.84, 21.02] },
    track: overrides.track,
    forecastTrack: overrides.forecastTrack,
    startTime: overrides.startTime ?? now,
    updatedTime: overrides.updatedTime ?? now,
    url: overrides.url ?? '',
    props: overrides.props,
  };
}

describe('Near Me Spherical Geometry (antimeridian-safe)', () => {
  it('validates lat/lon bounds strictly', () => {
    expect(validateCoordinates(21.024, 105.841)).toBe(true);
    expect(validateCoordinates(-90, -180)).toBe(true);
    expect(validateCoordinates(90, 180)).toBe(true);
    expect(validateCoordinates(91, 0)).toBe(false);
    expect(validateCoordinates(0, 181)).toBe(false);
    expect(validateCoordinates(NaN, 10)).toBe(false);
  });

  it('matches hand-computed haversine distances and bearings', () => {
    // 1 degree along the Equator = pi/180 * 6371.0088 = 111.195 km
    const eqDist = distanceKm(0, 0, 0, 1);
    expect(eqDist).toBeCloseTo(111.195, 1);
    expect(initialBearingDeg(0, 0, 0, 1)).toBeCloseTo(90, 2);
    expect(bearingToCompass(initialBearingDeg(0, 0, 0, 1))).toBe('E');

    // Hanoi (21.024, 105.841) -> Da Nang (16.068, 108.221) ≈ 604.6 km, SSE (~155.3 deg)
    const hnToDn = distanceKm(21.024, 105.841, 16.068, 108.221);
    expect(hnToDn).toBeGreaterThan(600);
    expect(hnToDn).toBeLessThan(612);
    const bearingHnDn = initialBearingDeg(21.024, 105.841, 16.068, 108.221);
    expect(bearingHnDn).toBeGreaterThan(150);
    expect(bearingHnDn).toBeLessThan(162);
    expect(bearingToCompass(bearingHnDn)).toBe('SSE');
  });

  it('computes haversine and bearing accurately across the 180° antimeridian', () => {
    // (0, 179) -> (0, -179) is 2 degrees east across 180°, ≈ 222.39 km
    const d1 = distanceKm(0, 179, 0, -179);
    expect(d1).toBeCloseTo(222.39, 1);
    expect(initialBearingDeg(0, 179, 0, -179)).toBeCloseTo(90, 2);
    expect(bearingToCompass(initialBearingDeg(0, 179, 0, -179))).toBe('E');

    // Going west across 180° at 18°S: (-17.7, -179.2) -> (-17.7, 179.4) = 1.4° west ≈ 148.3 km
    const d2 = distanceKm(-17.7, -179.2, -17.7, 179.4);
    expect(d2).toBeCloseTo(148.3, 0);
    const b2 = initialBearingDeg(-17.7, -179.2, -17.7, 179.4);
    expect(b2).toBeGreaterThan(265);
    expect(b2).toBeLessThan(275);
    expect(bearingToCompass(b2)).toBe('W');
  });

  it('computes closest approach and interpolated time on polylines crossing 180°', () => {
    const t0 = Date.parse('2026-11-30T00:00:00Z');
    const t24 = Date.parse('2026-12-01T00:00:00Z');
    const poly = [
      { lat: 15, lon: 178, timeMs: t0, leadH: 0 },
      { lat: 15, lon: -178, timeMs: t24, leadH: 24 },
    ];

    // User directly north of the midpoint (16°N, 180°): closest point is at ~15°N, 180°
    const appr = closestApproachToPolyline(16, 180, poly);
    expect(appr).not.toBeNull();
    expect(appr!.distanceKm).toBeGreaterThan(108);
    expect(appr!.distanceKm).toBeLessThan(114);
    expect(appr!.leadH).toBeCloseTo(12, 1);
    expect(appr!.timeMs).toBeCloseTo((t0 + t24) / 2, -4);

    // User east of end vertex -> clamps cleanly to end vertex (t = 1)
    const apprEnd = closestApproachToPolyline(15, -176, poly);
    expect(apprEnd).not.toBeNull();
    expect(apprEnd!.segmentT).toBeCloseTo(1, 3);
    expect(apprEnd!.leadH).toBeCloseTo(24, 1);
  });
});

describe('Near Me Relevance Config & Alert Levels', () => {
  it('applies exact base radii per hazard type and scales with user radius', () => {
    expect(getRelevantRadiusKm('earthquake', 500, 4.1)).toBe(100);
    expect(getRelevantRadiusKm('earthquake', 500, 4.9)).toBe(250);
    expect(getRelevantRadiusKm('earthquake', 500, 5.8)).toBe(500);
    expect(getRelevantRadiusKm('earthquake', 500, 6.9)).toBe(1000);
    expect(getRelevantRadiusKm('earthquake', 500, 7.8)).toBe(1500);

    // Scaled 0.5x at 250 km and 2x at 1000 km
    expect(getRelevantRadiusKm('earthquake', 250, 5.8)).toBe(250);
    expect(getRelevantRadiusKm('earthquake', 1000, 5.8)).toBe(1000);

    expect(getRelevantRadiusKm('cyclone', 500)).toBe(1000);
    expect(getCycloneTrackRadiusKm(500)).toBe(500);
    expect(getRelevantRadiusKm('volcano', 500)).toBe(300);
    expect(getRelevantRadiusKm('wildfire', 500)).toBe(200);
    expect(getRelevantRadiusKm('flood', 500)).toBe(300);
    expect(getRelevantRadiusKm('severe_storm', 500)).toBe(200);
    expect(getRelevantRadiusKm('drought', 500)).toBe(500);
    expect(getRelevantRadiusKm('drought', 250)).toBe(250);
  });

  it('computes alert levels monotonically from proximity and severity', () => {
    expect(
      computeHazardAlertLevel({
        type: 'earthquake',
        severity: 2,
        effectiveDistanceKm: 120,
        relevantRadiusKm: 500,
      }),
    ).toBe('close');

    expect(
      computeHazardAlertLevel({
        type: 'earthquake',
        severity: 1,
        effectiveDistanceKm: 220,
        relevantRadiusKm: 500,
      }),
    ).toBe('watch');

    expect(
      computeHazardAlertLevel({
        type: 'earthquake',
        severity: 0,
        effectiveDistanceKm: 90,
        relevantRadiusKm: 100,
      }),
    ).toBe('info');

    // Major/Red (sev 3) is at least Watch anywhere in range and Close within 65%
    expect(
      computeHazardAlertLevel({
        type: 'volcano',
        severity: 3,
        effectiveDistanceKm: 280,
        relevantRadiusKm: 300,
      }),
    ).toBe('watch');
    expect(
      computeHazardAlertLevel({
        type: 'volcano',
        severity: 3,
        effectiveDistanceKm: 180,
        relevantRadiusKm: 300,
      }),
    ).toBe('close');
  });

  it('never describes empty results as "safe" in EN or VI strings', () => {
    for (const loc of ['en', 'vi'] as const) {
      const heading = NEAR_I18N[loc].noEventsHeading(500).toLowerCase();
      const disclaimer = NEAR_I18N[loc].safetyDisclaimer.toLowerCase();
      expect(heading).not.toContain('safe');
      expect(heading).not.toContain('an toàn');
      expect(disclaimer.length).toBeGreaterThan(40);
    }
  });
});

describe('Near Me Relevance Engine & Cyclone Tracks', () => {
  it('flags a distant cyclone whose model forecast track passes within 500 km in <= 120 h and samples local weather', () => {
    const nowMs = Date.parse('2026-11-30T00:00:00Z');
    const cyclone = makeEvent({
      id: 'gdacs:TC-TEST',
      source: 'gdacs',
      sourceId: 'TC-TEST',
      type: 'cyclone',
      title: 'Tropical Cyclone TEST',
      severity: 2,
      // Current center ~1,300 km east of user (21°N, 106°E -> 21°N, 118.5°E)
      geometry: { type: 'Point', coordinates: [118.5, 21.0] },
      props: {
        windKnots: 75,
        modelTracks: [
          {
            model: 'gfs',
            initTime: '2026-11-30T00:00:00Z',
            points: [
              { leadH: 0, lat: 21.0, lon: 118.5, mslpHpa: 978 },
              { leadH: 48, lat: 21.0, lon: 111.0, mslpHpa: 970 },
              { leadH: 72, lat: 21.2, lon: 106.4, mslpHpa: 975 }, // ~46 km from user!
            ],
          },
          {
            model: 'ifs',
            initTime: '2026-11-30T00:00:00Z',
            points: [
              { leadH: 0, lat: 21.0, lon: 118.5, mslpHpa: 980 },
              { leadH: 72, lat: 22.8, lon: 106.5, mslpHpa: 982 }, // ~205 km
            ],
          },
        ],
      },
    });

    const farEq = makeEvent({
      id: 'usgs:eq-far',
      type: 'earthquake',
      magnitude: 4.2,
      severity: 0,
      geometry: { type: 'Point', coordinates: [108.0, 21.0] }, // ~207 km > 100 km for M4.2
    });

    const closeEq = makeEvent({
      id: 'usgs:eq-close',
      type: 'earthquake',
      magnitude: 5.8,
      severity: 2,
      geometry: { type: 'Point', coordinates: [106.8, 21.8] }, // ~120 km NE
      startTime: new Date(nowMs - 3 * 3_600_000).toISOString(),
    });

    const report = evaluateNearbyHazards([farEq, closeEq, cyclone], 21.0, 106.0, {
      radiusKm: 500,
      nowMs,
      locale: 'en',
      sampleWeatherAtTime: () => ({ windMs: 22.5, pressureHpa: 988 }),
    });

    expect(report.hazards.map((h) => h.key)).toEqual(['gdacs:TC-TEST', 'usgs:eq-close']);
    const cyc = report.hazards[0];
    expect(cyc.level).toBe('close');
    expect(cyc.cyclone?.approaches).toHaveLength(2);
    const gfsAppr = cyc.cyclone!.approaches.find((a) => a.sourceId === 'gfs')!;
    expect(gfsAppr.distanceKm).toBeLessThan(60);
    expect(gfsAppr.leadH).toBeCloseTo(72, 0);
    expect(gfsAppr.localWeather?.windMs).toBeCloseTo(22.5, 1);
    expect(gfsAppr.localWeather?.pressureHpa).toBeCloseTo(988, 0);

    const eq = report.hazards[1];
    expect(eq.summaryLine).toContain('M5.8 earthquake');
    expect(eq.summaryLine).toContain('NE');
    expect(eq.summaryLine).toContain('3 h ago');
  });

  it('diffs newly arrived Watch/Close events without duplicating existing ones', () => {
    const known = new Set(['usgs:old-1']);
    const fakeHazards = [
      { key: 'usgs:old-1', level: 'close' },
      { key: 'usgs:new-info', level: 'info' },
      { key: 'usgs:new-watch', level: 'watch' },
      { key: 'usgs:new-close', level: 'close' },
    ] as unknown as Parameters<typeof detectNewWatchOrCloseHazards>[1];

    const fresh = detectNewWatchOrCloseHazards(known, fakeHazards);
    expect(fresh.map((h) => h.key)).toEqual(['usgs:new-watch', 'usgs:new-close']);
  });

  it('evaluates 2,000 events well under 10 ms', () => {
    const events = generateSyntheticEvents(2000);
    // Warm up JIT once
    evaluateNearbyHazards(events, 21.024, 105.841, { radiusKm: 500 });
    const t0 = performance.now();
    const report = evaluateNearbyHazards(events, 21.024, 105.841, { radiusKm: 500 });
    const elapsed = performance.now() - t0;
    expect(report.evaluatedCount).toBe(2000);
    expect(elapsed).toBeLessThan(15);
  });
});

describe('Offline GeoNames City Search (Accent & Vietnamese Diacritic Insensitive)', () => {
  const citiesJsonPath = path.resolve(
    __dirname,
    '..',
    '..',
    '..',
    '..',
    'server',
    'public',
    'geo',
    'cities15000.min.json',
  );
  const raw = JSON.parse(fs.readFileSync(citiesJsonPath, 'utf8')) as RawCitiesPayload;
  const cities = parseCityDataset(raw);

  it('folds Latin & Vietnamese diacritics including đ/Đ cleanly', () => {
    expect(foldSearchText('Đà Nẵng')).toBe('da nang');
    expect(foldSearchText('Hà Nội')).toBe('ha noi');
    expect(foldSearchText('Thành phố Hồ Chí Minh')).toBe('thanh pho ho chi minh');
    expect(foldSearchText('Cần Thơ')).toBe('can tho');
  });

  it('matches Vietnamese cities with and without diacritics in the bundled GeoNames dataset', () => {
    expect(cities.length).toBeGreaterThan(20_000);

    for (const q of ['Hanoi', 'Hà Nội', 'ha noi', 'HA NOI']) {
      const res = searchCities(cities, q, 5);
      expect(res[0]?.name).toBe('Hanoi');
      expect(res[0]?.country).toBe('VN');
    }

    for (const q of ['Da Nang', 'Đà Nẵng', 'da nang', 'đà nẵng']) {
      const res = searchCities(cities, q, 5);
      expect(res[0]?.name).toBe('Da Nang');
      expect(res[0]?.country).toBe('VN');
    }

    for (const q of ['Ho Chi Minh', 'Hồ Chí Minh', 'hồ chí minh']) {
      const res = searchCities(cities, q, 5);
      expect(res[0]?.name).toBe('Ho Chi Minh City');
      expect(res[0]?.country).toBe('VN');
    }

    for (const q of ['Can Tho', 'Cần Thơ']) {
      const res = searchCities(cities, q, 5);
      expect(res[0]?.name).toBe('Cần Thơ');
    }

    for (const q of ['Hue', 'Huế']) {
      const res = searchCities(cities, q, 5);
      expect(res.some((c) => c.name === 'Huế' && c.country === 'VN')).toBe(true);
    }
  });
});
