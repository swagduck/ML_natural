import type {
  AlertLevel,
  CycloneTimelinePoint,
  EventSeverity,
  EventStats,
  EventType,
  SerializedEvent,
} from '@disaster-globe/shared';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface RegionCenter {
  lat: number;
  lng: number;
  spreadLat: number;
  spreadLng: number;
  country: string;
}

const REGIONS_BY_TYPE: Record<string, RegionCenter[]> = {
  earthquake: [
    { lat: 36, lng: 141, spreadLat: 10, spreadLng: 8, country: 'Japan' },
    { lat: 54, lng: -162, spreadLat: 8, spreadLng: 18, country: 'Alaska' },
    { lat: 37, lng: -121, spreadLat: 7, spreadLng: 6, country: 'California' },
    { lat: -18, lng: -176, spreadLat: 12, spreadLng: 8, country: 'Tonga' },
    { lat: -22, lng: -70, spreadLat: 16, spreadLng: 4, country: 'Chile' },
    { lat: -4, lng: 124, spreadLat: 10, spreadLng: 16, country: 'Indonesia' },
    { lat: 38, lng: 27, spreadLat: 6, spreadLng: 10, country: 'Greece / Turkey' },
  ],
  cyclone: [
    { lat: 18, lng: 134, spreadLat: 7, spreadLng: 14, country: 'Philippine Sea' },
    { lat: 21, lng: -68, spreadLat: 7, spreadLng: 14, country: 'Atlantic Basin' },
    { lat: 15, lng: 86, spreadLat: 5, spreadLng: 8, country: 'Bay of Bengal' },
    { lat: -16, lng: 168, spreadLat: 6, spreadLng: 14, country: 'South Pacific' },
    { lat: -17, lng: 64, spreadLat: 6, spreadLng: 14, country: 'South Indian Ocean' },
  ],
  volcano: [
    { lat: -7, lng: 112, spreadLat: 6, spreadLng: 12, country: 'Indonesia' },
    { lat: 14, lng: 122, spreadLat: 5, spreadLng: 4, country: 'Philippines' },
    { lat: 19, lng: -155, spreadLat: 2, spreadLng: 2, country: 'Hawaii' },
    { lat: -38, lng: -72, spreadLat: 12, spreadLng: 3, country: 'Chile' },
    { lat: 37.7, lng: 15.0, spreadLat: 2, spreadLng: 2, country: 'Italy' },
    { lat: 55, lng: 160, spreadLat: 6, spreadLng: 4, country: 'Kamchatka' },
  ],
  wildfire: [
    { lat: -23, lng: 132, spreadLat: 12, spreadLng: 16, country: 'Australia' },
    { lat: 40, lng: -120, spreadLat: 10, spreadLng: 10, country: 'United States' },
    { lat: 54, lng: -112, spreadLat: 7, spreadLng: 16, country: 'Canada' },
    { lat: -12, lng: -54, spreadLat: 9, spreadLng: 12, country: 'Brazil' },
    { lat: 40, lng: -4, spreadLat: 5, spreadLng: 9, country: 'Spain / Portugal' },
  ],
  flood: [
    { lat: 24, lng: 90, spreadLat: 6, spreadLng: 8, country: 'Bangladesh' },
    { lat: -18, lng: -46, spreadLat: 8, spreadLng: 8, country: 'Brazil' },
    { lat: 31, lng: 112, spreadLat: 7, spreadLng: 10, country: 'China' },
    { lat: 48, lng: 10, spreadLat: 5, spreadLng: 9, country: 'Central Europe' },
  ],
  drought: [
    { lat: 5, lng: 42, spreadLat: 9, spreadLng: 9, country: 'Horn of Africa' },
    { lat: -19, lng: 46, spreadLat: 6, spreadLng: 4, country: 'Madagascar' },
    { lat: 33, lng: -108, spreadLat: 6, spreadLng: 10, country: 'SW United States' },
    { lat: -28, lng: 24, spreadLat: 7, spreadLng: 8, country: 'Southern Africa' },
  ],
  severe_storm: [
    { lat: 36, lng: -96, spreadLat: 8, spreadLng: 12, country: 'United States' },
    { lat: -32, lng: -60, spreadLat: 6, spreadLng: 8, country: 'Argentina' },
    { lat: 50, lng: 4, spreadLat: 6, spreadLng: 10, country: 'Western Europe' },
  ],
  dust_haze: [
    { lat: 20, lng: -10, spreadLat: 8, spreadLng: 16, country: 'Sahara / Sahel' },
    { lat: 40, lng: 102, spreadLat: 6, spreadLng: 14, country: 'Gobi Region' },
    { lat: 25, lng: 48, spreadLat: 6, spreadLng: 10, country: 'Arabian Peninsula' },
  ],
  landslide: [
    { lat: 28, lng: 85, spreadLat: 4, spreadLng: 8, country: 'Nepal / Himalayas' },
    { lat: -13, lng: -73, spreadLat: 8, spreadLng: 4, country: 'Peru' },
    { lat: 35, lng: 137, spreadLat: 4, spreadLng: 4, country: 'Japan' },
  ],
  sea_lake_ice: [
    { lat: -63, lng: -45, spreadLat: 6, spreadLng: 30, country: 'Southern Ocean' },
    { lat: 73, lng: -35, spreadLat: 5, spreadLng: 28, country: 'Greenland Sea' },
    { lat: -67, lng: 120, spreadLat: 5, spreadLng: 35, country: 'Antarctic Coast' },
  ],
};

const WEIGHTED_TYPES: Array<{ type: EventType; weight: number }> = [
  { type: 'earthquake', weight: 0.48 },
  { type: 'wildfire', weight: 0.16 },
  { type: 'flood', weight: 0.08 },
  { type: 'volcano', weight: 0.07 },
  { type: 'cyclone', weight: 0.04 },
  { type: 'drought', weight: 0.04 },
  { type: 'severe_storm', weight: 0.04 },
  { type: 'dust_haze', weight: 0.03 },
  { type: 'landslide', weight: 0.03 },
  { type: 'sea_lake_ice', weight: 0.03 },
];

const ALERT_BY_SEVERITY: Record<EventSeverity, AlertLevel> = {
  0: 'green',
  1: 'green',
  2: 'orange',
  3: 'red',
};

function wrapLng(lng: number): number {
  const w = ((((lng + 180) % 360) + 360) % 360) - 180;
  return w === -180 && lng > 0 ? 180 : w;
}

function clampLat(lat: number): number {
  return Math.max(-82, Math.min(82, lat));
}

function classifyCat(windKt: number): string {
  if (windKt < 34) return 'Tropical Depression';
  if (windKt < 64) return 'Tropical Storm';
  if (windKt < 83) return 'Category 1';
  if (windKt < 96) return 'Category 2';
  if (windKt < 113) return 'Category 3';
  if (windKt < 137) return 'Category 4';
  return 'Category 5';
}

function pickType(rng: () => number, index: number): EventType {
  // Guarantee every single disaster type appears in the first 10 synthetic events
  if (index < WEIGHTED_TYPES.length) {
    return WEIGHTED_TYPES[index].type;
  }
  const r = rng();
  let acc = 0;
  for (const item of WEIGHTED_TYPES) {
    acc += item.weight;
    if (r <= acc) {
      return item.type;
    }
  }
  return 'earthquake';
}

/**
 * Generates deterministic synthetic global hazard events across all disaster types
 * (including northern & southern hemisphere cyclones with past + forecast tracks)
 * for benchmarking 1,000 and 2,000 simultaneous GPU-animated events.
 */
export function generateSyntheticEvents(count: number, seed = 20261130): SerializedEvent[] {
  const rng = mulberry32(seed);
  const now = Date.now();
  const events: SerializedEvent[] = [];

  for (let i = 0; i < count; i++) {
    const type = pickType(rng, i);
    const regions = REGIONS_BY_TYPE[type] ?? REGIONS_BY_TYPE.earthquake;
    const region = regions[Math.floor(rng() * regions.length)];

    const lat = clampLat(region.lat + (rng() - 0.5) * 2 * region.spreadLat);
    const lng = wrapLng(region.lng + (rng() - 0.5) * 2 * region.spreadLng);

    const sevRoll = rng();
    const severity: EventSeverity =
      sevRoll > 0.94 ? 3 : sevRoll > 0.78 ? 2 : sevRoll > 0.38 ? 1 : 0;

    // Make ~15% of earthquakes within the last hour to showcase the recent ground-shake pulse
    const ageMs =
      type === 'earthquake' && rng() < 0.18
        ? Math.floor(rng() * 55 * 60 * 1000)
        : Math.floor(rng() * 6 * 24 * 60 * 60 * 1000);
    const startTime = new Date(now - ageMs).toISOString();
    const updatedTime = new Date(now - Math.floor(ageMs * 0.4)).toISOString();

    const id = `synth-${type}-${i + 1}`;
    const source =
      type === 'earthquake'
        ? 'usgs'
        : type === 'cyclone' || type === 'flood' || type === 'drought'
          ? 'gdacs'
          : 'eonet';

    const base: SerializedEvent = {
      id,
      source,
      sourceId: `SYNTH_${i + 1}`,
      type,
      title: `Synthetic ${type.replace('_', ' ')} #${i + 1} — ${region.country}`,
      severity,
      geometry: { type: 'Point', coordinates: [lng, lat] },
      startTime,
      updatedTime,
      url: '',
      props: {
        country: region.country,
        alertLevel: ALERT_BY_SEVERITY[severity],
        status: 'active',
        description: `Synthetic benchmark ${type.replace('_', ' ')} event in ${region.country} generated for 60fps GPU rendering verification.`,
      },
    };

    if (type === 'earthquake') {
      const mag =
        severity === 3
          ? 6.1 + rng() * 2.0
          : severity === 2
            ? 4.6 + rng() * 1.3
            : severity === 1
              ? 2.6 + rng() * 1.8
              : 0.8 + rng() * 1.6;
      base.magnitude = Math.round(mag * 10) / 10;
      base.title = `M ${base.magnitude.toFixed(1)} - ${region.country}`;
      base.props!.depthKm = Math.round((5 + rng() * 140) * 10) / 10;
    } else if (type === 'cyclone') {
      const windKnots = Math.round(35 + severity * 32 + rng() * 28);
      base.props!.windKnots = windKnots;
      base.props!.category = classifyCat(windKnots);
      base.props!.pressureHpa = Math.round(1005 - windKnots * 0.55);
      base.props!.populationExposed = Math.round((15_000 + rng() * 900_000) * (severity + 1));
      base.title = `Tropical Cyclone SYNTH-${i + 1} (${lat >= 0 ? 'North' : 'South'})`;

      // Build curved past track (6 points) + forecast track (4 points)
      const driftLng = lat >= 0 ? -2.2 : -1.8;
      const driftLat = lat >= 0 ? 1.15 : -1.1;
      const pastCoords: Array<[number, number]> = [];
      const forecastCoords: Array<[number, number]> = [];
      const timeline: CycloneTimelinePoint[] = [];

      for (let p = 5; p >= 0; p--) {
        const pLng = wrapLng(lng - driftLng * p + Math.sin(p * 0.6) * 0.7);
        const pLat = clampLat(lat - driftLat * p * 0.85);
        pastCoords.push([pLng, pLat]);
        timeline.push({
          time: new Date(now - p * 12 * 3_600_000).toISOString(),
          coordinates: [pLng, pLat],
          windKnots: Math.max(25, Math.round(windKnots - p * 6)),
          category: classifyCat(Math.max(25, windKnots - p * 6)),
          forecast: false,
        });
      }

      forecastCoords.push([lng, lat]);
      for (let f = 1; f <= 4; f++) {
        const fLng = wrapLng(lng + driftLng * f * 0.7 + f * f * 0.35);
        const fLat = clampLat(lat + driftLat * f * 1.1);
        forecastCoords.push([fLng, fLat]);
        timeline.push({
          label: `+${f * 12}h`,
          coordinates: [fLng, fLat],
          windKnots: Math.max(30, Math.round(windKnots + (f <= 2 ? 6 * f : -8 * (f - 2)))),
          category: classifyCat(Math.max(30, windKnots)),
          forecast: true,
        });
      }

      base.track = { type: 'LineString', coordinates: pastCoords };
      base.forecastTrack = { type: 'LineString', coordinates: forecastCoords };
      base.props!.timeline = timeline;
    } else if (type === 'wildfire' || type === 'flood' || type === 'drought' || type === 'sea_lake_ice') {
      base.props!.areaKm2 = Math.round((8 + rng() * 1400 * (severity + 1)) * 10) / 10;
    } else if (type === 'severe_storm') {
      base.props!.windKnots = Math.round(40 + severity * 18 + rng() * 20);
    }

    events.push(base);
  }

  return events;
}

export function computeStatsFromEvents(events: SerializedEvent[]): EventStats {
  const byType: Partial<Record<EventType, number>> = {};
  const bySeverity: EventStats['bySeverity'] = { '0': 0, '1': 0, '2': 0, '3': 0 };

  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    byType[ev.type] = (byType[ev.type] ?? 0) + 1;
    const key = String(ev.severity) as keyof EventStats['bySeverity'];
    if (key in bySeverity) {
      bySeverity[key]++;
    }
  }

  return {
    total: events.length,
    byType,
    bySeverity,
  };
}
