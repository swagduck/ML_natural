import type { EventSeverity, EventType } from '@disaster-globe/shared';

/**
 * HAZARD RELEVANCE & ALERT-LEVEL CONFIGURATION
 * -----------------------------------------------------------------------------
 * IMPORTANT: All radii and level thresholds in this file are INFORMATIONAL
 * HEURISTICS designed to prioritize situational awareness on a global map.
 * They are NOT official warning, evacuation, or shelter-in-place thresholds.
 * Always follow official national meteorological/disaster agencies and local
 * emergency instructions.
 *
 * Public reference ranges consulted when choosing default scales:
 * 1. Earthquakes (USGS ShakeMap / "Did You Feel It?" empirical felt distances):
 *    - M 3.0–3.9: generally felt up to ~10–20 km
 *    - M 4.0–4.9: generally felt up to ~50–80 km
 *    - M 5.0–5.9: generally felt up to ~100–200 km
 *    - M 6.0–6.9: generally felt up to ~300–500 km
 *    - M 7.0+: can be felt > 1,000 km (especially in low-attenuation cratonic crust)
 *    Our defaults (<4.5: 100 km, 4.5-5.4: 250 km, 5.5-6.4: 500 km, 6.5-7.4: 1000 km,
 *    7.5+: 1500 km) add a conservative awareness buffer around typical felt radii.
 *
 * 2. Tropical Cyclones (NOAA NHC wind-field & 5-day track cone benchmarks):
 *    - Tropical-storm-force (34 kt / 63 km/h) wind radii commonly extend ~150–350 km
 *      from the storm center (larger in broad Western Pacific typhoons).
 *    - NHC 5-day (120 h) track forecast error cone expands from ~46 km (25 NM) at
 *      +12 h to ~370 km (200 NM) at +120 h (67% historical error radius).
 *    Our defaults (current center within 1,000 km OR any model/official track
 *    passing within 500 km over the next 120 h) span both outer wind fields and
 *    multi-day track uncertainty.
 */

export const RADIUS_PRESETS_KM = [100, 250, 500, 1000, 2000] as const;
export type RadiusPresetKm = (typeof RADIUS_PRESETS_KM)[number];

export const DEFAULT_RADIUS_KM: RadiusPresetKm = 500;

export type HazardAlertLevel = 'close' | 'watch' | 'info';

export const ALERT_LEVEL_ORDER: Record<HazardAlertLevel, number> = {
  close: 0,
  watch: 1,
  info: 2,
};

export interface EarthquakeMagnitudeBand {
  maxExclusive: number;
  baseRadiusKm: number;
}

/**
 * Default earthquake awareness radius by magnitude at DEFAULT_RADIUS_KM (500 km).
 * Scaled proportionally when the user selects a smaller or larger radius preset.
 */
export const EARTHQUAKE_RADIUS_BY_MAG: readonly EarthquakeMagnitudeBand[] = [
  { maxExclusive: 4.5, baseRadiusKm: 100 },
  { maxExclusive: 5.5, baseRadiusKm: 250 },
  { maxExclusive: 6.5, baseRadiusKm: 500 },
  { maxExclusive: 7.5, baseRadiusKm: 1000 },
  { maxExclusive: Infinity, baseRadiusKm: 1500 },
];

export const CYCLONE_RULES = {
  /** Base awareness radius around current storm center at default 500 km setting */
  baseCurrentCenterRadiusKm: 1000,
  /** Base corridor half-width around official or model forecast tracks at default 500 km */
  baseTrackApproachRadiusKm: 500,
  /** Forecast horizon considered for track approach checks */
  forecastHorizonHours: 120,
} as const;

/**
 * Default awareness radius per non-earthquake / non-cyclone hazard type at 500 km setting.
 * Non-cyclone/non-earthquake types are bounded by the user's selected radius.
 */
export const BASE_RADIUS_BY_TYPE_KM: Record<Exclude<EventType, 'earthquake' | 'cyclone'>, number> = {
  volcano: 300,
  wildfire: 200,
  flood: 300,
  severe_storm: 200,
  drought: 500,
  dust_haze: 500,
  landslide: 500,
  sea_lake_ice: 500,
  tsunami: 500,
  other: 500,
};

/**
 * Computes the effective relevance radius (km) for a given event type & magnitude
 * scaled by the user's chosen radius preset (userRadiusKm / DEFAULT_RADIUS_KM).
 */
export function getRelevantRadiusKm(
  type: EventType,
  userRadiusKm: number,
  magnitude?: number | null,
): number {
  const scale = Math.max(0.1, userRadiusKm / DEFAULT_RADIUS_KM);

  if (type === 'earthquake') {
    const mag = typeof magnitude === 'number' && Number.isFinite(magnitude) ? magnitude : 4.0;
    const band =
      EARTHQUAKE_RADIUS_BY_MAG.find((b) => mag < b.maxExclusive) ??
      EARTHQUAKE_RADIUS_BY_MAG[EARTHQUAKE_RADIUS_BY_MAG.length - 1];
    return Math.round(band.baseRadiusKm * scale);
  }

  if (type === 'cyclone') {
    return Math.round(CYCLONE_RULES.baseCurrentCenterRadiusKm * scale);
  }

  const base = BASE_RADIUS_BY_TYPE_KM[type] ?? 500;
  // Scaled by user radius while staying inside the user's selected radius control
  return Math.round(Math.min(userRadiusKm, base * scale));
}

export function getCycloneTrackRadiusKm(userRadiusKm: number): number {
  const scale = Math.max(0.1, userRadiusKm / DEFAULT_RADIUS_KM);
  return Math.round(CYCLONE_RULES.baseTrackApproachRadiusKm * scale);
}

/**
 * Heuristic alert level computed from BOTH normalized severity (0–3) AND proximity.
 *
 * Rules (monotonic in both severity and closeness):
 * - `proximityRatio = effectiveDistanceKm / max(1, relevantRadiusKm)` in [0, 1+]:
 *   - Close:
 *     - very close (<= 25% of radius) with severity >= 1, OR
 *     - moderately close (<= 45% of radius) with severity >= 2 (Strong/Orange), OR
 *     - within <= 65% of radius with severity >= 3 (Major/Red), OR
 *     - tropical cyclone center or track passing within 180 km regardless of severity.
 *   - Watch:
 *     - within <= 55% of radius with severity >= 1, OR
 *     - within <= 78% of radius with severity >= 2, OR
 *     - any Major/Red (severity >= 3) event within relevance radius, OR
 *     - tropical cyclone center or forecast track passing within 400 km.
 *   - Info:
 *     - all other tracked events within the relevance radius.
 */
export function computeHazardAlertLevel(params: {
  type: EventType;
  severity: EventSeverity;
  effectiveDistanceKm: number;
  relevantRadiusKm: number;
}): HazardAlertLevel {
  const { type, severity, effectiveDistanceKm, relevantRadiusKm } = params;
  const ratio = effectiveDistanceKm / Math.max(1, relevantRadiusKm);

  if (
    (ratio <= 0.25 && severity >= 1) ||
    (ratio <= 0.45 && severity >= 2) ||
    (ratio <= 0.65 && severity >= 3) ||
    (type === 'cyclone' && effectiveDistanceKm <= 180)
  ) {
    return 'close';
  }

  if (
    (ratio <= 0.55 && severity >= 1) ||
    (ratio <= 0.78 && severity >= 2) ||
    severity >= 3 ||
    (type === 'cyclone' && effectiveDistanceKm <= 400)
  ) {
    return 'watch';
  }

  return 'info';
}
