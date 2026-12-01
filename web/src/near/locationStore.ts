import { normalizeLon, validateCoordinates } from './geo';

export type LocationSource = 'gps' | 'globe' | 'city';

export interface UserLocation {
  lat: number;
  lon: number;
  source: LocationSource;
  label?: string;
  /** Reported horizontal accuracy in meters (from navigator.geolocation) */
  accuracyMeters?: number;
  updatedAtMs: number;
}

const STORAGE_KEY = 'disaster_globe_near_location_v1';

/**
 * Loads an explicitly remembered location from localStorage (never URL/cookies/server).
 * Wrapped safely in try/catch for private browsing or restricted storage environments.
 */
export function loadRememberedLocation(): UserLocation | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<UserLocation>;
    if (
      typeof parsed.lat !== 'number' ||
      typeof parsed.lon !== 'number' ||
      !validateCoordinates(parsed.lat, parsed.lon)
    ) {
      return null;
    }
    const source: LocationSource =
      parsed.source === 'gps' || parsed.source === 'globe' || parsed.source === 'city'
        ? parsed.source
        : 'globe';
    return {
      lat: parsed.lat,
      lon: normalizeLon(parsed.lon),
      source,
      label: typeof parsed.label === 'string' ? parsed.label.slice(0, 120) : undefined,
      accuracyMeters:
        typeof parsed.accuracyMeters === 'number' &&
        Number.isFinite(parsed.accuracyMeters) &&
        parsed.accuracyMeters >= 0
          ? parsed.accuracyMeters
          : undefined,
      updatedAtMs:
        typeof parsed.updatedAtMs === 'number' && Number.isFinite(parsed.updatedAtMs)
          ? parsed.updatedAtMs
          : Date.now(),
    };
  } catch {
    return null;
  }
}

export function saveRememberedLocation(loc: UserLocation): boolean {
  if (!validateCoordinates(loc.lat, loc.lon)) {
    return false;
  }
  try {
    const sanitized: UserLocation = {
      lat: Math.round(loc.lat * 10000) / 10000,
      lon: Math.round(normalizeLon(loc.lon) * 10000) / 10000,
      source: loc.source,
      label: loc.label?.slice(0, 120),
      accuracyMeters: loc.accuracyMeters,
      updatedAtMs: loc.updatedAtMs,
    };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(sanitized));
    return true;
  } catch {
    return false;
  }
}

export function clearRememberedLocation(): void {
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore storage errors gracefully
  }
}
