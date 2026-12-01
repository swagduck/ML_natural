import { getApiBaseUrl } from '../api';
import { validateCoordinates } from './geo';

export interface CityEntry {
  name: string;
  country: string;
  lat: number;
  lon: number;
  alt?: string;
  /** Pre-folded lowercase diacritic-free name for instant search */
  foldedName: string;
  /** Pre-folded space-collapsed name (matches "hanoi" <-> "Hà Nội") */
  compactName: string;
  /** Pre-folded alternate name(s) */
  foldedAlt: string;
  compactAlt: string;
}

export interface RawCitiesPayload {
  source?: string;
  count?: number;
  cities: Array<[string, string, number, number, string?]>;
}

/**
 * Strips Latin and Vietnamese diacritics (including đ/Đ -> d), lowercases,
 * and normalizes internal whitespace for accent-insensitive search.
 */
export function foldSearchText(input: string): string {
  return input
    .replace(/[đĐ]/g, 'd')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .trim();
}

export function parseCityDataset(payload: RawCitiesPayload): CityEntry[] {
  const out: CityEntry[] = [];
  if (!payload || !Array.isArray(payload.cities)) {
    return out;
  }

  for (const row of payload.cities) {
    if (!Array.isArray(row) || row.length < 4) continue;
    const [name, country, lat, lon, alt] = row;
    if (typeof name !== 'string' || typeof country !== 'string') continue;
    if (!validateCoordinates(lat, lon)) continue;

    const foldedName = foldSearchText(name);
    const foldedAlt = typeof alt === 'string' && alt ? foldSearchText(alt) : '';
    out.push({
      name,
      country,
      lat,
      lon,
      alt: typeof alt === 'string' && alt ? alt : undefined,
      foldedName,
      compactName: foldedName.replace(/\s+/g, ''),
      foldedAlt,
      compactAlt: foldedAlt ? foldedAlt.replace(/\s+/g, '') : '',
    });
  }
  return out;
}

/**
 * Fast accent-insensitive city search across pre-sorted (population-descending) cities.
 * Ranks exact match > prefix match > compact prefix (e.g. "hanoi" <-> "Hà Nội") > substring match.
 */
export function searchCities(
  cities: readonly CityEntry[],
  rawQuery: string,
  limit = 10,
): CityEntry[] {
  const q = foldSearchText(rawQuery);
  if (!q) return [];
  const compactQ = q.replace(/\s+/g, '');

  const exact: CityEntry[] = [];
  const prefix: CityEntry[] = [];
  const compactPrefix: CityEntry[] = [];
  const contains: CityEntry[] = [];

  for (let i = 0; i < cities.length; i++) {
    const c = cities[i];
    if (
      c.foldedName === q ||
      c.compactName === compactQ ||
      (c.foldedAlt && (c.foldedAlt === q || c.compactAlt === compactQ))
    ) {
      exact.push(c);
      if (exact.length >= limit) break;
      continue;
    }

    if (
      c.foldedName.startsWith(q) ||
      (c.foldedAlt && c.foldedAlt.startsWith(q))
    ) {
      if (prefix.length < limit) prefix.push(c);
      continue;
    }

    if (
      compactQ.length >= 2 &&
      (c.compactName.startsWith(compactQ) || (c.compactAlt && c.compactAlt.startsWith(compactQ)))
    ) {
      if (compactPrefix.length < limit) compactPrefix.push(c);
      continue;
    }

    if (
      c.foldedName.includes(q) ||
      (c.foldedAlt && c.foldedAlt.includes(q)) ||
      (compactQ.length >= 3 && (c.compactName.includes(compactQ) || c.compactAlt.includes(compactQ)))
    ) {
      if (contains.length < limit) contains.push(c);
    }
  }

  return [...exact, ...prefix, ...compactPrefix, ...contains].slice(0, limit);
}

let cachedCitiesPromise: Promise<CityEntry[]> | null = null;
let cachedCities: CityEntry[] | null = null;

/**
 * Lazy-loads the bundled offline GeoNames city list ONCE from our own server
 * (/geo/cities15000.min.json). Zero user coordinates are ever sent.
 */
export function loadOfflineCities(): Promise<CityEntry[]> {
  if (cachedCities) {
    return Promise.resolve(cachedCities);
  }
  if (cachedCitiesPromise) {
    return cachedCitiesPromise;
  }

  const url = `${getApiBaseUrl()}/geo/cities15000.min.json`;
  cachedCitiesPromise = fetch(url)
    .then(async (res) => {
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const json = (await res.json()) as RawCitiesPayload;
      const parsed = parseCityDataset(json);
      cachedCities = parsed;
      return parsed;
    })
    .catch((err) => {
      cachedCitiesPromise = null;
      throw err;
    });

  return cachedCitiesPromise;
}

export function getLoadedCities(): CityEntry[] | null {
  return cachedCities;
}
