export const EARTH_RADIUS_KM = 6371.0088;
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

export const COMPASS_DIRECTIONS = [
  'N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
  'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW',
] as const;

export type CompassDirection = (typeof COMPASS_DIRECTIONS)[number];

export interface PolylineVertex {
  lat: number;
  lon: number;
  /** Optional UTC timestamp in milliseconds for temporal interpolation */
  timeMs?: number | null;
  /** Optional forecast lead hour for model tracks */
  leadH?: number | null;
}

export interface ClosestApproachResult {
  distanceKm: number;
  lat: number;
  lon: number;
  /** Interpolated UTC timestamp (ms) at closest approach, if timestamps exist */
  timeMs: number | null;
  /** Interpolated forecast lead hour at closest approach, if lead hours exist */
  leadH: number | null;
  /** Index of segment start vertex */
  segmentIndex: number;
  /** Fraction [0..1] along that segment */
  segmentT: number;
}

export function validateCoordinates(lat: number, lon: number): boolean {
  return (
    Number.isFinite(lat) &&
    Number.isFinite(lon) &&
    lat >= -90 &&
    lat <= 90 &&
    lon >= -180 &&
    lon <= 180
  );
}

export function normalizeLon(lon: number): number {
  const wrapped = (((lon + 180) % 360) + 360) % 360 - 180;
  return wrapped === -180 && lon > 0 ? 180 : wrapped;
}

/**
 * Antimeridian-safe spherical haversine distance in kilometers.
 */
export function distanceKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const phi1 = lat1 * DEG2RAD;
  const phi2 = lat2 * DEG2RAD;
  const dPhi = (lat2 - lat1) * DEG2RAD;
  const dLambda = normalizeLon(lon2 - lon1) * DEG2RAD;

  const sinDPhi = Math.sin(dPhi * 0.5);
  const sinDLambda = Math.sin(dLambda * 0.5);
  const a =
    sinDPhi * sinDPhi +
    Math.cos(phi1) * Math.cos(phi2) * sinDLambda * sinDLambda;
  const c = 2 * Math.atan2(Math.sqrt(Math.min(1, a)), Math.sqrt(Math.max(0, 1 - a)));
  return EARTH_RADIUS_KM * c;
}

/**
 * Initial great-circle bearing in degrees [0, 360) from point 1 to point 2.
 * Antimeridian-safe via wrapped longitude delta.
 */
export function initialBearingDeg(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const phi1 = lat1 * DEG2RAD;
  const phi2 = lat2 * DEG2RAD;
  const dLambda = normalizeLon(lon2 - lon1) * DEG2RAD;

  const y = Math.sin(dLambda) * Math.cos(phi2);
  const x =
    Math.cos(phi1) * Math.sin(phi2) -
    Math.sin(phi1) * Math.cos(phi2) * Math.cos(dLambda);
  const theta = Math.atan2(y, x);
  return ((theta * RAD2DEG) % 360 + 360) % 360;
}

export function bearingToCompass(bearingDeg: number): CompassDirection {
  const norm = ((bearingDeg % 360) + 360) % 360;
  return COMPASS_DIRECTIONS[Math.round(norm / 22.5) % 16];
}

/**
 * Destination point [lat, lon] along a great circle from (lat, lon) at bearingDeg and distKm.
 */
export function destinationPoint(
  lat: number,
  lon: number,
  bearingDeg: number,
  distKm: number,
): [number, number] {
  const delta = distKm / EARTH_RADIUS_KM;
  const theta = bearingDeg * DEG2RAD;
  const phi1 = lat * DEG2RAD;
  const lam1 = lon * DEG2RAD;

  const sinPhi1 = Math.sin(phi1);
  const cosPhi1 = Math.cos(phi1);
  const sinDelta = Math.sin(delta);
  const cosDelta = Math.cos(delta);

  const sinPhi2 = Math.max(-1, Math.min(1, sinPhi1 * cosDelta + cosPhi1 * sinDelta * Math.cos(theta)));
  const phi2 = Math.asin(sinPhi2);
  const y = Math.sin(theta) * sinDelta * cosPhi1;
  const x = cosDelta - sinPhi1 * sinPhi2;
  const lam2 = lam1 + Math.atan2(y, x);

  return [phi2 * RAD2DEG, normalizeLon(lam2 * RAD2DEG)];
}

/**
 * Fast O(1) bounding-box spatial prefilter before running full haversine/polyline math.
 * Safe across the 180-degree antimeridian and high latitudes.
 */
export function isWithinRoughBox(
  userLat: number,
  userLon: number,
  targetLat: number,
  targetLon: number,
  maxDistKm: number,
): boolean {
  const latPadDeg = maxDistKm / 110.57 + 0.5;
  if (Math.abs(targetLat - userLat) > latPadDeg) {
    return false;
  }
  const maxAbsLat = Math.max(Math.abs(userLat), Math.abs(targetLat));
  if (maxAbsLat >= 82) {
    return true;
  }
  const cosLat = Math.max(0.08, Math.cos(maxAbsLat * DEG2RAD));
  const lonPadDeg = maxDistKm / (111.32 * cosLat) + 1.0;
  if (lonPadDeg >= 180) {
    return true;
  }
  const dLon = Math.abs(normalizeLon(targetLon - userLon));
  return dLon <= lonPadDeg;
}

function latLonToUnitXYZ(lat: number, lon: number): [number, number, number] {
  const phi = lat * DEG2RAD;
  const lam = lon * DEG2RAD;
  const cosPhi = Math.cos(phi);
  return [cosPhi * Math.cos(lam), cosPhi * Math.sin(lam), Math.sin(phi)];
}

function unitXYZToLatLon(x: number, y: number, z: number): [number, number] {
  const hyp = Math.hypot(x, y);
  const lat = Math.atan2(z, hyp) * RAD2DEG;
  const lon = normalizeLon(Math.atan2(y, x) * RAD2DEG);
  return [lat, lon];
}

function dot3(a: readonly [number, number, number], b: readonly [number, number, number]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross3(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function interpolateOpt(a: number | null | undefined, b: number | null | undefined, t: number): number | null {
  if (typeof a === 'number' && Number.isFinite(a) && typeof b === 'number' && Number.isFinite(b)) {
    return a + (b - a) * t;
  }
  if (t <= 0.5 && typeof a === 'number' && Number.isFinite(a)) return a;
  if (t > 0.5 && typeof b === 'number' && Number.isFinite(b)) return b;
  if (typeof a === 'number' && Number.isFinite(a)) return a;
  if (typeof b === 'number' && Number.isFinite(b)) return b;
  return null;
}

/**
 * Exact spherical closest approach from a point to a great-circle polyline.
 * Computed in 3D unit-sphere Cartesian coordinates so polylines crossing the
 * 180-degree antimeridian or near the poles have zero branch-cut discontinuities.
 */
export function closestApproachToPolyline(
  userLat: number,
  userLon: number,
  vertices: readonly PolylineVertex[],
): ClosestApproachResult | null {
  if (vertices.length === 0) {
    return null;
  }

  const P = latLonToUnitXYZ(userLat, userLon);

  if (vertices.length === 1) {
    const v = vertices[0];
    return {
      distanceKm: distanceKm(userLat, userLon, v.lat, v.lon),
      lat: v.lat,
      lon: normalizeLon(v.lon),
      timeMs: typeof v.timeMs === 'number' && Number.isFinite(v.timeMs) ? v.timeMs : null,
      leadH: typeof v.leadH === 'number' && Number.isFinite(v.leadH) ? v.leadH : null,
      segmentIndex: 0,
      segmentT: 0,
    };
  }

  let bestDistKm = Infinity;
  let bestResult: ClosestApproachResult | null = null;

  let prevV = vertices[0];
  let A = latLonToUnitXYZ(prevV.lat, prevV.lon);

  for (let i = 0; i < vertices.length - 1; i++) {
    const nextV = vertices[i + 1];
    const B = latLonToUnitXYZ(nextV.lat, nextV.lon);

    const cosAB = Math.max(-1, Math.min(1, dot3(A, B)));
    const theta = Math.acos(cosAB);

    let t = 0;
    let Q: [number, number, number] = A;

    if (theta > 1e-7) {
      const Nraw = cross3(A, B);
      const Nlen = Math.hypot(Nraw[0], Nraw[1], Nraw[2]);

      if (Nlen > 1e-9) {
        const N: [number, number, number] = [Nraw[0] / Nlen, Nraw[1] / Nlen, Nraw[2] / Nlen];
        // Project P onto the great-circle plane spanned by A and B
        const pDotN = dot3(P, N);
        const px = P[0] - pDotN * N[0];
        const py = P[1] - pDotN * N[1];
        const pz = P[2] - pDotN * N[2];
        const pLen = Math.hypot(px, py, pz);

        if (pLen > 1e-9) {
          const Pproj: [number, number, number] = [px / pLen, py / pLen, pz / pLen];
          const sinU = dot3(cross3(A, Pproj), N);
          const cosU = dot3(A, Pproj);
          const u = Math.atan2(sinU, cosU);

          if (u >= 0 && u <= theta) {
            t = u / theta;
            Q = Pproj;
          } else {
            // Closest point on the finite arc is whichever endpoint has larger dot product with P
            const dotA = dot3(P, A);
            const dotB = dot3(P, B);
            if (dotB > dotA) {
              t = 1;
              Q = B;
            } else {
              t = 0;
              Q = A;
            }
          }
        }
      }
    }

    const cosPQ = Math.max(-1, Math.min(1, dot3(P, Q)));
    const segDistKm = Math.acos(cosPQ) * EARTH_RADIUS_KM;

    if (segDistKm < bestDistKm) {
      bestDistKm = segDistKm;
      const [qLat, qLon] = unitXYZToLatLon(Q[0], Q[1], Q[2]);
      bestResult = {
        distanceKm: segDistKm,
        lat: qLat,
        lon: qLon,
        timeMs: interpolateOpt(prevV.timeMs, nextV.timeMs, t),
        leadH: interpolateOpt(prevV.leadH, nextV.leadH, t),
        segmentIndex: i,
        segmentT: t,
      };
    }

    prevV = nextV;
    A = B;
  }

  return bestResult;
}
