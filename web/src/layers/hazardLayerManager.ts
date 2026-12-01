import * as THREE from 'three';
import {
  EVENT_TYPES,
  WEATHER_MODEL_CATALOG,
  type EventType,
  type SerializedEvent,
} from '@disaster-globe/shared';
import { getEventKey, getSeverityColor } from '../globeConfig';
import {
  createForecastTrackMaterial,
  createHazardShaderMaterial,
  createPastTrackMaterial,
  createSharedHazardUniforms,
  type SharedHazardUniforms,
} from '../shaders/hazardShaders';

const DEG2RAD = Math.PI / 180;
const INITIAL_CAPACITY = 64;

const LAYER_LIFT_BY_TYPE: Record<EventType, number> = {
  drought: 1.15,
  flood: 1.24,
  dust_haze: 1.32,
  sea_lake_ice: 1.38,
  landslide: 1.44,
  earthquake: 1.52,
  wildfire: 1.6,
  volcano: 1.68,
  severe_storm: 1.76,
  cyclone: 1.86,
  tsunami: 1.56,
  other: 1.48,
};

interface TypeLayer {
  type: EventType;
  mesh: THREE.InstancedMesh;
  material: THREE.ShaderMaterial;
  capacity: number;
  colors: Float32Array;
  params: Float32Array;
  colorAttr: THREE.InstancedBufferAttribute;
  paramsAttr: THREE.InstancedBufferAttribute;
  events: SerializedEvent[];
  fingerprints: string[];
  centers: Float32Array; // packed [x, y, z] per instance for zero-alloc horizon raycast check
}

function hashSeed(input: string): number {
  let h = 2166136261;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 6283) / 1000;
}

/**
 * Matches three-globe's polar2Cartesian coordinate convention without object allocation.
 */
export function polarToVec3(lat: number, lng: number, radius: number, out: THREE.Vector3): THREE.Vector3 {
  const phi = (90 - lat) * DEG2RAD;
  const theta = (90 - lng) * DEG2RAD;
  const sinPhi = Math.sin(phi);
  return out.set(
    radius * sinPhi * Math.cos(theta),
    radius * Math.cos(phi),
    radius * sinPhi * Math.sin(theta),
  );
}

/**
 * Single surface-tangent quad (aPart = 0).
 */
function createSurfaceQuadGeometry(): THREE.BufferGeometry {
  const geom = new THREE.PlaneGeometry(2, 2);
  const count = geom.attributes.position.count;
  const partArr = new Float32Array(count); // all 0.0
  geom.setAttribute('aPart', new THREE.BufferAttribute(partArr, 1));
  return geom;
}

/**
 * Merged surface base quad (aPart = 0) + two crossed vertical quads rising along +Z
 * (the Earth surface normal, aPart = 1) for 3D rising plumes (volcano) and flames (wildfire).
 */
function createBaseAndPlumeGeometry(plumeHeight: number, plumeWidth: number): THREE.BufferGeometry {
  // 3 quads = 12 vertices, 6 triangles (18 indices)
  const positions = new Float32Array([
    // Quad 0: base surface quad in XY plane (z = 0)
    -1, -1, 0,
     1, -1, 0,
     1,  1, 0,
    -1,  1, 0,
    // Quad 1: vertical plane in XZ (y = 0, z from 0 to plumeHeight)
    -plumeWidth, 0, 0,
     plumeWidth, 0, 0,
     plumeWidth, 0, plumeHeight,
    -plumeWidth, 0, plumeHeight,
    // Quad 2: vertical plane in YZ (x = 0, z from 0 to plumeHeight)
    0, -plumeWidth, 0,
    0,  plumeWidth, 0,
    0,  plumeWidth, plumeHeight,
    0, -plumeWidth, plumeHeight,
  ]);

  const uvs = new Float32Array([
    // Quad 0
    0, 0,  1, 0,  1, 1,  0, 1,
    // Quad 1 (uv.y = 0 at ground, 1 at top)
    0, 0,  1, 0,  1, 1,  0, 1,
    // Quad 2
    0, 0,  1, 0,  1, 1,  0, 1,
  ]);

  const parts = new Float32Array([
    0, 0, 0, 0,
    1, 1, 1, 1,
    1, 1, 1, 1,
  ]);

  const indices = new Uint16Array([
    0, 1, 2,  0, 2, 3,
    4, 5, 6,  4, 6, 7,
    8, 9, 10, 8, 10, 11,
  ]);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geom.setAttribute('aPart', new THREE.BufferAttribute(parts, 1));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  geom.computeBoundingSphere();
  return geom;
}

function createBaseGeometryForType(type: EventType): THREE.BufferGeometry {
  if (type === 'volcano') {
    return createBaseAndPlumeGeometry(2.7, 0.95);
  }
  if (type === 'wildfire') {
    return createBaseAndPlumeGeometry(2.05, 0.78);
  }
  return createSurfaceQuadGeometry();
}

function computeEventVisualScale(event: SerializedEvent): number {
  const sevNorm = event.severity / 3;

  switch (event.type) {
    case 'earthquake': {
      const mag =
        typeof event.magnitude === 'number' && Number.isFinite(event.magnitude)
          ? Math.max(0.5, Math.min(9.2, event.magnitude))
          : 2.0;
      return (1.65 + Math.pow(mag, 1.32) * 0.42) * (0.88 + 0.24 * sevNorm);
    }
    case 'cyclone': {
      const windKt =
        typeof event.props?.windKnots === 'number' && Number.isFinite(event.props.windKnots)
          ? event.props.windKnots
          : 35 + event.severity * 28;
      return Math.max(4.4, Math.min(10.8, 4.2 + (windKt / 140) * 5.8)) * (0.9 + 0.18 * sevNorm);
    }
    case 'wildfire': {
      const areaBoost =
        typeof event.props?.areaKm2 === 'number' && event.props.areaKm2 > 0
          ? Math.min(1.8, Math.log10(1 + event.props.areaKm2) * 0.55)
          : 0;
      return 2.6 + sevNorm * 1.9 + areaBoost;
    }
    case 'volcano':
      return 3.1 + sevNorm * 2.1;
    case 'flood':
      return 3.5 + sevNorm * 2.3;
    case 'drought':
      return 4.3 + sevNorm * 2.5;
    case 'severe_storm':
      return 3.6 + sevNorm * 2.2;
    case 'dust_haze':
      return 4.1 + sevNorm * 2.1;
    case 'landslide':
      return 2.9 + sevNorm * 1.8;
    case 'sea_lake_ice':
      return 3.1 + sevNorm * 1.8;
    default:
      return 3.1 + sevNorm * 1.9;
  }
}

function computeEventParams(
  event: SerializedEvent,
  nowMs: number,
  out: Float32Array,
  offset: number,
): void {
  const sevNorm = event.severity / 3;
  const seed = hashSeed(event.sourceId);

  if (event.type === 'earthquake') {
    const mag =
      typeof event.magnitude === 'number' && Number.isFinite(event.magnitude)
        ? Math.max(0.5, Math.min(9.5, event.magnitude))
        : 2.0;
    const ringCount = Math.round(2 + Math.min(3, Math.max(0, (mag - 2.0) * 0.55)));
    const speed = 0.5 + Math.min(1.05, Math.max(0, (mag - 1.0) * 0.14));
    const startMs = Date.parse(event.startTime);
    const isRecentLastHour = !Number.isNaN(startMs) && nowMs - startMs <= 3_600_000 ? 1.0 : 0.0;
    out[offset] = sevNorm;
    out[offset + 1] = ringCount;
    out[offset + 2] = speed;
    out[offset + 3] = isRecentLastHour;
    return;
  }

  if (event.type === 'cyclone') {
    const windKt =
      typeof event.props?.windKnots === 'number' && Number.isFinite(event.props.windKnots)
        ? event.props.windKnots
        : 35 + event.severity * 28;
    const spinSpeed = Math.max(0.85, Math.min(3.2, 0.85 + (windKt / 140) * 2.2));
    const lat = event.geometry.coordinates[1];
    const hemiSign = lat >= 0 ? 1.0 : -1.0; // +1 Northern (CCW), -1 Southern (CW)
    out[offset] = sevNorm;
    out[offset + 1] = spinSpeed;
    out[offset + 2] = hemiSign;
    out[offset + 3] = seed;
    return;
  }

  out[offset] = sevNorm;
  out[offset + 1] = 1.0;
  out[offset + 2] = seed;
  out[offset + 3] = 0.0;
}

function buildEventFingerprint(event: SerializedEvent): string {
  const [lng, lat] = event.geometry.coordinates;
  return `${getEventKey(event)}|${event.severity}|${event.magnitude ?? ''}|${event.props?.windKnots ?? ''}|${event.props?.areaKm2 ?? ''}|${lng.toFixed(4)}|${lat.toFixed(4)}|${event.updatedTime}`;
}

export interface HazardLayerStats {
  totalInstances: number;
  activeLayers: number;
  lodPercent: number;
}

export interface HazardLayerManager {
  readonly group: THREE.Group;
  readonly uniforms: SharedHazardUniforms;
  setEvents(events: SerializedEvent[]): void;
  setVisible(visible: boolean): void;
  setForecastTime(validTimeMs: number | null): void;
  setSelectedEvent(event: SerializedEvent | null): void;
  setReducedMotion(reduced: boolean): void;
  updateFrame(deltaSeconds: number, camera: THREE.Camera): void;
  pickEventAt(
    clientX: number,
    clientY: number,
    viewportWidth: number,
    viewportHeight: number,
    camera: THREE.Camera,
  ): SerializedEvent | null;
  getLayerStats(): HazardLayerStats;
  dispose(): void;
}

export function createHazardLayerManager(globeRadius: number): HazardLayerManager {
  const group = new THREE.Group();
  group.name = 'HazardLayersGroup';

  const uniforms = createSharedHazardUniforms(globeRadius);
  const layers = new Map<EventType, TypeLayer>();
  const activeRayMeshes: THREE.InstancedMesh[] = [];
  const meshToLayer = new Map<THREE.Object3D, TypeLayer>();

  // Pre-allocated scratch objects (ZERO per-frame / per-update heap allocations)
  const _pos = new THREE.Vector3();
  const _normal = new THREE.Vector3();
  const _east = new THREE.Vector3();
  const _north = new THREE.Vector3();
  const _worldUp = new THREE.Vector3(0, 1, 0);
  const _fallbackAxis = new THREE.Vector3(1, 0, 0);
  const _basisMat = new THREE.Matrix4();
  const _color = new THREE.Color();

  // Reusable raycasting scratch objects
  const _raycaster = new THREE.Raycaster();
  const _ndc = new THREE.Vector2();
  const _intersections: THREE.Intersection[] = [];
  const _camDir = new THREE.Vector3();
  const _hitCenter = new THREE.Vector3();

  // Reusable bucket arrays for setEvents()
  const buckets = new Map<EventType, SerializedEvent[]>();
  for (const type of EVENT_TYPES) {
    buckets.set(type, []);
  }

  // Reusable cyclone track meshes (1 draw call for ALL past tracks, 1 for ALL forecast tracks)
  const pastTrackGeom = new THREE.BufferGeometry();
  const pastTrackMat = createPastTrackMaterial(uniforms);
  const pastTrackLines = new THREE.LineSegments(pastTrackGeom, pastTrackMat);
  pastTrackLines.frustumCulled = false;
  pastTrackLines.visible = false;
  pastTrackLines.renderOrder = 1;
  group.add(pastTrackLines);

  const forecastTrackGeom = new THREE.BufferGeometry();
  const forecastTrackMat = createForecastTrackMaterial(uniforms);
  const forecastTrackLines = new THREE.LineSegments(forecastTrackGeom, forecastTrackMat);
  forecastTrackLines.frustumCulled = false;
  forecastTrackLines.visible = false;
  forecastTrackLines.renderOrder = 2;
  group.add(forecastTrackLines);

  // Multi-model cyclone forecast tracks (GFS/IFS/AIFS) batched into 1 single draw call
  const modelTrackGeom = new THREE.BufferGeometry();
  const modelTrackMat = createForecastTrackMaterial(uniforms);
  const modelTrackLines = new THREE.LineSegments(modelTrackGeom, modelTrackMat);
  modelTrackLines.frustumCulled = false;
  modelTrackLines.visible = false;
  modelTrackLines.renderOrder = 3;
  group.add(modelTrackLines);

  let lastTrackSignature = '';
  let totalActiveInstances = 0;
  let activeForecastTimeMs: number | null = null;
  let selectedEventRef: SerializedEvent | null = null;

  function interpolateCyclonePosition(
    event: SerializedEvent,
    targetTimeMs: number | null,
    outLngLat: [number, number],
  ): void {
    const baseLng = event.geometry.coordinates[0];
    const baseLat = event.geometry.coordinates[1];

    if (
      targetTimeMs === null ||
      !event.forecastTrack ||
      event.forecastTrack.coordinates.length < 2
    ) {
      outLngLat[0] = baseLng;
      outLngLat[1] = baseLat;
      return;
    }

    const baseTimeMs = Date.parse(event.updatedTime || event.startTime);
    if (Number.isNaN(baseTimeMs) || targetTimeMs <= baseTimeMs) {
      outLngLat[0] = baseLng;
      outLngLat[1] = baseLat;
      return;
    }

    const coords = event.forecastTrack.coordinates;
    const stepMs = 12 * 3_600_000; // Standard 12h forecast positions
    const elapsedMs = targetTimeMs - baseTimeMs;
    const maxElapsedMs = (coords.length - 1) * stepMs;
    const clampedElapsed = Math.min(elapsedMs, maxElapsedMs);
    const segFloat = clampedElapsed / stepMs;
    const idxA = Math.min(coords.length - 2, Math.floor(segFloat));
    const idxB = idxA + 1;
    const frac = Math.max(0, Math.min(1, segFloat - idxA));

    const lngA = coords[idxA][0];
    const latA = coords[idxA][1];
    let lngB = coords[idxB][0];
    const latB = coords[idxB][1];

    // Shortest-path antimeridian interpolation
    let dLng = lngB - lngA;
    if (dLng > 180) dLng -= 360;
    if (dLng < -180) dLng += 360;
    lngB = lngA + dLng;

    let interpLng = lngA + (lngB - lngA) * frac;
    if (interpLng > 180) interpLng -= 360;
    if (interpLng < -180) interpLng += 360;

    outLngLat[0] = interpLng;
    outLngLat[1] = latA + (latB - latA) * frac;
  }

  const _interpLngLat: [number, number] = [0, 0];

  function refreshCyclonePositionsForTime(): void {
    const layer = layers.get('cyclone');
    if (!layer || layer.events.length === 0) {
      return;
    }

    const liftBase = LAYER_LIFT_BY_TYPE.cyclone;
    let mutated = false;

    for (let i = 0; i < layer.events.length; i++) {
      const ev = layer.events[i];
      if (!ev.forecastTrack || ev.forecastTrack.coordinates.length < 2) {
        continue;
      }
      interpolateCyclonePosition(ev, activeForecastTimeMs, _interpLngLat);
      const scale = computeEventVisualScale(ev);
      writeInstanceTransform(
        _interpLngLat[1],
        _interpLngLat[0],
        liftBase + ev.severity * 0.06,
        scale,
        layer,
        i,
      );
      mutated = true;

      if (selectedEventRef && getEventKey(selectedEventRef) === getEventKey(ev)) {
        polarToVec3(
          _interpLngLat[1],
          _interpLngLat[0],
          globeRadius + liftBase + ev.severity * 0.06,
          uniforms.uSelectedPos.value,
        );
      }
    }

    if (mutated) {
      layer.mesh.instanceMatrix.needsUpdate = true;
    }
  }

  // Scratch vectors for track spherical subdivision
  const _segStart = new THREE.Vector3();
  const _segEnd = new THREE.Vector3();
  const _segA = new THREE.Vector3();
  const _segB = new THREE.Vector3();

  function createTypeLayer(type: EventType, capacity: number): TypeLayer {
    const baseGeom = createBaseGeometryForType(type);
    const colors = new Float32Array(capacity * 3);
    const params = new Float32Array(capacity * 4);
    const colorAttr = new THREE.InstancedBufferAttribute(colors, 3);
    const paramsAttr = new THREE.InstancedBufferAttribute(params, 4);
    colorAttr.setUsage(THREE.DynamicDrawUsage);
    paramsAttr.setUsage(THREE.DynamicDrawUsage);

    baseGeom.setAttribute('aColor', colorAttr);
    baseGeom.setAttribute('aParams', paramsAttr);

    const material = createHazardShaderMaterial(type, uniforms);
    const mesh = new THREE.InstancedMesh(baseGeom, material, capacity);
    mesh.count = 0;
    mesh.visible = false;
    mesh.frustumCulled = false;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    // Large static bounding sphere ensures InstancedMesh.raycast tests instances reliably
    mesh.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), globeRadius + 30);
    mesh.renderOrder = type === 'cyclone' ? 6 : type === 'earthquake' ? 5 : 4;
    group.add(mesh);

    const layer: TypeLayer = {
      type,
      mesh,
      material,
      capacity,
      colors,
      params,
      colorAttr,
      paramsAttr,
      events: [],
      fingerprints: [],
      centers: new Float32Array(capacity * 3),
    };
    meshToLayer.set(mesh, layer);
    return layer;
  }

  function ensureLayerCapacity(layer: TypeLayer, needed: number): TypeLayer {
    if (needed <= layer.capacity) {
      return layer;
    }

    const nextCapacity = Math.max(needed, layer.capacity * 2);
    const oldMesh = layer.mesh;
    group.remove(oldMesh);
    meshToLayer.delete(oldMesh);
    oldMesh.geometry.dispose();
    oldMesh.dispose();

    const baseGeom = createBaseGeometryForType(layer.type);
    const colors = new Float32Array(nextCapacity * 3);
    const params = new Float32Array(nextCapacity * 4);
    const colorAttr = new THREE.InstancedBufferAttribute(colors, 3);
    const paramsAttr = new THREE.InstancedBufferAttribute(params, 4);
    colorAttr.setUsage(THREE.DynamicDrawUsage);
    paramsAttr.setUsage(THREE.DynamicDrawUsage);

    baseGeom.setAttribute('aColor', colorAttr);
    baseGeom.setAttribute('aParams', paramsAttr);

    const mesh = new THREE.InstancedMesh(baseGeom, layer.material, nextCapacity);
    mesh.count = 0;
    mesh.visible = false;
    mesh.frustumCulled = false;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), globeRadius + 30);
    mesh.renderOrder = oldMesh.renderOrder;
    group.add(mesh);

    layer.mesh = mesh;
    layer.capacity = nextCapacity;
    layer.colors = colors;
    layer.params = params;
    layer.colorAttr = colorAttr;
    layer.paramsAttr = paramsAttr;
    layer.centers = new Float32Array(nextCapacity * 3);
    layer.fingerprints = [];
    meshToLayer.set(mesh, layer);

    return layer;
  }

  // Create one InstancedMesh per disaster type upfront
  for (const type of EVENT_TYPES) {
    layers.set(type, createTypeLayer(type, INITIAL_CAPACITY));
  }

  function writeInstanceTransform(
    lat: number,
    lng: number,
    lift: number,
    scale: number,
    layer: TypeLayer,
    index: number,
  ): void {
    const r = globeRadius + lift;
    polarToVec3(lat, lng, r, _pos);
    _normal.copy(_pos).normalize();

    // Tangent East vector perpendicular to world-up and surface normal
    _east.crossVectors(_worldUp, _normal);
    if (_east.lengthSq() < 1e-6) {
      _east.crossVectors(_fallbackAxis, _normal);
    }
    _east.normalize();
    _north.crossVectors(_normal, _east).normalize();

    // Build basis matrix: X = East * scale, Y = North * scale, Z = Normal * scale, T = _pos
    const te = _basisMat.elements;
    te[0] = _east.x * scale;
    te[1] = _east.y * scale;
    te[2] = _east.z * scale;
    te[3] = 0;

    te[4] = _north.x * scale;
    te[5] = _north.y * scale;
    te[6] = _north.z * scale;
    te[7] = 0;

    te[8] = _normal.x * scale;
    te[9] = _normal.y * scale;
    te[10] = _normal.z * scale;
    te[11] = 0;

    te[12] = _pos.x;
    te[13] = _pos.y;
    te[14] = _pos.z;
    te[15] = 1;

    layer.mesh.setMatrixAt(index, _basisMat);

    const cIdx = index * 3;
    layer.centers[cIdx] = _pos.x;
    layer.centers[cIdx + 1] = _pos.y;
    layer.centers[cIdx + 2] = _pos.z;
  }

  function updateCycloneTracks(cyclones: SerializedEvent[]): void {
    let sig = '';
    for (let i = 0; i < cyclones.length; i++) {
      const c = cyclones[i];
      const mtSig = (c.props?.modelTracks ?? [])
        .map((mt) => `${mt.model}:${mt.points.length}`)
        .join(',');
      sig += `${getEventKey(c)}:${c.track?.coordinates.length ?? 0}:${c.forecastTrack?.coordinates.length ?? 0}:${mtSig}|`;
    }
    if (sig === lastTrackSignature) {
      return;
    }
    lastTrackSignature = sig;

    const appendSubdividedPolyline = (
      coords: Array<[number, number] | [number, number, number]>,
      colorHex: string,
      trackRadius: number,
      positions: number[],
      colors: number[],
      dists: number[],
      progresses: number[],
    ): void => {
      if (coords.length < 2) return;
      _color.set(colorHex);
      let cumulativeDist = 0;
      const totalSegs = coords.length - 1;

      for (let s = 0; s < totalSegs; s++) {
        const [lngA, latA] = coords[s];
        const [lngB, latB] = coords[s + 1];
        polarToVec3(latA, lngA, trackRadius, _segStart);
        polarToVec3(latB, lngB, trackRadius, _segEnd);

        const chordLen = _segStart.distanceTo(_segEnd);
        const steps = Math.max(1, Math.min(16, Math.ceil(chordLen / 2.2)));

        for (let k = 0; k < steps; k++) {
          const t0 = k / steps;
          const t1 = (k + 1) / steps;
          _segA.lerpVectors(_segStart, _segEnd, t0).normalize().multiplyScalar(trackRadius);
          _segB.lerpVectors(_segStart, _segEnd, t1).normalize().multiplyScalar(trackRadius);

          const subLen = _segA.distanceTo(_segB);
          const p0 = (s + t0) / totalSegs;
          const p1 = (s + t1) / totalSegs;

          positions.push(_segA.x, _segA.y, _segA.z, _segB.x, _segB.y, _segB.z);
          colors.push(_color.r, _color.g, _color.b, _color.r, _color.g, _color.b);
          dists.push(cumulativeDist, cumulativeDist + subLen);
          progresses.push(p0, p1);
          cumulativeDist += subLen;
        }
      }
    };

    const uploadLineSegments = (
      geom: THREE.BufferGeometry,
      mesh: THREE.LineSegments,
      positions: number[],
      colors: number[],
      dists: number[],
      progresses: number[],
    ): void => {
      if (positions.length === 0) {
        mesh.visible = false;
        geom.setAttribute('position', new THREE.Float32BufferAttribute([], 3));
        return;
      }
      geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geom.setAttribute('aColor', new THREE.Float32BufferAttribute(colors, 3));
      geom.setAttribute('aDist', new THREE.Float32BufferAttribute(dists, 1));
      geom.setAttribute('aProgress', new THREE.Float32BufferAttribute(progresses, 1));
      geom.computeBoundingSphere();
      mesh.visible = true;
    };

    const buildLineSegmentsGeometry = (
      geom: THREE.BufferGeometry,
      mesh: THREE.LineSegments,
      isForecast: boolean,
    ): void => {
      const positions: number[] = [];
      const colors: number[] = [];
      const dists: number[] = [];
      const progresses: number[] = [];
      const trackRadius = globeRadius + (isForecast ? 1.12 : 1.06);

      for (let i = 0; i < cyclones.length; i++) {
        const ev = cyclones[i];
        const line = isForecast ? ev.forecastTrack : ev.track;
        if (!line || line.coordinates.length < 2) continue;
        appendSubdividedPolyline(
          line.coordinates,
          isForecast ? '#f8fafc' : getSeverityColor(ev.severity),
          trackRadius,
          positions,
          colors,
          dists,
          progresses,
        );
      }

      uploadLineSegments(geom, mesh, positions, colors, dists, progresses);
    };

    const buildModelTracksGeometry = (): void => {
      const positions: number[] = [];
      const colors: number[] = [];
      const dists: number[] = [];
      const progresses: number[] = [];

      const modelLifts: Record<string, number> = {
        gfs: 1.16,
        ifs: 1.2,
        aifs: 1.24,
      };

      for (let i = 0; i < cyclones.length; i++) {
        const ev = cyclones[i];
        const modelTracks = ev.props?.modelTracks;
        if (!modelTracks || modelTracks.length === 0) continue;

        for (const mt of modelTracks) {
          if (!mt.points || mt.points.length < 2) continue;
          const desc = WEATHER_MODEL_CATALOG[mt.model];
          const colorHex = desc?.color ?? '#38bdf8';
          const radius = globeRadius + (modelLifts[mt.model] ?? 1.18);
          const coords: Array<[number, number]> = mt.points.map((pt) => [pt.lon, pt.lat]);
          appendSubdividedPolyline(coords, colorHex, radius, positions, colors, dists, progresses);
        }
      }

      uploadLineSegments(modelTrackGeom, modelTrackLines, positions, colors, dists, progresses);
    };

    buildLineSegmentsGeometry(pastTrackGeom, pastTrackLines, false);
    buildLineSegmentsGeometry(forecastTrackGeom, forecastTrackLines, true);
    buildModelTracksGeometry();
  }

  return {
    group,
    uniforms,

    setEvents(events: SerializedEvent[]): void {
      const nowMs = Date.now();

      for (const bucket of buckets.values()) {
        bucket.length = 0;
      }
      for (let i = 0; i < events.length; i++) {
        const ev = events[i];
        const bucket = buckets.get(ev.type) ?? buckets.get('other');
        bucket?.push(ev);
      }

      activeRayMeshes.length = 0;
      totalActiveInstances = 0;

      for (const type of EVENT_TYPES) {
        const list = buckets.get(type)!;
        let layer = layers.get(type)!;

        if (list.length === 0) {
          if (layer.mesh.count !== 0 || layer.mesh.visible) {
            layer.mesh.count = 0;
            layer.mesh.visible = false;
            layer.events = [];
            layer.fingerprints = [];
          }
          continue;
        }

        // Diff by event ID + visual fingerprint; skip GPU upload completely when unchanged
        let identical = list.length === layer.fingerprints.length;
        const nextFingerprints = new Array<string>(list.length);
        for (let i = 0; i < list.length; i++) {
          const fp = buildEventFingerprint(list[i]);
          nextFingerprints[i] = fp;
          if (identical && fp !== layer.fingerprints[i]) {
            identical = false;
          }
        }

        if (!identical) {
          layer = ensureLayerCapacity(layer, list.length);
          const lift = LAYER_LIFT_BY_TYPE[type] ?? 0.55;

          for (let i = 0; i < list.length; i++) {
            const ev = list[i];
            const [lng, lat] = ev.geometry.coordinates;
            const scale = computeEventVisualScale(ev);

            writeInstanceTransform(lat, lng, lift + ev.severity * 0.06, scale, layer, i);

            _color.set(getSeverityColor(ev.severity));
            const cOff = i * 3;
            layer.colors[cOff] = _color.r;
            layer.colors[cOff + 1] = _color.g;
            layer.colors[cOff + 2] = _color.b;

            computeEventParams(ev, nowMs, layer.params, i * 4);
          }

          layer.mesh.count = list.length;
          layer.mesh.visible = true;
          layer.mesh.instanceMatrix.needsUpdate = true;
          layer.colorAttr.needsUpdate = true;
          layer.paramsAttr.needsUpdate = true;
          layer.events = list.slice();
          layer.fingerprints = nextFingerprints;
        } else {
          layer.mesh.visible = true;
        }

        activeRayMeshes.push(layer.mesh);
        totalActiveInstances += list.length;
      }

      updateCycloneTracks(buckets.get('cyclone') ?? []);
      if (activeForecastTimeMs !== null) {
        refreshCyclonePositionsForTime();
      }
    },

    setVisible(visible: boolean): void {
      group.visible = visible;
    },

    setForecastTime(validTimeMs: number | null): void {
      if (activeForecastTimeMs === validTimeMs) {
        return;
      }
      activeForecastTimeMs = validTimeMs;
      refreshCyclonePositionsForTime();
    },

    setSelectedEvent(event: SerializedEvent | null): void {
      selectedEventRef = event;
      if (!event) {
        uniforms.uHasSelection.value = 0;
        return;
      }
      interpolateCyclonePosition(event, activeForecastTimeMs, _interpLngLat);
      const lift = (LAYER_LIFT_BY_TYPE[event.type] ?? 0.55) + event.severity * 0.06;
      polarToVec3(_interpLngLat[1], _interpLngLat[0], globeRadius + lift, uniforms.uSelectedPos.value);
      uniforms.uHasSelection.value = 1;
    },

    setReducedMotion(reduced: boolean): void {
      uniforms.uReducedMotion.value = reduced ? 1.0 : 0.0;
    },

    updateFrame(deltaSeconds: number, camera: THREE.Camera): void {
      if (uniforms.uReducedMotion.value < 0.5) {
        uniforms.uTime.value += deltaSeconds;
      }
      uniforms.uCameraPos.value.copy(camera.position);
      uniforms.uCameraDist.value = camera.position.length();
    },

    pickEventAt(
      clientX: number,
      clientY: number,
      viewportWidth: number,
      viewportHeight: number,
      camera: THREE.Camera,
    ): SerializedEvent | null {
      if (!group.visible || activeRayMeshes.length === 0 || viewportWidth <= 0 || viewportHeight <= 0) {
        return null;
      }

      _ndc.set((clientX / viewportWidth) * 2 - 1, -(clientY / viewportHeight) * 2 + 1);
      _raycaster.setFromCamera(_ndc, camera);

      _intersections.length = 0;
      _raycaster.intersectObjects(activeRayMeshes, false, _intersections);
      if (_intersections.length === 0) {
        return null;
      }

      const camDist = camera.position.length();
      _camDir.copy(camera.position).normalize();
      const horizonLimit = globeRadius / Math.max(camDist, globeRadius + 1) - 0.05;

      for (let i = 0; i < _intersections.length; i++) {
        const hit = _intersections[i];
        const instanceId = hit.instanceId;
        if (instanceId === undefined) {
          continue;
        }
        const layer = meshToLayer.get(hit.object);
        if (!layer || instanceId >= layer.events.length) {
          continue;
        }

        const cOff = instanceId * 3;
        _hitCenter
          .set(layer.centers[cOff], layer.centers[cOff + 1], layer.centers[cOff + 2])
          .normalize();

        // Reject hits hidden behind the horizon so far-side events are never hoverable/clickable
        if (_hitCenter.dot(_camDir) < horizonLimit) {
          continue;
        }

        return layer.events[instanceId];
      }

      return null;
    },

    getLayerStats(): HazardLayerStats {
      const altRatio = Math.max(
        0,
        (uniforms.uCameraDist.value - globeRadius) / Math.max(globeRadius, 1),
      );
      const t = Math.max(0, Math.min(1, (altRatio - 2.25) / (3.65 - 2.25)));
      const smooth = t * t * (3 - 2 * t);
      const lodPercent = Math.round((1 - smooth) * 100);

      return {
        totalInstances: totalActiveInstances,
        activeLayers:
          activeRayMeshes.length +
          (pastTrackLines.visible ? 1 : 0) +
          (forecastTrackLines.visible ? 1 : 0) +
          (modelTrackLines.visible ? 1 : 0),
        lodPercent,
      };
    },

    dispose(): void {
      for (const layer of layers.values()) {
        group.remove(layer.mesh);
        layer.mesh.geometry.dispose();
        layer.material.dispose();
        layer.mesh.dispose();
      }
      layers.clear();
      group.remove(pastTrackLines);
      group.remove(forecastTrackLines);
      group.remove(modelTrackLines);
      pastTrackGeom.dispose();
      pastTrackMat.dispose();
      forecastTrackGeom.dispose();
      forecastTrackMat.dispose();
      modelTrackGeom.dispose();
      modelTrackMat.dispose();
    },
  };
}
