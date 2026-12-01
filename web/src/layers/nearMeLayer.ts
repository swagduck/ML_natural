import * as THREE from 'three';
import { polarToVec3 } from './hazardLayerManager';
import { destinationPoint, EARTH_RADIUS_KM } from '../near/geo';
import type { UserLocation } from '../near/locationStore';
import type { NearbyHazard } from '../near/relevanceEngine';

const RING_SEGMENTS = 128;
const ACCURACY_SEGMENTS = 96;
const MAX_CONNECTOR_ARCS = 28;
const ARC_SEGMENTS = 20;

// Pre-allocated capacity for 1 marker quad + 1 radius ring + 1 accuracy ring + up to 28 arcs
// Marker: 4 verts, 6 indices
// Radius ring: (128+1)*2 = 258 verts, 128*6 = 768 indices
// Accuracy ring: (96+1)*2 = 194 verts, 96*6 = 576 indices
// Arcs: 28 * (20+1)*2 = 1176 verts, 28 * 20*6 = 3360 indices
const MAX_VERTICES = 2048;
const MAX_INDICES = 5200;

const NEAR_VERTEX_SHADER = /* glsl */ `
  attribute vec2 aUv;
  attribute vec3 aColor;
  attribute float aKind; // 0 = You marker, 1 = Radius ring, 2 = Accuracy ring, 3 = Hazard connector arc

  uniform vec3 uCameraPos;
  uniform float uGlobeRadius;

  varying vec2 vUv;
  varying vec3 vColor;
  varying float vKind;
  varying float vVis;

  void main() {
    vUv = aUv;
    vColor = aColor;
    vKind = aKind;

    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    float camDist = length(uCameraPos);
    vec3 camDir = uCameraPos / max(camDist, 0.001);
    vec3 nDir = normalize(worldPos.xyz);
    // Exact geometric horizon occlusion matching hazardShaders.ts so far-side geometry stays hidden
    float horizonLimit = (uGlobeRadius / max(camDist, uGlobeRadius + 1.0)) - 0.02;
    vVis = smoothstep(horizonLimit - 0.04, horizonLimit + 0.06, dot(nDir, camDir));

    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const NEAR_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uReducedMotion;

  varying vec2 vUv;
  varying vec3 vColor;
  varying float vKind;
  varying float vVis;

  void main() {
    if (vVis < 0.01) discard;

    float alpha = 0.0;
    vec3 col = vColor;

    if (vKind < 0.5) {
      // Kind 0: Pulsing "You" location marker (crisp white core + cyan ring + animated pulse)
      vec2 p = vUv * 2.0 - 1.0;
      float r = length(p);
      if (r > 1.0) discard;

      float core = 1.0 - smoothstep(0.16, 0.26, r);
      float ringBorder = smoothstep(0.22, 0.28, r) * (1.0 - smoothstep(0.32, 0.40, r));
      float outerHalo = smoothstep(0.36, 0.50, r) * (1.0 - smoothstep(0.50, 0.72, r)) * 0.45;

      float pulse = 0.0;
      if (uReducedMotion < 0.5) {
        float phase = fract(uTime * 0.55);
        float pulseR = mix(0.28, 0.96, phase);
        float band = 1.0 - smoothstep(0.0, 0.11, abs(r - pulseR));
        pulse = band * (1.0 - phase) * 0.9;
      } else {
        float staticRing = 1.0 - smoothstep(0.0, 0.07, abs(r - 0.72));
        pulse = staticRing * 0.55;
      }

      col = mix(vColor, vec3(1.0), core * 0.92 + ringBorder * 0.25);
      alpha = clamp(core + ringBorder * 0.95 + outerHalo + pulse, 0.0, 1.0);
    } else if (vKind < 1.5) {
      // Kind 1: Search radius ring on Earth surface (crisp bright line + soft glow)
      float crossDist = abs(vUv.y - 0.5) * 2.0;
      float lineCore = 1.0 - smoothstep(0.18, 0.55, crossDist);
      float glow = (1.0 - smoothstep(0.35, 1.0, crossDist)) * 0.35;
      float dash = 0.85 + 0.15 * sin(vUv.x * 62.83185 - uTime * (1.0 - uReducedMotion) * 1.4);
      alpha = (lineCore * 0.92 + glow) * dash;
    } else if (vKind < 2.5) {
      // Kind 2: Geolocation accuracy circle (dashed translucent sky/amber ring)
      float crossDist = abs(vUv.y - 0.5) * 2.0;
      float lineCore = 1.0 - smoothstep(0.15, 0.65, crossDist);
      float dashWave = step(0.42, fract(vUv.x * 32.0));
      alpha = lineCore * mix(0.22, 0.78, dashWave);
    } else {
      // Kind 3: Thin connecting lines from "You" to Close / Watch hazards
      float crossDist = abs(vUv.y - 0.5) * 2.0;
      float lineCore = 1.0 - smoothstep(0.15, 0.7, crossDist);
      float endFade = smoothstep(0.0, 0.06, vUv.x) * (1.0 - smoothstep(0.94, 1.0, vUv.x));
      float flow = uReducedMotion < 0.5
        ? (0.68 + 0.32 * sin(vUv.x * 24.0 - uTime * 3.5))
        : 0.85;
      alpha = lineCore * endFade * flow * 0.92;
    }

    alpha *= vVis;
    if (alpha < 0.01) discard;
    gl_FragColor = vec4(col, alpha);
  }
`;

export interface NearMeGlobeLayer {
  mesh: THREE.Mesh;
  updateState(
    location: UserLocation | null,
    radiusKm: number,
    hazards: readonly NearbyHazard[],
  ): void;
  updateFrame(deltaSec: number, camera: THREE.Camera): void;
  setReducedMotion(reduced: boolean): void;
  isActive(): boolean;
  dispose(): void;
}

const COLOR_YOU: [number, number, number] = [0.22, 0.86, 0.98]; // Bright cyan
const COLOR_RADIUS: [number, number, number] = [0.35, 0.82, 1.0]; // Sky cyan
const COLOR_ACCURACY: [number, number, number] = [0.98, 0.78, 0.32]; // Soft amber
const COLOR_CLOSE: [number, number, number] = [0.98, 0.32, 0.34]; // Alert red
const COLOR_WATCH: [number, number, number] = [0.98, 0.68, 0.16]; // Watch amber

/**
 * Single-draw-call GPU layer for the "Near me" feature:
 * renders the pulsing "You" marker, surface search radius ring, optional large
 * geolocation accuracy ring, and thin connecting arcs to Close/Watch hazards
 * inside ONE pre-allocated BufferGeometry (at most +1 WebGL draw call, 0 per-frame allocations).
 */
export function createNearMeGlobeLayer(globeRadius: number): NearMeGlobeLayer {
  const positions = new Float32Array(MAX_VERTICES * 3);
  const uvs = new Float32Array(MAX_VERTICES * 2);
  const colors = new Float32Array(MAX_VERTICES * 3);
  const kinds = new Float32Array(MAX_VERTICES);
  const indices = new Uint16Array(MAX_INDICES);

  const geometry = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(positions, 3);
  const uvAttr = new THREE.BufferAttribute(uvs, 2);
  const colorAttr = new THREE.BufferAttribute(colors, 3);
  const kindAttr = new THREE.BufferAttribute(kinds, 1);
  const indexAttr = new THREE.BufferAttribute(indices, 1);

  posAttr.setUsage(THREE.DynamicDrawUsage);
  uvAttr.setUsage(THREE.DynamicDrawUsage);
  colorAttr.setUsage(THREE.DynamicDrawUsage);
  kindAttr.setUsage(THREE.DynamicDrawUsage);
  indexAttr.setUsage(THREE.DynamicDrawUsage);

  geometry.setAttribute('position', posAttr);
  geometry.setAttribute('aUv', uvAttr);
  geometry.setAttribute('aColor', colorAttr);
  geometry.setAttribute('aKind', kindAttr);
  geometry.setIndex(indexAttr);
  geometry.setDrawRange(0, 0);
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), globeRadius + 25);

  const uniforms = {
    uTime: { value: 0 },
    uReducedMotion: { value: 0 },
    uCameraPos: { value: new THREE.Vector3(0, 0, globeRadius * 3) },
    uGlobeRadius: { value: globeRadius },
  };

  const material = new THREE.ShaderMaterial({
    vertexShader: NEAR_VERTEX_SHADER,
    fragmentShader: NEAR_FRAGMENT_SHADER,
    uniforms,
    transparent: true,
    depthTest: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'near-me-globe-layer';
  mesh.frustumCulled = false;
  mesh.visible = false;
  mesh.renderOrder = 7; // Above weather shells (0..2) and hazard decals (4..6)

  // Reusable scratch vectors (zero allocations on state rebuild or per frame)
  const _center = new THREE.Vector3();
  const _normal = new THREE.Vector3();
  const _up = new THREE.Vector3(0, 1, 0);
  const _altUp = new THREE.Vector3(1, 0, 0);
  const _east = new THREE.Vector3();
  const _north = new THREE.Vector3();
  const _ptA = new THREE.Vector3();
  const _ptB = new THREE.Vector3();
  const _ptC = new THREE.Vector3();
  const _tangent = new THREE.Vector3();
  const _side = new THREE.Vector3();
  const _startDir = new THREE.Vector3();
  const _endDir = new THREE.Vector3();
  const _interpDir = new THREE.Vector3();

  let active = false;
  let vCursor = 0;
  let iCursor = 0;

  function pushVertex(
    x: number,
    y: number,
    z: number,
    u: number,
    v: number,
    col: readonly [number, number, number],
    kind: number,
  ): number {
    const idx = vCursor++;
    positions[idx * 3] = x;
    positions[idx * 3 + 1] = y;
    positions[idx * 3 + 2] = z;
    uvs[idx * 2] = u;
    uvs[idx * 2 + 1] = v;
    colors[idx * 3] = col[0];
    colors[idx * 3 + 1] = col[1];
    colors[idx * 3 + 2] = col[2];
    kinds[idx] = kind;
    return idx;
  }

  function pushTri(a: number, b: number, c: number): void {
    indices[iCursor++] = a;
    indices[iCursor++] = b;
    indices[iCursor++] = c;
  }

  function addYouMarker(lat: number, lon: number): void {
    const r = globeRadius + 2.18;
    polarToVec3(lat, lon, r, _center);
    _normal.copy(_center).normalize();
    const refUp = Math.abs(_normal.y) > 0.95 ? _altUp : _up;
    _east.crossVectors(refUp, _normal).normalize();
    _north.crossVectors(_normal, _east).normalize();

    const halfSize = globeRadius * 0.036; // Crisp visible badge (~3.6 units)

    const v0 = pushVertex(
      _center.x - _east.x * halfSize - _north.x * halfSize,
      _center.y - _east.y * halfSize - _north.y * halfSize,
      _center.z - _east.z * halfSize - _north.z * halfSize,
      0, 0, COLOR_YOU, 0,
    );
    const v1 = pushVertex(
      _center.x + _east.x * halfSize - _north.x * halfSize,
      _center.y + _east.y * halfSize - _north.y * halfSize,
      _center.z + _east.z * halfSize - _north.z * halfSize,
      1, 0, COLOR_YOU, 0,
    );
    const v2 = pushVertex(
      _center.x + _east.x * halfSize + _north.x * halfSize,
      _center.y + _east.y * halfSize + _north.y * halfSize,
      _center.z + _east.z * halfSize + _north.z * halfSize,
      1, 1, COLOR_YOU, 0,
    );
    const v3 = pushVertex(
      _center.x - _east.x * halfSize + _north.x * halfSize,
      _center.y - _east.y * halfSize + _north.y * halfSize,
      _center.z - _east.z * halfSize + _north.z * halfSize,
      0, 1, COLOR_YOU, 0,
    );

    pushTri(v0, v1, v2);
    pushTri(v0, v2, v3);
  }

  function addGeodesicRing(
    centerLat: number,
    centerLon: number,
    distKm: number,
    segments: number,
    halfWidth: number,
    lift: number,
    col: readonly [number, number, number],
    kind: number,
  ): void {
    const r = globeRadius + lift;
    const clampedDist = Math.max(5, Math.min(EARTH_RADIUS_KM * 2.8, distKm));
    const baseVertex = vCursor;

    // Precompute ring points along exact spherical geodesic circle
    for (let s = 0; s <= segments; s++) {
      const frac = s / segments;
      const bearing = frac * 360;
      const [lat, lon] = destinationPoint(centerLat, centerLon, bearing, clampedDist);
      polarToVec3(lat, lon, r, _ptA);

      // Compute outward radial direction tangent to the sphere (from ring center to ring point)
      const [latInner, lonInner] = destinationPoint(
        centerLat,
        centerLon,
        bearing,
        Math.max(0.5, clampedDist - 12),
      );
      polarToVec3(latInner, lonInner, r, _ptB);
      _side.subVectors(_ptA, _ptB);
      // Orthogonalize against surface normal
      _normal.copy(_ptA).normalize();
      _side.addScaledVector(_normal, -_side.dot(_normal));
      if (_side.lengthSq() < 1e-8) {
        _side.set(1, 0, 0);
      } else {
        _side.normalize();
      }

      pushVertex(
        _ptA.x - _side.x * halfWidth,
        _ptA.y - _side.y * halfWidth,
        _ptA.z - _side.z * halfWidth,
        frac, 0, col, kind,
      );
      pushVertex(
        _ptA.x + _side.x * halfWidth,
        _ptA.y + _side.y * halfWidth,
        _ptA.z + _side.z * halfWidth,
        frac, 1, col, kind,
      );

      if (s < segments) {
        const i0 = baseVertex + s * 2;
        const i1 = i0 + 1;
        const i2 = i0 + 2;
        const i3 = i0 + 3;
        pushTri(i0, i2, i1);
        pushTri(i1, i2, i3);
      }
    }
  }

  function addConnectorArc(
    lat1: number,
    lon1: number,
    lat2: number,
    lon2: number,
    col: readonly [number, number, number],
  ): void {
    polarToVec3(lat1, lon1, 1, _startDir);
    polarToVec3(lat2, lon2, 1, _endDir);

    const dot = Math.max(-1, Math.min(1, _startDir.dot(_endDir)));
    const omega = Math.acos(dot);
    if (omega < 0.002) return;

    const sinOmega = Math.sin(omega);
    const baseR = globeRadius + 2.06;
    const archPeak = Math.min(2.6, omega * globeRadius * 0.14);
    const halfWidth = globeRadius * 0.0036;
    const baseVertex = vCursor;

    for (let s = 0; s <= ARC_SEGMENTS; s++) {
      const t = s / ARC_SEGMENTS;
      const w0 = Math.sin((1 - t) * omega) / sinOmega;
      const w1 = Math.sin(t * omega) / sinOmega;
      _interpDir
        .set(
          _startDir.x * w0 + _endDir.x * w1,
          _startDir.y * w0 + _endDir.y * w1,
          _startDir.z * w0 + _endDir.z * w1,
        )
        .normalize();

      const r = baseR + Math.sin(t * Math.PI) * archPeak;
      _ptC.copy(_interpDir).multiplyScalar(r);

      // Tangent along arc via small forward step
      const tNext = Math.min(1, t + 0.02);
      const tPrev = Math.max(0, t - 0.02);
      const wn0 = Math.sin((1 - tNext) * omega) / sinOmega;
      const wn1 = Math.sin(tNext * omega) / sinOmega;
      const wp0 = Math.sin((1 - tPrev) * omega) / sinOmega;
      const wp1 = Math.sin(tPrev * omega) / sinOmega;
      _tangent.set(
        (_startDir.x * wn0 + _endDir.x * wn1) - (_startDir.x * wp0 + _endDir.x * wp1),
        (_startDir.y * wn0 + _endDir.y * wn1) - (_startDir.y * wp0 + _endDir.y * wp1),
        (_startDir.z * wn0 + _endDir.z * wn1) - (_startDir.z * wp0 + _endDir.z * wp1),
      );
      _side.crossVectors(_interpDir, _tangent);
      if (_side.lengthSq() < 1e-10) {
        _side.set(0, 1, 0);
      } else {
        _side.normalize();
      }

      pushVertex(
        _ptC.x - _side.x * halfWidth,
        _ptC.y - _side.y * halfWidth,
        _ptC.z - _side.z * halfWidth,
        t, 0, col, 3,
      );
      pushVertex(
        _ptC.x + _side.x * halfWidth,
        _ptC.y + _side.y * halfWidth,
        _ptC.z + _side.z * halfWidth,
        t, 1, col, 3,
      );

      if (s < ARC_SEGMENTS) {
        const i0 = baseVertex + s * 2;
        const i1 = i0 + 1;
        const i2 = i0 + 2;
        const i3 = i0 + 3;
        pushTri(i0, i2, i1);
        pushTri(i1, i2, i3);
      }
    }
  }

  return {
    mesh,

    updateState(
      location: UserLocation | null,
      radiusKm: number,
      hazards: readonly NearbyHazard[],
    ): void {
      if (!location) {
        active = false;
        mesh.visible = false;
        geometry.setDrawRange(0, 0);
        return;
      }

      vCursor = 0;
      iCursor = 0;

      // 1. Pulsing "You" location marker
      addYouMarker(location.lat, location.lon);

      // 2. Search radius geodesic ring on surface (above weather shells)
      const ringHalfW = globeRadius * 0.0055;
      addGeodesicRing(
        location.lat,
        location.lon,
        radiusKm,
        RING_SEGMENTS,
        ringHalfW,
        2.04,
        COLOR_RADIUS,
        1,
      );

      // 3. Large geolocation accuracy circle (shown when reported accuracy >= 10 km)
      const accKm =
        typeof location.accuracyMeters === 'number' ? location.accuracyMeters / 1000 : 0;
      if (accKm >= 10) {
        addGeodesicRing(
          location.lat,
          location.lon,
          accKm,
          ACCURACY_SEGMENTS,
          globeRadius * 0.0045,
          2.08,
          COLOR_ACCURACY,
          2,
        );
      }

      // 4. Thin connecting arcs to Close and Watch hazards only (capped for predictable memory)
      let arcCount = 0;
      for (let i = 0; i < hazards.length && arcCount < MAX_CONNECTOR_ARCS; i++) {
        const h = hazards[i];
        if (h.level !== 'close' && h.level !== 'watch') continue;
        const [evLon, evLat] = h.event.geometry.coordinates;
        addConnectorArc(
          location.lat,
          location.lon,
          evLat,
          evLon,
          h.level === 'close' ? COLOR_CLOSE : COLOR_WATCH,
        );
        arcCount++;
      }

      posAttr.needsUpdate = true;
      uvAttr.needsUpdate = true;
      colorAttr.needsUpdate = true;
      kindAttr.needsUpdate = true;
      indexAttr.needsUpdate = true;
      geometry.setDrawRange(0, iCursor);

      active = iCursor > 0;
      mesh.visible = active;
    },

    updateFrame(deltaSec: number, camera: THREE.Camera): void {
      if (!active) return;
      uniforms.uTime.value += deltaSec;
      uniforms.uCameraPos.value.copy(camera.position);
    },

    setReducedMotion(reduced: boolean): void {
      uniforms.uReducedMotion.value = reduced ? 1.0 : 0.0;
    },

    isActive: () => active,

    dispose(): void {
      geometry.dispose();
      material.dispose();
    },
  };
}
