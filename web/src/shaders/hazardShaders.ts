import * as THREE from 'three';
import type { EventType } from '@disaster-globe/shared';

export interface SharedHazardUniforms {
  [uniform: string]: THREE.IUniform<unknown>;
  uTime: THREE.IUniform<number>;
  uCameraPos: THREE.IUniform<THREE.Vector3>;
  uCameraDist: THREE.IUniform<number>;
  uGlobeRadius: THREE.IUniform<number>;
  uReducedMotion: THREE.IUniform<number>;
  uSelectedPos: THREE.IUniform<THREE.Vector3>;
  uHasSelection: THREE.IUniform<number>;
}

export function createSharedHazardUniforms(globeRadius: number): SharedHazardUniforms {
  return {
    uTime: { value: 0 },
    uCameraPos: { value: new THREE.Vector3(0, 0, globeRadius * 3.35) },
    uCameraDist: { value: globeRadius * 3.35 },
    uGlobeRadius: { value: globeRadius },
    uReducedMotion: { value: 0 },
    uSelectedPos: { value: new THREE.Vector3(0, 0, 0) },
    uHasSelection: { value: 0 },
  };
}

/**
 * Shared vertex shader for all instanced hazard layers:
 * - Reads per-instance color (aColor) and packed parameters (aParams)
 * - Reads per-vertex part tag (aPart: 0 = surface quad, 1 = vertical rising plume/flame)
 * - Performs exact GPU horizon culling (collapsing far-side instances before rasterization)
 * - Computes smooth zoom LOD factor (vLodDetail: 0 zoomed far out -> 1 full animation up close)
 * - Detects selected instance for crisp ring highlight without buffer rebuilds
 */
const HAZARD_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aColor;
  attribute vec4 aParams;
  attribute float aPart;

  uniform float uTime;
  uniform vec3 uCameraPos;
  uniform float uCameraDist;
  uniform float uGlobeRadius;
  uniform float uReducedMotion;
  uniform vec3 uSelectedPos;
  uniform float uHasSelection;

  varying vec2 vUv;
  varying vec3 vColor;
  varying vec4 vParams;
  varying float vPart;
  varying float vHorizonFade;
  varying float vLodDetail;
  varying float vSelected;

  void main() {
    vUv = uv;
    vColor = aColor;
    vParams = aParams;
    vPart = aPart;

    // Extract instance surface center from instanceMatrix translation column
    vec3 instanceCenter = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
    vec3 surfaceNormal = normalize(instanceCenter);
    vec3 camDir = normalize(uCameraPos);

    // Exact sphere horizon culling with small grace margin for smooth limb fade
    float horizonCos = dot(surfaceNormal, camDir);
    float horizonLimit = (uGlobeRadius / max(uCameraDist, uGlobeRadius + 1.0)) - 0.05;

    if (horizonCos < horizonLimit) {
      vHorizonFade = 0.0;
      vLodDetail = 0.0;
      vSelected = 0.0;
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vHorizonFade = smoothstep(horizonLimit, horizonLimit + 0.14, horizonCos);

    // Smooth zoom LOD: full animation up close/mid-range, simplified clean markers when zoomed far out
    float altRatio = max(0.0, (uCameraDist - uGlobeRadius) / max(uGlobeRadius, 1.0));
    vLodDetail = 1.0 - smoothstep(2.25, 3.65, altRatio);

    // Selection highlight check (zero buffer mutation needed)
    float selDist = length(instanceCenter - uSelectedPos);
    vSelected = uHasSelection * (1.0 - smoothstep(0.25, 0.9, selDist));

    // Gentle distance-compensated scale so markers remain legible zoomed out and crisp up close
    float zoomScale = pow(clamp(altRatio / 2.1, 0.48, 1.42), 0.34);

    // Simplify vertical plume/flame height when zoomed far out
    vec3 localPos = position;
    if (aPart > 0.5) {
      float verticalScale = mix(0.25, 1.0, vLodDetail);
      localPos.z *= verticalScale;
    }
    localPos *= zoomScale;

    vec4 worldPos = modelMatrix * instanceMatrix * vec4(localPos, 1.0);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

/**
 * Shared GLSL noise, Voronoi, selection-halo, and zoomed-out LOD beacon helpers.
 */
const GLSL_COMMON_HELPERS = /* glsl */ `
  uniform float uTime;
  uniform float uReducedMotion;

  varying vec2 vUv;
  varying vec3 vColor;
  varying vec4 vParams;
  varying float vPart;
  varying float vHorizonFade;
  varying float vLodDetail;
  varying float vSelected;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
  }

  float noise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float fbm(vec2 p) {
    float value = 0.0;
    float amp = 0.52;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 4; i++) {
      value += amp * noise2D(p);
      p = rot * p * 2.04 + vec2(1.7, 9.2);
      amp *= 0.5;
    }
    return value;
  }

  // Computes distance to nearest Voronoi cell border (for drought cracked earth)
  float voronoiEdge(vec2 x) {
    vec2 n = floor(x);
    vec2 f = fract(x);
    float md1 = 8.0;
    float md2 = 8.0;
    for (int j = -1; j <= 1; j++) {
      for (int i = -1; i <= 1; i++) {
        vec2 g = vec2(float(i), float(j));
        vec2 o = hash22(n + g);
        vec2 r = g + o - f;
        float d = dot(r, r);
        if (d < md1) {
          md2 = md1;
          md1 = d;
        } else if (d < md2) {
          md2 = d;
        }
      }
    }
    return sqrt(md2) - sqrt(md1);
  }

  // Simplified zoomed-out luminous beacon used for LOD far view
  vec4 renderSimpleBeacon(vec2 p, float sev) {
    float r = length(p);
    float core = smoothstep(0.32, 0.04, r);
    float halo = exp(-r * 3.4) * (0.55 + 0.35 * sev);
    vec3 col = mix(vColor, vec3(1.0), core * 0.55);
    float a = clamp(core * 0.95 + halo * 0.7, 0.0, 1.0);
    return vec4(col, a);
  }

  vec4 applySelectionAndFade(vec3 col, float alpha, vec2 p, float t) {
    if (vSelected > 0.01 && vPart < 0.5) {
      float r = length(p);
      float selPulse = 0.86 + 0.05 * sin(t * 4.5);
      float ring = exp(-pow((r - selPulse) * 18.0, 2.0));
      col = mix(col, vec3(0.95, 0.99, 1.0), ring * vSelected);
      alpha = max(alpha, ring * 0.95 * vSelected);
    }
    alpha *= vHorizonFade;
    if (alpha < 0.015) discard;
    return vec4(col, alpha);
  }
`;

// 1. EARTHQUAKE: expanding concentric shockwave rings + brief ground-shake pulse for last-hour quakes
const EARTHQUAKE_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float sev = vParams.x;
    float ringCount = max(2.0, vParams.y);
    float speed = max(0.35, vParams.z);
    float isRecent = vParams.w;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    vec4 simple = renderSimpleBeacon(p, sev);
    if (vLodDetail < 0.04) {
      gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
      return;
    }

    // Brief ground-shake pulse for events from the last hour
    vec2 q = p;
    float tremorGlow = 0.0;
    if (isRecent > 0.5 && uReducedMotion < 0.5) {
      float burstWindow = pow(max(0.0, sin(t * 1.15 + sev * 3.0)), 10.0);
      vec2 jitter = vec2(sin(t * 46.0), cos(t * 53.0)) * 0.045 * burstWindow;
      q += jitter;
      tremorGlow = burstWindow * exp(-length(q) * 4.2);
    }

    float r = length(q);
    if (r > 1.02 && vSelected < 0.01) discard;

    // Expanding concentric shockwave rings
    float phase = fract(r * ringCount - t * speed);
    float crest = smoothstep(0.74, 0.94, phase) * (1.0 - smoothstep(0.94, 1.0, phase));
    float trail = pow(phase, 3.0) * 0.28;
    float radialFade = (1.0 - smoothstep(0.65, 1.0, r)) * smoothstep(0.04, 0.14, r);
    float rings = (crest * 1.15 + trail) * radialFade;

    // Luminous epicenter dot
    float core = smoothstep(0.20 + sev * 0.06, 0.02, r);
    float glow = exp(-r * (3.2 - sev * 0.6)) * (0.45 + 0.35 * sev);

    vec3 col = vColor * (1.05 + 0.35 * sev);
    col = mix(col, vec3(1.0, 0.98, 0.94), clamp(core * 0.72 + crest * 0.32 + tremorGlow * 0.85, 0.0, 1.0));
    float alpha = clamp(core * 0.95 + rings * (0.78 + 0.22 * sev) + glow * 0.55 + tremorGlow * 0.6, 0.0, 1.0);

    vec3 finalCol = mix(simple.rgb, col, vLodDetail);
    float finalAlpha = mix(simple.a, alpha, vLodDetail);
    gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
  }
`;

// 2. TROPICAL CYCLONE: rotating spiral-arm cloud with clear eye & hemisphere-correct rotation
const CYCLONE_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float sev = vParams.x;
    float spinSpeed = vParams.y;
    float hemiSign = vParams.z; // +1.0 Northern Hemisphere (CCW), -1.0 Southern Hemisphere (CW)
    float phase = vParams.w;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    vec4 simple = renderSimpleBeacon(p, sev);
    if (vLodDetail < 0.04) {
      gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
      return;
    }

    float r = length(p);
    if (r > 1.02 && vSelected < 0.01) discard;

    float angle = atan(p.y, p.x);
    float rot = t * spinSpeed * hemiSign + phase;

    // Logarithmic spiral arms rotating CCW in north (hemiSign=+1), CW in south (hemiSign=-1)
    float logR = log(max(r, 0.08));
    float spiralAngle = angle - rot + hemiSign * 2.65 * logR;
    float arms = 0.5 + 0.5 * cos(spiralAngle * 2.0);
    float fineArms = 0.5 + 0.5 * cos(spiralAngle * 3.0 + 1.1);

    // Rotated FBM cloud texture
    float c = cos(-rot * 0.55);
    float s = sin(-rot * 0.55);
    vec2 rotP = mat2(c, -s, s, c) * p;
    float cloudNoise = fbm(rotP * 3.4 + vec2(phase * 2.0, -phase));

    // Clear eye carving + luminous eyewall ring
    float eyeMask = smoothstep(0.11, 0.22, r);
    float outerFade = 1.0 - smoothstep(0.45, 0.98, r);
    float eyewall = exp(-pow((r - 0.21) * 14.0, 2.0));

    float spiralDensity = (arms * 0.65 + fineArms * 0.35) * (0.55 + 0.65 * cloudNoise);
    float cloudAlpha = clamp((spiralDensity * 1.15 + eyewall * 0.85) * eyeMask * outerFade, 0.0, 1.0);

    // Cloud body blends crisp storm white with severity-coded eyewall & outer aura
    vec3 cloudWhite = vec3(0.92, 0.96, 1.0);
    vec3 col = mix(vColor * (1.05 + 0.25 * sev), cloudWhite, clamp(spiralDensity * 0.68 + eyewall * 0.35, 0.0, 0.88));
    col += vColor * eyewall * (0.55 + 0.45 * sev);

    float alpha = clamp(cloudAlpha * (0.78 + 0.22 * sev), 0.0, 0.96);

    vec3 finalCol = mix(simple.rgb, col, vLodDetail);
    float finalAlpha = mix(simple.a, alpha, vLodDetail);
    gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
  }
`;

// 3. VOLCANO: pulsating glowing crater + 3D rising drifting ash plume
const VOLCANO_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    float sev = vParams.x;
    float phase = vParams.z;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    if (vPart < 0.5) {
      // Surface-aligned pulsating glowing crater point
      vec2 p = vUv * 2.0 - 1.0;
      vec4 simple = renderSimpleBeacon(p, sev);
      if (vLodDetail < 0.04) {
        gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
        return;
      }

      float r = length(p);
      float pulse = 0.78 + 0.22 * sin(t * 2.6 + phase);
      float vent = smoothstep(0.28, 0.03, r);
      float calderaRing = exp(-pow((r - 0.42 * pulse) * 9.0, 2.0));
      float glow = exp(-r * 2.8) * (0.55 + 0.35 * sev) * pulse;

      vec3 magma = mix(vColor, vec3(1.0, 0.58, 0.16), 0.45);
      vec3 col = mix(magma, vec3(1.0, 0.96, 0.82), vent * 0.78);
      col += vColor * calderaRing * 0.6;
      float alpha = clamp(vent * 0.98 + calderaRing * 0.65 + glow * 0.6, 0.0, 1.0);

      vec3 finalCol = mix(simple.rgb, col, vLodDetail);
      float finalAlpha = mix(simple.a, alpha, vLodDetail);
      gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
      return;
    }

    // Crossed vertical billboard: rising drifting ash plume
    if (vLodDetail < 0.08) discard;

    float h = vUv.y; // 0 at crater vent -> 1 at top of plume
    float drift = sin(h * 3.1 - t * 1.15 + phase) * 0.18 * h + 0.16 * h * h;
    float x = (vUv.x * 2.0 - 1.0) - drift;

    // Plume widens smoothly as it rises into the atmosphere
    float halfWidth = mix(0.22, 0.72, pow(h, 0.75));
    float radial = abs(x) / max(halfWidth, 0.05);
    float shapeMask = (1.0 - smoothstep(0.35, 1.0, radial)) * smoothstep(0.0, 0.12, h) * (1.0 - smoothstep(0.68, 1.0, h));

    float smoke = fbm(vec2(x * 3.2, h * 3.8 - t * 0.55 + phase));
    float density = smoothstep(0.26, 0.76, smoke) * shapeMask;

    // Hot lava reflection at base transitioning to smoky volcanic ash above
    float baseHeat = exp(-h * 5.2);
    vec3 ashColor = mix(vec3(0.42, 0.44, 0.48), vec3(0.72, 0.68, 0.66), smoke);
    vec3 col = mix(ashColor, mix(vColor, vec3(1.0, 0.5, 0.15), 0.5), baseHeat * 0.92);
    float alpha = clamp(density * (0.72 + 0.25 * sev) * vLodDetail, 0.0, 0.9);

    gl_FragColor = applySelectionAndFade(col, alpha, vec2(0.0), t);
  }
`;

// 4. WILDFIRE: flickering flame sprite + rising embers; orange -> red shift with severity
const WILDFIRE_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    float sev = vParams.x;
    float phase = vParams.z;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    // Severity drives shift from warm amber-orange toward deep crimson-red
    vec3 firePrimary = mix(vec3(1.0, 0.56, 0.10), vec3(0.95, 0.16, 0.12), sev);
    vec3 fireTint = mix(firePrimary, vColor, 0.45);

    if (vPart < 0.5) {
      // Glowing ember base patch
      vec2 p = vUv * 2.0 - 1.0;
      vec4 simple = renderSimpleBeacon(p, sev);
      if (vLodDetail < 0.04) {
        gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
        return;
      }

      float r = length(p);
      float flicker = 0.85 + 0.15 * sin(t * 8.5 + phase * 6.0);
      float baseGlow = exp(-r * 2.9) * flicker * (0.62 + 0.35 * sev);
      float core = smoothstep(0.26, 0.02, r);
      vec3 col = mix(fireTint, vec3(1.0, 0.92, 0.6), core * 0.7);
      float alpha = clamp(baseGlow * 0.8 + core * 0.85, 0.0, 1.0);

      vec3 finalCol = mix(simple.rgb, col, vLodDetail);
      float finalAlpha = mix(simple.a, alpha, vLodDetail);
      gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
      return;
    }

    // Crossed vertical flame sprite + rising embers
    if (vLodDetail < 0.08) discard;

    float h = vUv.y;
    float sway = sin(h * 7.5 - t * 6.2 + phase) * 0.14 * h;
    float x = (vUv.x * 2.0 - 1.0) + sway;

    float turb = fbm(vec2(x * 3.8, h * 4.5 - t * 2.8 + phase));
    // Teardrop flame profile
    float flameWidth = (1.0 - smoothstep(0.05, 0.78, h)) * (0.48 + 0.25 * turb);
    float flameDist = abs(x) / max(flameWidth, 0.02);
    float flameMask = (1.0 - smoothstep(0.35, 1.0, flameDist)) * smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(0.55, 0.82, h));

    // Inner incandescent yellow-white flame core
    float innerCore = (1.0 - smoothstep(0.0, 0.5, flameDist)) * (1.0 - smoothstep(0.0, 0.48, h));

    // Rising glowing embers above the flame
    vec2 emberGrid = vec2(x * 5.0, h * 5.0 - t * 1.9 + phase * 3.0);
    vec2 eId = floor(emberGrid);
    vec2 eF = fract(emberGrid) - 0.5;
    vec2 eOff = (hash22(eId) - 0.5) * 0.55;
    float eDist = length(eF - eOff);
    float ember = smoothstep(0.16, 0.03, eDist) * step(0.58, hash21(eId + 7.1)) * smoothstep(0.25, 0.55, h) * (1.0 - smoothstep(0.8, 1.0, h)) * (1.0 - smoothstep(0.4, 0.9, abs(x)));

    vec3 col = mix(fireTint, vec3(1.0, 0.96, 0.72), clamp(innerCore * 0.9 + ember * 0.85, 0.0, 1.0));
    float alpha = clamp((flameMask * 0.92 + ember * 0.95) * (0.78 + 0.22 * sev) * vLodDetail, 0.0, 0.98);

    gl_FragColor = applySelectionAndFade(col, alpha, vec2(0.0), t);
  }
`;

// 5. FLOOD: expanding translucent blue water ripple with soft wavy edge
const FLOOD_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float sev = vParams.x;
    float phase = vParams.z;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    vec4 simple = renderSimpleBeacon(p, sev);
    if (vLodDetail < 0.04) {
      gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
      return;
    }

    float r = length(p);
    float angle = atan(p.y, p.x);

    // Organic wavy edge distortion
    float waveEdge = 0.075 * sin(angle * 5.0 + t * 1.7 + phase) + 0.045 * cos(angle * 3.0 - t * 1.2);
    float rw = r + waveEdge;
    if (rw > 1.04 && vSelected < 0.01) discard;

    // Expanding soft water ripples
    float ripplePhase = fract(rw * 2.6 - t * 0.52 + phase);
    float ripple = smoothstep(0.55, 0.88, ripplePhase) * (1.0 - smoothstep(0.88, 1.0, ripplePhase));
    float poolMask = 1.0 - smoothstep(0.62, 0.96, rw);
    float rim = exp(-pow((rw - 0.82) * 10.0, 2.0));

    vec3 waterBlue = vec3(0.16, 0.64, 0.98);
    vec3 col = mix(waterBlue, vColor, 0.32 + 0.25 * sev);
    col = mix(col, vec3(0.82, 0.96, 1.0), clamp(ripple * 0.55 + rim * 0.35, 0.0, 0.8));

    float alpha = clamp((poolMask * 0.36 + ripple * 0.62 * poolMask + rim * 0.42) * (0.78 + 0.22 * sev), 0.0, 0.9);

    vec3 finalCol = mix(simple.rgb, col, vLodDetail);
    float finalAlpha = mix(simple.a, alpha, vLodDetail);
    gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
  }
`;

// 6. DROUGHT: slow pulsing amber haze patch with cracked-ground Voronoi pattern
const DROUGHT_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float sev = vParams.x;
    float phase = vParams.z;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    vec4 simple = renderSimpleBeacon(p, sev);
    if (vLodDetail < 0.04) {
      gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
      return;
    }

    float r = length(p);
    if (r > 1.02 && vSelected < 0.01) discard;

    float pulse = 0.72 + 0.28 * sin(t * 0.85 + phase);
    float mask = 1.0 - smoothstep(0.52, 0.98, r);

    // Cracked-ground cellular Voronoi network
    float edgeDist = voronoiEdge(p * 3.6 + vec2(phase, -phase));
    float cracks = 1.0 - smoothstep(0.025, 0.105, edgeDist);

    vec3 amber = mix(vec3(0.96, 0.64, 0.14), vColor, 0.42);
    vec3 crackGlow = vec3(1.0, 0.86, 0.46);
    vec3 col = mix(amber, crackGlow, cracks * 0.85);

    float alpha = clamp((mask * 0.36 + cracks * mask * 0.68) * pulse * (0.75 + 0.25 * sev), 0.0, 0.92);

    vec3 finalCol = mix(simple.rgb, col, vLodDetail);
    float finalAlpha = mix(simple.a, alpha, vLodDetail);
    gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
  }
`;

// 7. SEVERE STORM: swirling cloud cell with occasional lightning flashes
const SEVERE_STORM_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float sev = vParams.x;
    float phase = vParams.z;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    vec4 simple = renderSimpleBeacon(p, sev);
    if (vLodDetail < 0.04) {
      gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
      return;
    }

    float r = length(p);
    if (r > 1.02 && vSelected < 0.01) discard;

    float rot = t * 1.15 + phase;
    float c = cos(rot);
    float s = sin(rot);
    vec2 rp = mat2(c, -s, s, c) * p;
    float cloud = fbm(rp * 3.2 + vec2(phase));
    float mask = (1.0 - smoothstep(0.35, 0.95, r)) * smoothstep(0.24, 0.74, cloud);

    // Occasional lightning flash impulse + crisp jagged bolt
    float flashTrigger = pow(max(0.0, sin(t * 1.85 + phase * 5.0) * sin(t * 6.7 + phase * 11.0)), 14.0);
    float boltZig = abs(p.x - sin(p.y * 14.0 + phase) * 0.11);
    float bolt = smoothstep(0.055, 0.01, boltZig) * smoothstep(-0.55, -0.35, p.y) * (1.0 - smoothstep(0.35, 0.55, p.y));
    float lightning = (bolt * 1.4 + exp(-r * 3.2) * 0.85) * flashTrigger;

    vec3 stormBase = mix(vec3(0.42, 0.48, 0.72), vColor, 0.48);
    vec3 col = mix(stormBase, vec3(0.95, 0.98, 1.0), clamp(cloud * 0.35 + lightning * 1.2, 0.0, 1.0));
    float alpha = clamp(mask * (0.72 + 0.24 * sev) + lightning * 0.95, 0.0, 0.96);

    vec3 finalCol = mix(simple.rgb, col, vLodDetail);
    float finalAlpha = mix(simple.a, alpha, vLodDetail);
    gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
  }
`;

// 8. DUST / HAZE: drifting translucent windborne particles
const DUST_HAZE_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float sev = vParams.x;
    float phase = vParams.z;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    vec4 simple = renderSimpleBeacon(p, sev);
    if (vLodDetail < 0.04) {
      gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
      return;
    }

    float r = length(p);
    if (r > 1.02 && vSelected < 0.01) discard;

    float mask = 1.0 - smoothstep(0.35, 0.98, r);
    vec2 drift = vec2(t * 0.38, t * 0.09);
    float haze = fbm(p * 3.0 - drift + vec2(phase));

    // Drifting particle layer
    vec2 grid = (p - drift * 0.65) * 6.5;
    vec2 cell = floor(grid);
    vec2 f = fract(grid) - 0.5;
    vec2 off = (hash22(cell) - 0.5) * 0.55;
    float speck = smoothstep(0.18, 0.04, length(f - off)) * step(0.45, hash21(cell + 3.7));

    vec3 sand = mix(vec3(0.94, 0.80, 0.45), vColor, 0.38);
    vec3 col = mix(sand, vec3(1.0, 0.96, 0.84), speck * 0.75);
    float alpha = clamp((haze * 0.45 + speck * 0.72) * mask * (0.72 + 0.26 * sev), 0.0, 0.88);

    vec3 finalCol = mix(simple.rgb, col, vLodDetail);
    float finalAlpha = mix(simple.a, alpha, vLodDetail);
    gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
  }
`;

// 9. LANDSLIDE: distinct iconographic cascading slope / tumbling rock pulses
const LANDSLIDE_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float sev = vParams.x;
    float phase = vParams.z;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    vec4 simple = renderSimpleBeacon(p, sev);
    if (vLodDetail < 0.04) {
      gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
      return;
    }

    float r = length(p);
    if (r > 1.02 && vSelected < 0.01) discard;

    // Rotate 45 degrees so cascade flows neatly down a diagonal slope
    vec2 s = vec2(p.x * 0.7071 - p.y * 0.7071, p.x * 0.7071 + p.y * 0.7071);
    float slopeLine = exp(-pow((s.y + 0.16) * 18.0, 2.0)) * (1.0 - smoothstep(0.55, 0.82, abs(s.x)));

    // Cascading chevron/boulder pulses tumbling down the slope
    float flow = fract(s.x * 2.4 - t * 1.15 + phase);
    float pulseWave = smoothstep(0.55, 0.86, flow) * (1.0 - smoothstep(0.86, 1.0, flow));
    float cascade = pulseWave * exp(-pow((s.y - 0.08) * 8.5, 2.0)) * (1.0 - smoothstep(0.5, 0.8, abs(s.x)));

    float badgeRing = exp(-pow((r - 0.78) * 14.0, 2.0)) * 0.55;
    float fill = (1.0 - smoothstep(0.68, 0.82, r)) * 0.22;

    vec3 col = mix(vColor, vec3(1.0, 0.92, 0.78), clamp(cascade * 0.65 + slopeLine * 0.4, 0.0, 0.85));
    float alpha = clamp((fill + badgeRing + slopeLine * 0.85 + cascade * 0.95) * (0.78 + 0.22 * sev), 0.0, 0.96);

    vec3 finalCol = mix(simple.rgb, col, vLodDetail);
    float finalAlpha = mix(simple.a, alpha, vLodDetail);
    gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
  }
`;

// 10. SEA & LAKE ICE: iconographic rotating hexagonal crystal with icy shimmer
const SEA_LAKE_ICE_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float sev = vParams.x;
    float phase = vParams.z;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    vec4 simple = renderSimpleBeacon(p, sev);
    if (vLodDetail < 0.04) {
      gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
      return;
    }

    float r = length(p);
    if (r > 1.02 && vSelected < 0.01) discard;

    float angle = atan(p.y, p.x) + t * 0.24 + phase;
    // 6-fold hexagonal snowflake crystal distance
    float hex = cos(floor(0.5 + angle / 1.04719755) * 1.04719755 - angle) * r;
    float hexFill = 1.0 - smoothstep(0.48, 0.58, hex);
    float hexOutline = exp(-pow((hex - 0.54) * 18.0, 2.0));
    float spokes = pow(abs(cos(angle * 3.0)), 14.0) * (1.0 - smoothstep(0.55, 0.88, r));
    float shimmer = 0.78 + 0.22 * sin(r * 12.0 - t * 2.0 + phase);

    vec3 iceCyan = mix(vec3(0.45, 0.92, 1.0), vColor, 0.35);
    vec3 col = mix(iceCyan, vec3(0.96, 0.99, 1.0), clamp(spokes * 0.75 + hexOutline * 0.6, 0.0, 0.9));
    float alpha = clamp((hexFill * 0.32 + hexOutline * 0.85 + spokes * 0.88) * shimmer * (0.78 + 0.22 * sev), 0.0, 0.95);

    vec3 finalCol = mix(simple.rgb, col, vLodDetail);
    float finalAlpha = mix(simple.a, alpha, vLodDetail);
    gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
  }
`;

// 11. TSUNAMI / OTHER: iconographic pulsing diamond / arc wave fallback
const OTHER_HAZARD_FRAGMENT_SHADER = /* glsl */ `
  ${GLSL_COMMON_HELPERS}

  void main() {
    vec2 p = vUv * 2.0 - 1.0;
    float sev = vParams.x;
    float phase = vParams.z;
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;

    vec4 simple = renderSimpleBeacon(p, sev);
    if (vLodDetail < 0.04) {
      gl_FragColor = applySelectionAndFade(simple.rgb, simple.a, p, t);
      return;
    }

    float diamond = abs(p.x) + abs(p.y);
    float pulse = 0.82 + 0.18 * sin(t * 2.4 + phase);
    float core = 1.0 - smoothstep(0.32, 0.45, diamond);
    float outline = exp(-pow((diamond - 0.65 * pulse) * 14.0, 2.0));
    float outerWave = exp(-pow((diamond - fract(t * 0.55 + phase) * 0.95) * 14.0, 2.0)) * (1.0 - smoothstep(0.6, 1.0, diamond));

    vec3 col = mix(vColor, vec3(1.0), clamp(core * 0.55 + outline * 0.35, 0.0, 0.85));
    float alpha = clamp((core * 0.82 + outline * 0.8 + outerWave * 0.65) * (0.78 + 0.22 * sev), 0.0, 0.95);

    vec3 finalCol = mix(simple.rgb, col, vLodDetail);
    float finalAlpha = mix(simple.a, alpha, vLodDetail);
    gl_FragColor = applySelectionAndFade(finalCol, finalAlpha, p, t);
  }
`;

const FRAGMENT_SHADERS_BY_TYPE: Record<EventType, string> = {
  earthquake: EARTHQUAKE_FRAGMENT_SHADER,
  cyclone: CYCLONE_FRAGMENT_SHADER,
  volcano: VOLCANO_FRAGMENT_SHADER,
  wildfire: WILDFIRE_FRAGMENT_SHADER,
  flood: FLOOD_FRAGMENT_SHADER,
  drought: DROUGHT_FRAGMENT_SHADER,
  severe_storm: SEVERE_STORM_FRAGMENT_SHADER,
  dust_haze: DUST_HAZE_FRAGMENT_SHADER,
  landslide: LANDSLIDE_FRAGMENT_SHADER,
  sea_lake_ice: SEA_LAKE_ICE_FRAGMENT_SHADER,
  tsunami: FLOOD_FRAGMENT_SHADER,
  other: OTHER_HAZARD_FRAGMENT_SHADER,
};

export function createHazardShaderMaterial(
  type: EventType,
  sharedUniforms: SharedHazardUniforms,
): THREE.ShaderMaterial {
  const isAdditive = type === 'earthquake' || type === 'wildfire';

  return new THREE.ShaderMaterial({
    uniforms: sharedUniforms,
    vertexShader: HAZARD_VERTEX_SHADER,
    fragmentShader: FRAGMENT_SHADERS_BY_TYPE[type] ?? OTHER_HAZARD_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    side: THREE.DoubleSide,
    blending: isAdditive ? THREE.AdditiveBlending : THREE.NormalBlending,
  });
}

// Track shaders (solid glowing past track + animated dashed forecast track)
const TRACK_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aColor;
  attribute float aDist;
  attribute float aProgress;

  uniform vec3 uCameraPos;
  uniform float uGlobeRadius;

  varying vec3 vColor;
  varying float vDist;
  varying float vProgress;
  varying float vHorizonFade;

  void main() {
    vColor = aColor;
    vDist = aDist;
    vProgress = aProgress;

    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vec3 n = normalize(worldPos.xyz);
    vec3 camDir = normalize(uCameraPos);
    float camDist = length(uCameraPos);
    float horizonLimit = (uGlobeRadius / max(camDist, uGlobeRadius + 1.0)) - 0.06;
    vHorizonFade = smoothstep(horizonLimit, horizonLimit + 0.14, dot(n, camDir));

    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const PAST_TRACK_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uReducedMotion;

  varying vec3 vColor;
  varying float vDist;
  varying float vProgress;
  varying float vHorizonFade;

  void main() {
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;
    float sheen = 0.78 + 0.22 * sin(vProgress * 10.0 - t * 2.2);
    vec3 col = mix(vColor, vec3(0.95, 0.99, 1.0), 0.35 * sheen);
    float alpha = 0.88 * vHorizonFade;
    if (alpha < 0.02) discard;
    gl_FragColor = vec4(col, alpha);
  }
`;

const FORECAST_TRACK_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uReducedMotion;

  varying vec3 vColor;
  varying float vDist;
  varying float vProgress;
  varying float vHorizonFade;

  void main() {
    float t = uReducedMotion > 0.5 ? 0.0 : uTime;
    float dashPhase = fract(vDist * 0.45 - t * 1.45);
    float dash = smoothstep(0.08, 0.18, dashPhase) * (1.0 - smoothstep(0.58, 0.68, dashPhase));
    vec3 col = mix(vec3(0.82, 0.58, 1.0), vColor, 0.45);
    col = mix(col, vec3(1.0), 0.25);
    float alpha = dash * 0.92 * vHorizonFade;
    if (alpha < 0.03) discard;
    gl_FragColor = vec4(col, alpha);
  }
`;

export function createPastTrackMaterial(
  sharedUniforms: SharedHazardUniforms,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: sharedUniforms,
    vertexShader: TRACK_VERTEX_SHADER,
    fragmentShader: PAST_TRACK_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.AdditiveBlending,
  });
}

export function createForecastTrackMaterial(
  sharedUniforms: SharedHazardUniforms,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: sharedUniforms,
    vertexShader: TRACK_VERTEX_SHADER,
    fragmentShader: FORECAST_TRACK_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.AdditiveBlending,
  });
}
