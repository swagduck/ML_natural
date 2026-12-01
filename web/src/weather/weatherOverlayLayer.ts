import * as THREE from 'three';
import type { WeatherFrameFile, WeatherVariable } from '@disaster-globe/shared';
import type { LoadedWeatherTexture } from './weatherTextureManager';
import type { ScalarContrastVariable } from './changeAndContrast';

export type DiffVariable = 'temp' | 'wind' | 'pressure';

export const DIFF_MAX_ABS_BY_VAR: Record<DiffVariable, { maxAbs: number; unit: string; label: string }> = {
  temp: { maxAbs: 8, unit: '°C', label: 'Temperature (2m)' },
  wind: { maxAbs: 12, unit: 'm/s', label: 'Wind Speed (10m)' },
  pressure: { maxAbs: 10, unit: 'hPa', label: 'Pressure (MSLP)' },
};

export interface SurfaceLayerState {
  temp: { enabled: boolean; opacity: number };
  clouds: { enabled: boolean; opacity: number };
  precip: { enabled: boolean; opacity: number };
  pressure: { enabled: boolean; opacity: number };
}

export interface DiffModeRenderState {
  enabled: boolean;
  variable: DiffVariable;
  opacity: number;
}

const OVERLAY_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

/**
 * Single-pass composite weather surface shader (1 draw call for all 4 surface layers
 * AND Model A − Model B diverging difference mode — zero extra draw calls!):
 *  - Normal mode: Temperature (°C), MSLP + 4 hPa isobars, Cloud Cover (%), Precipitation (mm/h)
 *  - Difference mode (uDiffMode > 0.5): Model A − Model B with symmetric diverging ramp
 *    (blue/cyan for A < B, neutral translucent near 0, amber/crimson for A > B).
 */
const OVERLAY_FRAGMENT_SHADER = /* glsl */ `
  uniform float uFrameMix;

  uniform sampler2D uTempTexA;
  uniform sampler2D uTempTexB;
  uniform vec2 uTempBoundsA;
  uniform vec2 uTempBoundsB;
  uniform float uTempOpacity;

  uniform sampler2D uCloudsTexA;
  uniform sampler2D uCloudsTexB;
  uniform float uCloudsOpacity;

  uniform sampler2D uPrecipTexA;
  uniform sampler2D uPrecipTexB;
  uniform vec2 uPrecipBoundsA;
  uniform vec2 uPrecipBoundsB;
  uniform float uPrecipOpacity;

  uniform sampler2D uPressureTexA;
  uniform sampler2D uPressureTexB;
  uniform vec2 uPressureBoundsA;
  uniform vec2 uPressureBoundsB;
  uniform float uPressureOpacity;

  // Dynamic contrast display ranges (Fixed defaults or temporally smoothed 2nd-98th percentile)
  uniform vec2 uTempRange;     // °C (fixed: -40 .. 45)
  uniform vec2 uCloudsRange;   // fraction 0..1 (fixed: 0 .. 1)
  uniform vec2 uPrecipRange;   // mm/h (fixed: 0 .. 25)
  uniform vec2 uPressureRange; // hPa (fixed: 970 .. 1045)

  // Difference & Change-over-time mode (valA - valB) rendered in the same single draw call
  uniform float uDiffMode;
  uniform float uDiffVar;      // 0 = temp, 1 = wind speed (B channel), 2 = pressure
  uniform float uDiffOpacity;
  uniform float uDiffMaxAbs;
  uniform float uDiffMixA;
  uniform float uDiffMixB;
  uniform sampler2D uDiffTexA1;
  uniform sampler2D uDiffTexA2;
  uniform vec2 uDiffBoundsA1;
  uniform vec2 uDiffBoundsA2;
  uniform sampler2D uDiffTexB1;
  uniform sampler2D uDiffTexB2;
  uniform vec2 uDiffBoundsB1;
  uniform vec2 uDiffBoundsB2;

  varying vec2 vUv;

  float safeClamp01(float v) {
    return (v == v) ? clamp(v, 0.0, 1.0) : 0.0;
  }

  vec3 tempColorRamp(float tempC) {
    vec3 c0 = vec3(0.32, 0.18, 0.72);
    vec3 c1 = vec3(0.16, 0.42, 0.92);
    vec3 c2 = vec3(0.18, 0.80, 0.98);
    vec3 c3 = vec3(0.24, 0.84, 0.52);
    vec3 c4 = vec3(0.98, 0.86, 0.24);
    vec3 c5 = vec3(0.98, 0.48, 0.14);
    vec3 c6 = vec3(0.90, 0.16, 0.26);

    // Normalized stop positions matching [-40, -15, 0, 14, 24, 34, 45] on [-40, 45]
    float t = clamp((tempC - uTempRange.x) / max(uTempRange.y - uTempRange.x, 0.5), 0.0, 1.0);
    if (t <= 0.2941) return mix(c0, c1, t / 0.2941);
    if (t <= 0.4706) return mix(c1, c2, (t - 0.2941) / 0.1765);
    if (t <= 0.6353) return mix(c2, c3, (t - 0.4706) / 0.1647);
    if (t <= 0.7529) return mix(c3, c4, (t - 0.6353) / 0.1176);
    if (t <= 0.8706) return mix(c4, c5, (t - 0.7529) / 0.1177);
    return mix(c5, c6, (t - 0.8706) / 0.1294);
  }

  vec4 precipColorRamp(float mmH) {
    if (!(mmH > 0.12)) return vec4(0.0);
    float pMin = max(0.0, uPrecipRange.x);
    float pMax = max(pMin + 0.5, uPrecipRange.y);
    float norm = clamp(log(1.0 + max(0.0, mmH - pMin)) / log(1.0 + (pMax - pMin)), 0.0, 1.0);
    vec3 c0 = vec3(0.26, 0.78, 0.98);
    vec3 c1 = vec3(0.20, 0.88, 0.52);
    vec3 c2 = vec3(0.98, 0.86, 0.18);
    vec3 c3 = vec3(0.98, 0.45, 0.12);
    vec3 c4 = vec3(0.95, 0.22, 0.75);

    vec3 col;
    if (norm < 0.28) col = mix(c0, c1, norm / 0.28);
    else if (norm < 0.55) col = mix(c1, c2, (norm - 0.28) / 0.27);
    else if (norm < 0.80) col = mix(c2, c3, (norm - 0.55) / 0.25);
    else col = mix(c3, c4, (norm - 0.80) / 0.20);

    float fw = clamp(fwidth(mmH), 0.02, 0.35);
    float edgeAlpha = smoothstep(0.12, 0.55 + fw, mmH);
    float alpha = edgeAlpha * (0.42 + norm * 0.48);
    return vec4(col, clamp(alpha, 0.0, 0.90));
  }

  vec4 divergingRamp(float delta, float maxAbs) {
    float norm = clamp(delta / max(maxAbs, 0.001), -1.0, 1.0);
    float mag = abs(norm);
    // Keep near-zero agreement subtle (and suppress 1-bit ~0.32°C quantization edges)
    float alpha = smoothstep(0.06, 0.28, mag) * (0.34 + 0.54 * mag);

    vec3 negStrong = vec3(0.14, 0.36, 0.94); // deep blue (A << B)
    vec3 negMid    = vec3(0.22, 0.78, 0.98); // bright cyan (A < B)
    vec3 neutral   = vec3(0.88, 0.92, 0.96); // soft white-gray (A ~ B)
    vec3 posMid    = vec3(0.99, 0.76, 0.22); // warm amber (A > B)
    vec3 posStrong = vec3(0.94, 0.22, 0.26); // vivid crimson (A >> B)

    vec3 col;
    if (norm < 0.0) {
      float t = -norm;
      col = t < 0.45 ? mix(neutral, negMid, t / 0.45) : mix(negMid, negStrong, (t - 0.45) / 0.55);
    } else {
      float t = norm;
      col = t < 0.45 ? mix(neutral, posMid, t / 0.45) : mix(posMid, posStrong, (t - 0.45) / 0.55);
    }
    return vec4(col, clamp(alpha, 0.0, 0.88));
  }

  float sampleDiffChannel(sampler2D tex, vec2 bounds) {
    vec4 s = texture2D(tex, vUv);
    float n = (uDiffVar > 0.5 && uDiffVar < 1.5) ? safeClamp01(s.b) : safeClamp01(s.r);
    return mix(bounds.x, bounds.y, n);
  }

  vec4 blendOver(vec4 dst, vec4 src) {
    float outA = src.a + dst.a * (1.0 - src.a);
    if (outA < 0.001) return vec4(0.0);
    vec3 outRgb = (src.rgb * src.a + dst.rgb * dst.a * (1.0 - src.a)) / outA;
    return vec4(outRgb, outA);
  }

  void main() {
    if (uDiffMode > 0.5) {
      if (uDiffOpacity <= 0.005) discard;
      float vA1 = sampleDiffChannel(uDiffTexA1, uDiffBoundsA1);
      float vA2 = sampleDiffChannel(uDiffTexA2, uDiffBoundsA2);
      float valA = mix(vA1, vA2, uDiffMixA);

      float vB1 = sampleDiffChannel(uDiffTexB1, uDiffBoundsB1);
      float vB2 = sampleDiffChannel(uDiffTexB2, uDiffBoundsB2);
      float valB = mix(vB1, vB2, uDiffMixB);

      float delta = valA - valB;
      vec4 dCol = divergingRamp(delta, uDiffMaxAbs);
      float finalAlpha = dCol.a * uDiffOpacity;
      if (finalAlpha < 0.01) discard;
      gl_FragColor = vec4(dCol.rgb, finalAlpha);
      return;
    }

    vec4 accum = vec4(0.0);

    // 1. Temperature thermal field
    if (uTempOpacity > 0.005) {
      float nA = safeClamp01(texture2D(uTempTexA, vUv).r);
      float nB = safeClamp01(texture2D(uTempTexB, vUv).r);
      float tA = mix(uTempBoundsA.x, uTempBoundsA.y, nA);
      float tB = mix(uTempBoundsB.x, uTempBoundsB.y, nB);
      float tempC = mix(tA, tB, uFrameMix);
      vec3 tCol = tempColorRamp(tempC);
      accum = blendOver(accum, vec4(tCol, uTempOpacity * 0.52));
    }

    // 2. Mean sea level pressure tint + anti-aliased 4 hPa isobar contour lines
    if (uPressureOpacity > 0.005) {
      float pNA = safeClamp01(texture2D(uPressureTexA, vUv).r);
      float pNB = safeClamp01(texture2D(uPressureTexB, vUv).r);
      float pA = mix(uPressureBoundsA.x, uPressureBoundsA.y, pNA);
      float pB = mix(uPressureBoundsB.x, uPressureBoundsB.y, pNB);
      float hpa = mix(pA, pB, uFrameMix);

      float spanP = max(10.0, uPressureRange.y - uPressureRange.x);
      float normP = clamp((hpa - uPressureRange.x) / spanP, 0.0, 1.0);
      float midP = 0.5 * (uPressureRange.x + uPressureRange.y);
      float lowFactor = clamp((0.48 - normP) / 0.48, 0.0, 1.0);
      float highFactor = clamp((normP - 0.54) / 0.46, 0.0, 1.0);
      vec3 tint = mix(vec3(0.45, 0.62, 0.98), vec3(0.98, 0.76, 0.36), step(midP, hpa));
      float fillAlpha = max(lowFactor, highFactor) * 0.26;

      float contourCoord = hpa / 4.0;
      float df = max(fwidth(contourCoord), 0.003);
      float distToLine = abs(fract(contourCoord - 0.5) - 0.5) / df;
      float isobar = 1.0 - smoothstep(0.65, 1.8, distToLine);
      float poleMask = smoothstep(0.015, 0.055, vUv.y) * smoothstep(0.985, 0.945, vUv.y);
      isobar *= poleMask;

      vec3 lineColor = hpa < midP ? vec3(0.58, 0.86, 1.0) : vec3(1.0, 0.90, 0.66);
      vec3 pCol = mix(tint, lineColor, isobar);
      float pAlpha = clamp(fillAlpha + isobar * 0.68, 0.0, 0.84) * uPressureOpacity;
      accum = blendOver(accum, vec4(pCol, pAlpha));
    }

    // 3. Total cloud cover deck (value 0 -> strictly alpha 0; soft fwidth edge anti-aliasing)
    if (uCloudsOpacity > 0.005) {
      float cA = safeClamp01(texture2D(uCloudsTexA, vUv).r);
      float cB = safeClamp01(texture2D(uCloudsTexB, vUv).r);
      float cloud = mix(cA, cB, uFrameMix);
      if (cloud > 0.02) {
        float cSpan = max(0.10, uCloudsRange.y - uCloudsRange.x);
        float cNorm = clamp((cloud - uCloudsRange.x) / cSpan, 0.0, 1.0);
        float cFw = clamp(fwidth(cNorm), 0.01, 0.18);
        float density = smoothstep(0.03, 0.94 + cFw * 0.25, cNorm);
        float cloudAlpha = pow(density, 0.9) * uCloudsOpacity * 0.62;
        if (cloudAlpha > 0.005) {
          vec3 cloudCol = mix(vec3(0.76, 0.84, 0.94), vec3(0.97, 0.99, 1.0), density);
          accum = blendOver(accum, vec4(cloudCol, cloudAlpha));
        }
      }
    }

    // 4. Precipitation rate radar overlay (value 0 -> strictly alpha 0)
    if (uPrecipOpacity > 0.005) {
      float rNA = safeClamp01(texture2D(uPrecipTexA, vUv).r);
      float rNB = safeClamp01(texture2D(uPrecipTexB, vUv).r);
      float rA = mix(uPrecipBoundsA.x, uPrecipBoundsA.y, rNA);
      float rB = mix(uPrecipBoundsB.x, uPrecipBoundsB.y, rNB);
      float mmH = mix(rA, rB, uFrameMix);
      vec4 rain = precipColorRamp(mmH);
      if (rain.a > 0.005) {
        accum = blendOver(accum, vec4(rain.rgb, rain.a * uPrecipOpacity));
      }
    }

    if (accum.a < 0.01) discard;
    gl_FragColor = accum;
  }
`;

function createDummyTexture(): THREE.DataTexture {
  const data = new Uint8Array([0, 0, 0, 255]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export interface WeatherOverlayLayer {
  readonly mesh: THREE.Mesh;
  setFrameMix(mix: number): void;
  setLayerStates(states: SurfaceLayerState): void;
  setDiffMode(state: DiffModeRenderState): void;
  setDisplayRange(variable: ScalarContrastVariable, minVal: number, maxVal: number): void;
  setDiffMaxAbs(maxAbs: number | null): void;
  bindTextures(
    variable: Exclude<WeatherVariable, 'wind'>,
    texA: LoadedWeatherTexture | null,
    texB: LoadedWeatherTexture | null,
  ): void;
  bindDiffTextures(
    variable: DiffVariable,
    texA1: LoadedWeatherTexture | null,
    texA2: LoadedWeatherTexture | null,
    mixA: number,
    texB1: LoadedWeatherTexture | null,
    texB2: LoadedWeatherTexture | null,
    mixB: number,
  ): boolean;
  clearDiffTextures(): void;
  clearBoundTextures(): void;
  dispose(): void;
}

export function createWeatherOverlayLayer(globeRadius: number): WeatherOverlayLayer {
  const dummyTex = createDummyTexture();

  const uniforms = {
    uFrameMix: { value: 0 },

    uTempTexA: { value: dummyTex as THREE.Texture },
    uTempTexB: { value: dummyTex as THREE.Texture },
    uTempBoundsA: { value: new THREE.Vector2(-40, 45) },
    uTempBoundsB: { value: new THREE.Vector2(-40, 45) },
    uTempOpacity: { value: 0 },

    uCloudsTexA: { value: dummyTex as THREE.Texture },
    uCloudsTexB: { value: dummyTex as THREE.Texture },
    uCloudsOpacity: { value: 0 },

    uPrecipTexA: { value: dummyTex as THREE.Texture },
    uPrecipTexB: { value: dummyTex as THREE.Texture },
    uPrecipBoundsA: { value: new THREE.Vector2(0, 25) },
    uPrecipBoundsB: { value: new THREE.Vector2(0, 25) },
    uPrecipOpacity: { value: 0 },

    uPressureTexA: { value: dummyTex as THREE.Texture },
    uPressureTexB: { value: dummyTex as THREE.Texture },
    uPressureBoundsA: { value: new THREE.Vector2(950, 1055) },
    uPressureBoundsB: { value: new THREE.Vector2(950, 1055) },
    uPressureOpacity: { value: 0 },

    uTempRange: { value: new THREE.Vector2(-40, 45) },
    uCloudsRange: { value: new THREE.Vector2(0, 1) },
    uPrecipRange: { value: new THREE.Vector2(0, 25) },
    uPressureRange: { value: new THREE.Vector2(970, 1045) },

    uDiffMode: { value: 0 },
    uDiffVar: { value: 0 },
    uDiffOpacity: { value: 0 },
    uDiffMaxAbs: { value: 8 },
    uDiffMixA: { value: 0 },
    uDiffMixB: { value: 0 },
    uDiffTexA1: { value: dummyTex as THREE.Texture },
    uDiffTexA2: { value: dummyTex as THREE.Texture },
    uDiffBoundsA1: { value: new THREE.Vector2(-40, 45) },
    uDiffBoundsA2: { value: new THREE.Vector2(-40, 45) },
    uDiffTexB1: { value: dummyTex as THREE.Texture },
    uDiffTexB2: { value: dummyTex as THREE.Texture },
    uDiffBoundsB1: { value: new THREE.Vector2(-40, 45) },
    uDiffBoundsB2: { value: new THREE.Vector2(-40, 45) },
  };

  const geometry = new THREE.SphereGeometry(globeRadius + 0.6, 96, 64);
  const material = new THREE.ShaderMaterial({
    uniforms,
    vertexShader: OVERLAY_VERTEX_SHADER,
    fragmentShader: OVERLAY_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'WeatherOverlaySphere';
  mesh.rotation.y = -Math.PI / 2;
  mesh.renderOrder = 0;
  mesh.visible = false;

  const hasBound: Record<Exclude<WeatherVariable, 'wind'>, boolean> = {
    temp: false,
    clouds: false,
    precip: false,
    pressure: false,
  };
  let hasDiffBound = false;

  let currentStates: SurfaceLayerState = {
    temp: { enabled: false, opacity: 0.45 },
    clouds: { enabled: false, opacity: 0.55 },
    precip: { enabled: false, opacity: 0.8 },
    pressure: { enabled: false, opacity: 0.65 },
  };

  let diffState: DiffModeRenderState = {
    enabled: false,
    variable: 'temp',
    opacity: 0.78,
  };

  let customDiffMaxAbs: number | null = null;

  function syncUniformOpacities(): void {
    if (diffState.enabled && hasDiffBound) {
      uniforms.uDiffMode.value = 1;
      uniforms.uDiffVar.value =
        diffState.variable === 'temp' ? 0 : diffState.variable === 'wind' ? 1 : 2;
      uniforms.uDiffMaxAbs.value =
        customDiffMaxAbs ?? DIFF_MAX_ABS_BY_VAR[diffState.variable].maxAbs;
      uniforms.uDiffOpacity.value = diffState.opacity;
      mesh.visible = diffState.opacity > 0.005;
      return;
    }

    // While a diff/change reference frame is still loading (!hasDiffBound), gracefully keep
    // showing existing bound surface layers instead of flashing a blank/black globe!
    uniforms.uDiffMode.value = 0;
    uniforms.uDiffOpacity.value = 0;

    const tOp = currentStates.temp.enabled && hasBound.temp ? currentStates.temp.opacity : 0;
    const cOp = currentStates.clouds.enabled && hasBound.clouds ? currentStates.clouds.opacity : 0;
    const rOp = currentStates.precip.enabled && hasBound.precip ? currentStates.precip.opacity : 0;
    const pOp = currentStates.pressure.enabled && hasBound.pressure ? currentStates.pressure.opacity : 0;

    uniforms.uTempOpacity.value = tOp;
    uniforms.uCloudsOpacity.value = cOp;
    uniforms.uPrecipOpacity.value = rOp;
    uniforms.uPressureOpacity.value = pOp;

    mesh.visible = tOp > 0.005 || cOp > 0.005 || rOp > 0.005 || pOp > 0.005;
  }

  function applyBounds(target: THREE.Vector2, meta: WeatherFrameFile | undefined, defMin: number, defMax: number): void {
    target.set(meta?.min ?? defMin, meta?.max ?? defMax);
  }

  function applyDiffBounds(target: THREE.Vector2, variable: DiffVariable, meta: WeatherFrameFile | undefined): void {
    if (variable === 'wind') {
      target.set(0, meta?.speedMax ?? 42);
    } else if (variable === 'temp') {
      applyBounds(target, meta, -40, 45);
    } else {
      applyBounds(target, meta, 950, 1055);
    }
  }

  return {
    mesh,

    setFrameMix(mix: number): void {
      uniforms.uFrameMix.value = Math.max(0, Math.min(1, mix));
    },

    setLayerStates(states: SurfaceLayerState): void {
      currentStates = states;
      syncUniformOpacities();
    },

    setDiffMode(state: DiffModeRenderState): void {
      if (state.variable !== diffState.variable) {
        hasDiffBound = false;
        customDiffMaxAbs = null;
      }
      diffState = state;
      syncUniformOpacities();
    },

    setDisplayRange(variable: ScalarContrastVariable, minVal: number, maxVal: number): void {
      if (variable === 'temp') {
        uniforms.uTempRange.value.set(minVal, maxVal);
      } else if (variable === 'clouds') {
        uniforms.uCloudsRange.value.set(minVal / 100, maxVal / 100);
      } else if (variable === 'precip') {
        uniforms.uPrecipRange.value.set(minVal, maxVal);
      } else if (variable === 'pressure') {
        uniforms.uPressureRange.value.set(minVal, maxVal);
      }
    },

    setDiffMaxAbs(maxAbs: number | null): void {
      customDiffMaxAbs = maxAbs === null ? null : Math.max(0.5, maxAbs);
      if (diffState.enabled && hasDiffBound) {
        uniforms.uDiffMaxAbs.value =
          customDiffMaxAbs ?? DIFF_MAX_ABS_BY_VAR[diffState.variable].maxAbs;
      }
    },

    bindTextures(variable, texA, texB): void {
      const a = texA ?? texB;
      const b = texB ?? texA;
      if (!a || !b) {
        syncUniformOpacities();
        return;
      }

      hasBound[variable] = true;

      if (variable === 'temp') {
        uniforms.uTempTexA.value = a.texture;
        uniforms.uTempTexB.value = b.texture;
        applyBounds(uniforms.uTempBoundsA.value, a.meta, -40, 45);
        applyBounds(uniforms.uTempBoundsB.value, b.meta, -40, 45);
      } else if (variable === 'clouds') {
        uniforms.uCloudsTexA.value = a.texture;
        uniforms.uCloudsTexB.value = b.texture;
      } else if (variable === 'precip') {
        uniforms.uPrecipTexA.value = a.texture;
        uniforms.uPrecipTexB.value = b.texture;
        applyBounds(uniforms.uPrecipBoundsA.value, a.meta, 0, 25);
        applyBounds(uniforms.uPrecipBoundsB.value, b.meta, 0, 25);
      } else if (variable === 'pressure') {
        uniforms.uPressureTexA.value = a.texture;
        uniforms.uPressureTexB.value = b.texture;
        applyBounds(uniforms.uPressureBoundsA.value, a.meta, 950, 1055);
        applyBounds(uniforms.uPressureBoundsB.value, b.meta, 950, 1055);
      }

      syncUniformOpacities();
    },

    bindDiffTextures(variable, texA1, texA2, mixA, texB1, texB2, mixB): boolean {
      const a1 = texA1 ?? texA2;
      const a2 = texA2 ?? texA1;
      const b1 = texB1 ?? texB2;
      const b2 = texB2 ?? texB1;
      if (!a1 || !a2 || !b1 || !b2) {
        syncUniformOpacities();
        return false;
      }

      hasDiffBound = true;
      uniforms.uDiffTexA1.value = a1.texture;
      uniforms.uDiffTexA2.value = a2.texture;
      uniforms.uDiffMixA.value = Math.max(0, Math.min(1, mixA));
      applyDiffBounds(uniforms.uDiffBoundsA1.value, variable, a1.meta);
      applyDiffBounds(uniforms.uDiffBoundsA2.value, variable, a2.meta);

      uniforms.uDiffTexB1.value = b1.texture;
      uniforms.uDiffTexB2.value = b2.texture;
      uniforms.uDiffMixB.value = Math.max(0, Math.min(1, mixB));
      applyDiffBounds(uniforms.uDiffBoundsB1.value, variable, b1.meta);
      applyDiffBounds(uniforms.uDiffBoundsB2.value, variable, b2.meta);

      syncUniformOpacities();
      return true;
    },

    clearDiffTextures(): void {
      hasDiffBound = false;
      customDiffMaxAbs = null;
      uniforms.uDiffTexA1.value = dummyTex;
      uniforms.uDiffTexA2.value = dummyTex;
      uniforms.uDiffTexB1.value = dummyTex;
      uniforms.uDiffTexB2.value = dummyTex;
      syncUniformOpacities();
    },

    clearBoundTextures(): void {
      hasBound.temp = false;
      hasBound.clouds = false;
      hasBound.precip = false;
      hasBound.pressure = false;
      hasDiffBound = false;
      uniforms.uTempTexA.value = dummyTex;
      uniforms.uTempTexB.value = dummyTex;
      uniforms.uCloudsTexA.value = dummyTex;
      uniforms.uCloudsTexB.value = dummyTex;
      uniforms.uPrecipTexA.value = dummyTex;
      uniforms.uPrecipTexB.value = dummyTex;
      uniforms.uPressureTexA.value = dummyTex;
      uniforms.uPressureTexB.value = dummyTex;
      uniforms.uDiffTexA1.value = dummyTex;
      uniforms.uDiffTexA2.value = dummyTex;
      uniforms.uDiffTexB1.value = dummyTex;
      uniforms.uDiffTexB2.value = dummyTex;
      syncUniformOpacities();
    },

    dispose(): void {
      geometry.dispose();
      material.dispose();
      dummyTex.dispose();
    },
  };
}
