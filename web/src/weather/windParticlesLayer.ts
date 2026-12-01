import * as THREE from 'three';
import type { LoadedWeatherTexture } from './weatherTextureManager';

const TRAIL_SLOTS = 6; // Ring buffer of 6 ping-pong float textures -> 5 smooth fading trail segments per particle

const SIM_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

/**
 * GPGPU Wind Simulation Shader (ping-pong float texture):
 * Reads previous (u, v, age, speedNorm) from uPrevPosTex, samples interpolated
 * 10m wind (U, V) from uWindTexA & uWindTexB, advances particle on the sphere,
 * wraps longitude cleanly across ±180°, and respawns aged or polar particles.
 */
const SIM_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uPrevPosTex;
  uniform sampler2D uWindTexA;
  uniform sampler2D uWindTexB;
  uniform vec4 uWindBoundsA; // (uMin, uMax, vMin, vMax)
  uniform vec4 uWindBoundsB;
  uniform float uFrameMix;
  uniform float uDelta;
  uniform float uSeed;

  varying vec2 vUv;

  float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  vec2 decodeWind(vec2 uv) {
    vec2 rgA = texture2D(uWindTexA, uv).rg;
    vec2 rgB = texture2D(uWindTexB, uv).rg;
    float uA = mix(uWindBoundsA.x, uWindBoundsA.y, rgA.x);
    float vA = mix(uWindBoundsA.z, uWindBoundsA.w, rgA.y);
    float uB = mix(uWindBoundsB.x, uWindBoundsB.y, rgB.x);
    float vB = mix(uWindBoundsB.z, uWindBoundsB.w, rgB.y);
    return vec2(mix(uA, uB, uFrameMix), mix(vA, vB, uFrameMix));
  }

  void main() {
    vec4 prev = texture2D(uPrevPosTex, vUv);
    float u = prev.x;
    float v = prev.y;
    float age = prev.z;

    vec2 wind = decodeWind(vec2(u, v));
    float speed = length(wind);
    float speedNorm = clamp(speed / 32.0, 0.0, 1.0);

    // Convert m/s into equirectangular (u, v) displacement with cosine latitude compensation
    float latRad = (v - 0.5) * 3.14159265;
    float cosLat = max(cos(latRad), 0.18);
    float speedFactor = 0.0052;

    float nextU = fract(u + (wind.x / cosLat) * uDelta * speedFactor);
    float nextV = v + wind.y * uDelta * speedFactor * 1.9;
    float nextAge = age + uDelta * (0.22 + 0.14 * speedNorm);

    // Respawn on old age, polar boundary, or small stochastic reset for smooth steady density
    float rnd = hash12(vUv * 517.3 + vec2(uSeed * 19.7, u * 13.1));
    if (nextAge >= 1.0 || nextV < 0.04 || nextV > 0.96 || rnd < 0.002) {
      float rx = hash12(vUv * 913.7 + vec2(uSeed * 37.3, 1.17));
      float ry = hash12(vUv * 419.1 + vec2(2.71, uSeed * 53.9));
      // Cosine-weighted latitude sampling keeps global particle density uniform across the sphere
      float latRespawn = asin(clamp(ry * 1.9 - 0.95, -0.95, 0.95));
      nextU = rx;
      nextV = clamp(latRespawn / 3.14159265 + 0.5, 0.05, 0.95);
      nextAge = 0.0;
      vec2 wNew = decodeWind(vec2(nextU, nextV));
      speedNorm = clamp(length(wNew) / 32.0, 0.0, 1.0);
    }

    gl_FragColor = vec4(nextU, nextV, nextAge, speedNorm);
  }
`;

/**
 * Trail Vertex Shader (1 draw call for up to 20,000 fading wind trails):
 * Reads consecutive historical positions from the 6 ping-pong FBO textures,
 * rejects antimeridian wrap / respawn jumps, projects onto the globe sphere,
 * and applies GPU horizon culling.
 */
const TRAIL_VERTEX_SHADER = /* glsl */ `
  attribute vec2 aParticleUv;
  attribute float aSegIndex; // 0 (head segment) .. 4 (tail segment)
  attribute float aEndFlag;  // 0.0 = newer endpoint, 1.0 = older endpoint

  uniform sampler2D uTrail0;
  uniform sampler2D uTrail1;
  uniform sampler2D uTrail2;
  uniform sampler2D uTrail3;
  uniform sampler2D uTrail4;
  uniform sampler2D uTrail5;

  uniform vec3 uCameraPos;
  uniform float uGlobeRadius;
  uniform float uOpacity;

  varying float vSpeedNorm;
  varying float vAlpha;

  vec4 sampleTrailSlot(int slot, vec2 puv) {
    if (slot == 0) return texture2D(uTrail0, puv);
    if (slot == 1) return texture2D(uTrail1, puv);
    if (slot == 2) return texture2D(uTrail2, puv);
    if (slot == 3) return texture2D(uTrail3, puv);
    if (slot == 4) return texture2D(uTrail4, puv);
    return texture2D(uTrail5, puv);
  }

  // Matches three-globe's exact polar2Cartesian mapping
  vec3 uvToGlobePos(float u, float v, float radius) {
    float lng = (u - 0.5) * 360.0;
    float lat = (v - 0.5) * 180.0;
    float phi = (90.0 - lat) * 0.0174532925;
    float theta = (90.0 - lng) * 0.0174532925;
    float sinPhi = sin(phi);
    return vec3(
      radius * sinPhi * cos(theta),
      radius * cos(phi),
      radius * sinPhi * sin(theta)
    );
  }

  void main() {
    int sIdx = int(aSegIndex + 0.5);
    vec4 newer = sampleTrailSlot(sIdx, aParticleUv);
    vec4 older = sampleTrailSlot(sIdx + 1, aParticleUv);

    // Guard against uninitialized (0, 0) texels, antimeridian wrap, or particle respawn
    float du = abs(newer.x - older.x);
    float dv = abs(newer.y - older.y);
    float dAge = newer.z - older.z;
    bool uninit = (newer.x < 1e-4 && newer.y < 1e-4) || (older.x < 1e-4 && older.y < 1e-4);
    if (uninit || du > 0.15 || dv > 0.15 || dAge < -0.02 || newer.z < 0.015) {
      vSpeedNorm = 0.0;
      vAlpha = 0.0;
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vec4 current = aEndFlag < 0.5 ? newer : older;
    vec3 worldPos = uvToGlobePos(current.x, current.y, uGlobeRadius + 0.90);

    // Exact GPU horizon culling
    vec3 surfNormal = normalize(worldPos);
    vec3 camDir = normalize(uCameraPos);
    float camDist = length(uCameraPos);
    float horizonLimit = (uGlobeRadius / max(camDist, uGlobeRadius + 1.0)) - 0.03;
    float horizonCos = dot(surfNormal, camDir);
    if (horizonCos < horizonLimit) {
      vSpeedNorm = 0.0;
      vAlpha = 0.0;
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    float horizonFade = smoothstep(horizonLimit, horizonLimit + 0.12, horizonCos);
    float lifeFade = sin(clamp(current.z, 0.0, 1.0) * 3.14159265);
    float trailPos = (aSegIndex + aEndFlag) / 5.0; // 0.0 at head -> 1.0 at tail
    float trailFade = pow(max(0.0, 1.0 - trailPos), 1.35);

    vSpeedNorm = clamp(current.w, 0.0, 1.0);
    // Fade alpha cleanly for calm winds instead of darkening color
    float speedAlpha = smoothstep(0.02, 0.25, vSpeedNorm) * 0.45 + 0.55;
    vAlpha = trailFade * lifeFade * horizonFade * uOpacity * speedAlpha;

    gl_Position = projectionMatrix * modelViewMatrix * vec4(worldPos, 1.0);
  }
`;

const TRAIL_FRAGMENT_SHADER = /* glsl */ `
  varying float vSpeedNorm;
  varying float vAlpha;

  vec3 windSpeedColor(float s) {
    // High-luminance ramp (cyan -> bright white-cyan -> yellow -> orange -> rose), never near-black
    vec3 c0 = vec3(0.40, 0.88, 1.00); // calm/light bright cyan
    vec3 c1 = vec3(0.86, 0.98, 1.00); // moderate crisp white-cyan
    vec3 c2 = vec3(1.00, 0.88, 0.28); // strong luminous yellow
    vec3 c3 = vec3(1.00, 0.52, 0.18); // gale bright orange
    vec3 c4 = vec3(1.00, 0.30, 0.48); // hurricane-force rose

    if (s < 0.25) return mix(c0, c1, s / 0.25);
    if (s < 0.52) return mix(c1, c2, (s - 0.25) / 0.27);
    if (s < 0.76) return mix(c2, c3, (s - 0.52) / 0.24);
    return mix(c3, c4, clamp((s - 0.76) / 0.24, 0.0, 1.0));
  }

  void main() {
    if (vAlpha < 0.015) discard;
    vec3 col = windSpeedColor(vSpeedNorm);
    gl_FragColor = vec4(col, clamp(vAlpha, 0.0, 0.95));
  }
`;

function createDummyWindTexture(): THREE.DataTexture {
  // Neutral zero wind at 128/255
  const data = new Uint8Array([128, 128, 0, 255]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export interface WindParticlesLayer {
  readonly mesh: THREE.LineSegments;
  setEnabled(enabled: boolean): void;
  setOpacity(opacity: number): void;
  setReducedMotion(reduced: boolean): void;
  setFrameMix(mix: number): void;
  bindWindTextures(texA: LoadedWeatherTexture | null, texB: LoadedWeatherTexture | null): void;
  updateCamera(camera: THREE.Camera): void;
  stepSimulation(renderer: THREE.WebGLRenderer, deltaSeconds: number): void;
  isActive(): boolean;
  getRenderTargetMemoryMB(): number;
  getActiveParticleCount(): number;
  dispose(): void;
}

export function createWindParticlesLayer(
  globeRadius: number,
  renderer: THREE.WebGLRenderer,
): WindParticlesLayer {
  const isMobile = window.innerWidth <= 768 || window.matchMedia('(pointer: coarse)').matches;
  const texSize = isMobile ? 90 : 144; // 8,100 mobile / 20,736 desktop
  const maxParticles = isMobile ? 8_000 : 20_000;
  const segmentsPerParticle = TRAIL_SLOTS - 1;

  // Detect float/half-float FBO support (standard in WebGL2)
  const gl = renderer.getContext();
  const isWebGL2 = renderer.capabilities.isWebGL2;
  const hasFloatFbo = isWebGL2 && Boolean(gl.getExtension('EXT_color_buffer_float'));
  const hasHalfFloatFbo = isWebGL2 && Boolean(gl.getExtension('EXT_color_buffer_half_float'));
  const rtType: THREE.TextureDataType = hasFloatFbo
    ? THREE.FloatType
    : hasHalfFloatFbo
      ? THREE.HalfFloatType
      : THREE.UnsignedByteType;
  const bytesPerChannel = rtType === THREE.FloatType ? 4 : rtType === THREE.HalfFloatType ? 2 : 1;

  const renderTargets: THREE.WebGLRenderTarget[] = [];
  for (let i = 0; i < TRAIL_SLOTS; i++) {
    renderTargets.push(
      new THREE.WebGLRenderTarget(texSize, texSize, {
        type: rtType,
        format: THREE.RGBAFormat,
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
        depthBuffer: false,
        stencilBuffer: false,
        generateMipmaps: false,
      }),
    );
  }

  // Seed initial particle positions uniformly across the globe (cosine-weighted latitude)
  const initData = new Float32Array(texSize * texSize * 4);
  for (let i = 0; i < texSize * texSize; i++) {
    const u = Math.random();
    const ry = Math.random();
    const lat = Math.asin(Math.max(-0.95, Math.min(0.95, ry * 1.9 - 0.95)));
    const v = Math.max(0.05, Math.min(0.95, lat / Math.PI + 0.5));
    const age = Math.random();
    const off = i * 4;
    initData[off] = u;
    initData[off + 1] = v;
    initData[off + 2] = age;
    initData[off + 3] = 0.35;
  }

  const initTex = new THREE.DataTexture(initData, texSize, texSize, THREE.RGBAFormat, THREE.FloatType);
  initTex.minFilter = THREE.NearestFilter;
  initTex.magFilter = THREE.NearestFilter;
  initTex.needsUpdate = true;

  // Dedicated offscreen simulation scene + orthographic camera
  const simScene = new THREE.Scene();
  const simCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const simQuadGeom = new THREE.PlaneGeometry(2, 2);
  const dummyWindTex = createDummyWindTexture();

  const simUniforms = {
    uPrevPosTex: { value: initTex as THREE.Texture },
    uWindTexA: { value: dummyWindTex as THREE.Texture },
    uWindTexB: { value: dummyWindTex as THREE.Texture },
    uWindBoundsA: { value: new THREE.Vector4(-30, 30, -30, 30) },
    uWindBoundsB: { value: new THREE.Vector4(-30, 30, -30, 30) },
    uFrameMix: { value: 0 },
    uDelta: { value: 0.016 },
    uSeed: { value: 0 },
  };

  const simMaterial = new THREE.ShaderMaterial({
    uniforms: simUniforms,
    vertexShader: SIM_VERTEX_SHADER,
    fragmentShader: SIM_FRAGMENT_SHADER,
    depthTest: false,
    depthWrite: false,
  });
  const simQuad = new THREE.Mesh(simQuadGeom, simMaterial);
  simScene.add(simQuad);

  // Copy initial positions into all 6 FBO slots cleanly via a simple blit material
  const copyMaterial = new THREE.ShaderMaterial({
    uniforms: { uTex: { value: initTex } },
    vertexShader: SIM_VERTEX_SHADER,
    fragmentShader: /* glsl */ `
      uniform sampler2D uTex;
      varying vec2 vUv;
      void main() { gl_FragColor = texture2D(uTex, vUv); }
    `,
    depthTest: false,
    depthWrite: false,
  });
  const copyQuad = new THREE.Mesh(simQuadGeom, copyMaterial);
  const copyScene = new THREE.Scene();
  copyScene.add(copyQuad);

  const prevTarget = renderer.getRenderTarget();
  for (let i = 0; i < TRAIL_SLOTS; i++) {
    renderer.setRenderTarget(renderTargets[i]);
    renderer.render(copyScene, simCamera);
  }
  renderer.setRenderTarget(prevTarget);
  copyMaterial.dispose();
  initTex.dispose();

  // Build static GPU geometry for all trail line segments (ZERO per-frame VBO writes!)
  const vertexCount = maxParticles * segmentsPerParticle * 2;
  const positions = new Float32Array(vertexCount * 3); // dummy positions (computed in vertex shader)
  const particleUvs = new Float32Array(vertexCount * 2);
  const segIndices = new Float32Array(vertexCount);
  const endFlags = new Float32Array(vertexCount);

  let vIdx = 0;
  for (let p = 0; p < maxParticles; p++) {
    const px = p % texSize;
    const py = Math.floor(p / texSize);
    const u = (px + 0.5) / texSize;
    const v = (py + 0.5) / texSize;

    for (let s = 0; s < segmentsPerParticle; s++) {
      // Newer vertex
      particleUvs[vIdx * 2] = u;
      particleUvs[vIdx * 2 + 1] = v;
      segIndices[vIdx] = s;
      endFlags[vIdx] = 0;
      vIdx++;

      // Older vertex
      particleUvs[vIdx * 2] = u;
      particleUvs[vIdx * 2 + 1] = v;
      segIndices[vIdx] = s;
      endFlags[vIdx] = 1;
      vIdx++;
    }
  }

  const trailGeom = new THREE.BufferGeometry();
  trailGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  trailGeom.setAttribute('aParticleUv', new THREE.BufferAttribute(particleUvs, 2));
  trailGeom.setAttribute('aSegIndex', new THREE.BufferAttribute(segIndices, 1));
  trailGeom.setAttribute('aEndFlag', new THREE.BufferAttribute(endFlags, 1));

  const trailUniforms = {
    uTrail0: { value: renderTargets[0].texture },
    uTrail1: { value: renderTargets[1].texture },
    uTrail2: { value: renderTargets[2].texture },
    uTrail3: { value: renderTargets[3].texture },
    uTrail4: { value: renderTargets[4].texture },
    uTrail5: { value: renderTargets[5].texture },
    uCameraPos: { value: new THREE.Vector3(0, 0, globeRadius * 3.35) },
    uGlobeRadius: { value: globeRadius },
    uOpacity: { value: 0.85 },
  };

  const trailMaterial = new THREE.ShaderMaterial({
    uniforms: trailUniforms,
    vertexShader: TRAIL_VERTEX_SHADER,
    fragmentShader: TRAIL_FRAGMENT_SHADER,
    transparent: true,
    premultipliedAlpha: false,
    depthWrite: false,
    depthTest: true,
    blending: THREE.AdditiveBlending,
  });

  const mesh = new THREE.LineSegments(trailGeom, trailMaterial);
  mesh.name = 'GpuWindParticles';
  mesh.frustumCulled = false;
  mesh.renderOrder = 2;
  mesh.visible = false;

  let headIndex = 0;
  let enabled = false;
  let hasWindTexture = false;
  let reducedMotion = false;
  let seedCounter = 0;
  let activeParticleCount = maxParticles;
  let warmStepsRemaining = 0;
  let simAccumSec = 0;
  const FIXED_SIM_STEP_SEC = 1 / 30; // Consistent trail length across 60Hz / 120Hz / 144Hz monitors

  function bindTrailSlots(): void {
    trailUniforms.uTrail0.value = renderTargets[headIndex].texture;
    trailUniforms.uTrail1.value = renderTargets[(headIndex - 1 + TRAIL_SLOTS) % TRAIL_SLOTS].texture;
    trailUniforms.uTrail2.value = renderTargets[(headIndex - 2 + TRAIL_SLOTS) % TRAIL_SLOTS].texture;
    trailUniforms.uTrail3.value = renderTargets[(headIndex - 3 + TRAIL_SLOTS) % TRAIL_SLOTS].texture;
    trailUniforms.uTrail4.value = renderTargets[(headIndex - 4 + TRAIL_SLOTS) % TRAIL_SLOTS].texture;
    trailUniforms.uTrail5.value = renderTargets[(headIndex - 5 + TRAIL_SLOTS) % TRAIL_SLOTS].texture;
  }

  function syncVisibility(): void {
    // Under prefers-reduced-motion, hide moving particle trails cleanly
    mesh.visible = enabled && hasWindTexture && !reducedMotion;
  }

  function runOneSimStep(activeRenderer: THREE.WebGLRenderer, dt: number): void {
    const readIdx = headIndex;
    const writeIdx = (headIndex + 1) % TRAIL_SLOTS;

    simUniforms.uPrevPosTex.value = renderTargets[readIdx].texture;
    simUniforms.uDelta.value = dt;
    seedCounter = (seedCounter + 1) % 10000;
    simUniforms.uSeed.value = seedCounter * 0.137;

    const savedTarget = activeRenderer.getRenderTarget();
    activeRenderer.setRenderTarget(renderTargets[writeIdx]);
    activeRenderer.render(simScene, simCamera);
    activeRenderer.setRenderTarget(savedTarget);

    headIndex = writeIdx;
    bindTrailSlots();
  }

  bindTrailSlots();

  return {
    mesh,

    setEnabled(next: boolean): void {
      enabled = next;
      syncVisibility();
    },

    setOpacity(opacity: number): void {
      trailUniforms.uOpacity.value = Math.max(0, Math.min(1, opacity));
    },

    setReducedMotion(reduced: boolean): void {
      reducedMotion = reduced;
      syncVisibility();
    },

    setFrameMix(mix: number): void {
      simUniforms.uFrameMix.value = Math.max(0, Math.min(1, mix));
    },

    bindWindTextures(texA, texB): void {
      // Keep last loaded wind textures if the requested forecast pair is still downloading
      const a = texA ?? texB;
      const b = texB ?? texA;
      if (!a || !b) {
        syncVisibility();
        return;
      }

      const wasBound = hasWindTexture;
      hasWindTexture = true;

      simUniforms.uWindTexA.value = a.texture;
      simUniforms.uWindTexB.value = b.texture;
      simUniforms.uWindBoundsA.value.set(
        a.meta.uMin ?? -30,
        a.meta.uMax ?? 30,
        a.meta.vMin ?? -30,
        a.meta.vMax ?? 30,
      );
      simUniforms.uWindBoundsB.value.set(
        b.meta.uMin ?? a.meta.uMin ?? -30,
        b.meta.uMax ?? a.meta.uMax ?? 30,
        b.meta.vMin ?? a.meta.vMin ?? -30,
        b.meta.vMax ?? a.meta.vMax ?? 30,
      );

      if (!wasBound) {
        warmStepsRemaining = TRAIL_SLOTS;
      }

      syncVisibility();
    },

    updateCamera(camera: THREE.Camera): void {
      trailUniforms.uCameraPos.value.copy(camera.position);

      // Adapt active particle count smoothly to zoom level (fewer when zoomed far out, full up close)
      const camDist = camera.position.length();
      const altRatio = Math.max(0, (camDist - globeRadius) / Math.max(globeRadius, 1));
      const zoomFactor = 1.0 - Math.max(0, Math.min(0.45, (altRatio - 2.2) * 0.25));
      const nextCount = Math.max(2000, Math.round(maxParticles * zoomFactor));
      if (nextCount !== activeParticleCount) {
        activeParticleCount = nextCount;
        trailGeom.setDrawRange(0, activeParticleCount * segmentsPerParticle * 2);
      }
    },

    stepSimulation(activeRenderer: THREE.WebGLRenderer, deltaSeconds: number): void {
      if (!mesh.visible) {
        return;
      }
      if (warmStepsRemaining > 0) {
        while (warmStepsRemaining > 0) {
          runOneSimStep(activeRenderer, FIXED_SIM_STEP_SEC);
          warmStepsRemaining--;
        }
        simAccumSec = 0;
        return;
      }
      simAccumSec += Math.min(0.08, Math.max(0, deltaSeconds));
      if (simAccumSec >= FIXED_SIM_STEP_SEC) {
        const dt = Math.min(0.06, simAccumSec);
        simAccumSec = 0;
        runOneSimStep(activeRenderer, dt);
      }
    },

    isActive: () => mesh.visible,

    getRenderTargetMemoryMB(): number {
      const fboBytes = TRAIL_SLOTS * texSize * texSize * 4 * bytesPerChannel;
      return fboBytes / (1024 * 1024);
    },

    getActiveParticleCount: () => (mesh.visible ? activeParticleCount : 0),

    dispose(): void {
      for (const rt of renderTargets) {
        rt.dispose();
      }
      simQuadGeom.dispose();
      simMaterial.dispose();
      dummyWindTex.dispose();
      trailGeom.dispose();
      trailMaterial.dispose();
    },
  };
}
