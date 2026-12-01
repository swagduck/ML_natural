import * as THREE from 'three';
import type {
  SerializedWeatherRunManifest,
  WeatherFrameFile,
  WeatherVariable,
} from '@disaster-globe/shared';
import { getApiBaseUrl } from '../api';

export interface LoadedWeatherTexture {
  texture: THREE.Texture;
  pixels: Uint8ClampedArray;
  width: number;
  height: number;
  meta: WeatherFrameFile;
  lastUsed: number;
  estimatedBytes: number;
}

export interface FrameBracket {
  frameA: number;
  frameB: number;
  mix: number;
  validTimeMs: number;
  forecastHour: number;
}

export interface PointProbeResult {
  lat: number;
  lng: number;
  wind?: {
    uMs: number;
    vMs: number;
    speedMs: number;
    speedKt: number;
    directionDeg: number;
    compass: string;
  };
  tempC?: number;
  cloudPct?: number;
  precipMmH?: number;
  pressureHpa?: number;
  diff?: {
    variable: 'temp' | 'wind' | 'pressure';
    modelALabel: string;
    modelBLabel: string;
    valueA: number;
    valueB: number;
    delta: number;
    unit: string;
  };
  change?: {
    variable: 'temp' | 'wind' | 'pressure';
    label: string;
    nowLabel: string;
    refLabel: string;
    valueNow: number;
    valueRef: number;
    delta: number;
    unit: string;
  };
}

const MAX_CACHED_TEXTURES = 36; // Keeps GPU texture memory bounded across multi-model / diff mode
const COMPASS_16 = [
  'N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
  'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW',
] as const;

function directionToCompass(deg: number): string {
  const norm = ((deg % 360) + 360) % 360;
  return COMPASS_16[Math.round(norm / 22.5) % 16];
}

/**
 * Maps an arbitrary UTC timestamp onto the two nearest bracketing frames of a
 * manifest (snapping smoothly when targetMs is outside the manifest's window).
 */
export function findFrameBracketForValidTime(
  manifest: SerializedWeatherRunManifest | null,
  targetValidTimeMs: number,
): FrameBracket | null {
  if (!manifest || manifest.frames.length === 0) {
    return null;
  }

  const frames = manifest.frames;
  const firstMs = Date.parse(frames[0].validTime);
  if (frames.length === 1 || targetValidTimeMs <= firstMs) {
    return {
      frameA: 0,
      frameB: 0,
      mix: 0,
      validTimeMs: firstMs,
      forecastHour: frames[0].forecastHour,
    };
  }

  const lastIdx = frames.length - 1;
  const lastMs = Date.parse(frames[lastIdx].validTime);
  if (targetValidTimeMs >= lastMs) {
    return {
      frameA: lastIdx,
      frameB: lastIdx,
      mix: 0,
      validTimeMs: lastMs,
      forecastHour: frames[lastIdx].forecastHour,
    };
  }

  for (let i = 0; i < lastIdx; i++) {
    const tA = Date.parse(frames[i].validTime);
    const tB = Date.parse(frames[i + 1].validTime);
    if (targetValidTimeMs >= tA && targetValidTimeMs <= tB) {
      const span = Math.max(1, tB - tA);
      const mix = Math.max(0, Math.min(1, (targetValidTimeMs - tA) / span));
      const fh = Math.round(
        frames[i].forecastHour + (frames[i + 1].forecastHour - frames[i].forecastHour) * mix,
      );
      return {
        frameA: i,
        frameB: i + 1,
        mix,
        validTimeMs: targetValidTimeMs,
        forecastHour: fh,
      };
    }
  }

  return {
    frameA: 0,
    frameB: 0,
    mix: 0,
    validTimeMs: firstMs,
    forecastHour: frames[0].forecastHour,
  };
}

function bilinearSampleChannel(
  pixels: Uint8ClampedArray,
  width: number,
  height: number,
  u: number,
  py: number,
  channelOffset: number,
): number {
  const fx = (((u % 1) + 1) % 1) * width;
  const x0 = Math.floor(fx) % width;
  const x1 = (x0 + 1) % width;
  const wx = fx - Math.floor(fx);

  const clampedY = Math.max(0, Math.min(height - 1, py));
  const y0 = Math.floor(clampedY);
  const y1 = Math.min(height - 1, y0 + 1);
  const wy = clampedY - y0;

  const i00 = (y0 * width + x0) * 4 + channelOffset;
  const i10 = (y0 * width + x1) * 4 + channelOffset;
  const i01 = (y1 * width + x0) * 4 + channelOffset;
  const i11 = (y1 * width + x1) * 4 + channelOffset;

  const top = pixels[i00] * (1 - wx) + pixels[i10] * wx;
  const bot = pixels[i01] * (1 - wx) + pixels[i11] * wx;
  return (top * (1 - wy) + bot * wy) / 255;
}

export class WeatherTextureManager {
  private manifest: SerializedWeatherRunManifest | null = null;
  private cache = new Map<string, LoadedWeatherTexture>();
  private retiredTextures: THREE.Texture[] = [];
  private inFlight = new Map<string, Promise<LoadedWeatherTexture | null>>();
  private protectedFrames = new Set<number>();
  private useCounter = 0;
  private scratchCanvas: HTMLCanvasElement;
  private scratchCtx: CanvasRenderingContext2D | null;
  private onReadyCallback?: () => void;

  constructor(onReady?: () => void) {
    this.onReadyCallback = onReady;
    this.scratchCanvas = document.createElement('canvas');
    this.scratchCanvas.width = 720;
    this.scratchCanvas.height = 361;
    this.scratchCtx = this.scratchCanvas.getContext('2d', { willReadFrequently: true });
  }

  private manifestIdentity(m: SerializedWeatherRunManifest | null): string | null {
    if (!m) return null;
    return `${m.model}:${m.runId}`;
  }

  /**
   * Switches to a new model or run manifest.
   * When `deferDisposeUntilReady` is true, old GPU textures are retired into a
   * staging list and disposed on `flushRetiredTextures()` once the new model's
   * first frame binds — preventing black/empty flashes while still guaranteeing
   * full GPU texture disposal on model switch.
   */
  setManifest(next: SerializedWeatherRunManifest | null, deferDisposeUntilReady = true): void {
    const prevKey = this.manifestIdentity(this.manifest);
    const nextKey = this.manifestIdentity(next);

    if (prevKey && prevKey !== nextKey) {
      if (deferDisposeUntilReady && next !== null) {
        // Retire old textures instead of destroying them mid-frame while shaders still sample them
        for (const entry of this.cache.values()) {
          this.retiredTextures.push(entry.texture);
        }
        this.cache.clear();
        this.inFlight.clear();
      } else {
        this.disposeAllTextures();
      }
    }
    this.manifest = next;
  }

  /** Disposes all retired textures from a previous model/run once new textures are bound. */
  flushRetiredTextures(): void {
    if (this.retiredTextures.length === 0) return;
    for (const tex of this.retiredTextures) {
      tex.dispose();
    }
    this.retiredTextures.length = 0;
  }

  hasRetiredTextures(): boolean {
    return this.retiredTextures.length > 0;
  }

  getManifest(): SerializedWeatherRunManifest | null {
    return this.manifest;
  }

  private cacheKey(frameIndex: number, variable: WeatherVariable): string {
    return `${this.manifestIdentity(this.manifest) ?? 'none'}:${frameIndex}:${variable}`;
  }

  getCached(frameIndex: number, variable: WeatherVariable): LoadedWeatherTexture | null {
    const key = this.cacheKey(frameIndex, variable);
    const entry = this.cache.get(key);
    if (!entry) return null;
    entry.lastUsed = ++this.useCounter;
    return entry;
  }

  isLoadingFrame(frameA: number, frameB: number, activeVars: readonly WeatherVariable[]): boolean {
    if (!this.manifest || activeVars.length === 0) return false;
    for (const v of activeVars) {
      if (!this.getCached(frameA, v) || !this.getCached(frameB, v)) {
        return true;
      }
    }
    return false;
  }

  /**
   * Ensures textures for the active frame pair + next 2 lookahead frames are loading.
   */
  preloadAround(
    frameA: number,
    frameB: number,
    activeVars: readonly WeatherVariable[],
  ): void {
    if (!this.manifest || activeVars.length === 0) return;
    const totalFrames = this.manifest.frames.length;
    if (totalFrames === 0) return;

    const targetFrames = new Set<number>([
      frameA,
      frameB,
      Math.min(totalFrames - 1, frameB + 1),
      Math.min(totalFrames - 1, frameB + 2),
    ]);

    for (const fIdx of targetFrames) {
      for (const variable of activeVars) {
        void this.ensureLoaded(fIdx, variable);
      }
    }
  }

  /**
   * Lazily loads reference frame textures (e.g. +00h, previous frame, or 24h earlier)
   * and protects them from LRU eviction while Change-over-time mode is active.
   */
  preloadReferenceFrames(
    refFrameA: number,
    refFrameB: number,
    variable: WeatherVariable,
  ): void {
    if (!this.manifest) return;
    this.protectedFrames.clear();
    this.protectedFrames.add(refFrameA);
    this.protectedFrames.add(refFrameB);
    void this.ensureLoaded(refFrameA, variable);
    if (refFrameB !== refFrameA) {
      void this.ensureLoaded(refFrameB, variable);
    }
  }

  clearProtectedFrames(): void {
    this.protectedFrames.clear();
  }

  private ensureLoaded(
    frameIndex: number,
    variable: WeatherVariable,
  ): Promise<LoadedWeatherTexture | null> {
    if (!this.manifest) return Promise.resolve(null);
    const frame = this.manifest.frames[frameIndex];
    const meta = frame?.files?.[variable];
    if (!meta) return Promise.resolve(null);

    const key = this.cacheKey(frameIndex, variable);
    const cached = this.cache.get(key);
    if (cached) {
      cached.lastUsed = ++this.useCounter;
      return Promise.resolve(cached);
    }

    const existingPromise = this.inFlight.get(key);
    if (existingPromise) {
      return existingPromise;
    }

    const manifestKeyAtStart = this.manifestIdentity(this.manifest);
    const url = `${getApiBaseUrl()}${meta.texture}`;

    const promise = new Promise<LoadedWeatherTexture | null>((resolve) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.decoding = 'async';

      img.onload = () => {
        this.inFlight.delete(key);

        if (this.manifestIdentity(this.manifest) !== manifestKeyAtStart) {
          resolve(null);
          return;
        }

        const width = img.naturalWidth || 720;
        const height = img.naturalHeight || 361;

        let pixels = new Uint8ClampedArray(width * height * 4);
        if (this.scratchCtx) {
          if (this.scratchCanvas.width !== width || this.scratchCanvas.height !== height) {
            this.scratchCanvas.width = width;
            this.scratchCanvas.height = height;
          }
          this.scratchCtx.clearRect(0, 0, width, height);
          this.scratchCtx.drawImage(img, 0, 0, width, height);
          pixels = this.scratchCtx.getImageData(0, 0, width, height).data;
        }

        const texture = new THREE.Texture(img);
        texture.wrapS = THREE.RepeatWrapping;
        texture.wrapT = THREE.ClampToEdgeWrapping;
        texture.minFilter = THREE.LinearMipmapLinearFilter;
        texture.magFilter = THREE.LinearFilter;
        texture.generateMipmaps = true;
        texture.flipY = true;
        texture.colorSpace = THREE.NoColorSpace;
        texture.needsUpdate = true;

        const entry: LoadedWeatherTexture = {
          texture,
          pixels,
          width,
          height,
          meta,
          lastUsed: ++this.useCounter,
          // RGBA8 + 33% mipmap chain
          estimatedBytes: Math.round(width * height * 4 * 1.333),
        };

        this.cache.set(key, entry);
        this.evictIfNeeded(frameIndex);
        this.onReadyCallback?.();
        resolve(entry);
      };

      img.onerror = () => {
        this.inFlight.delete(key);
        resolve(null);
      };

      img.src = url;
    });

    this.inFlight.set(key, promise);
    return promise;
  }

  private evictIfNeeded(protectedFrame: number): void {
    if (this.cache.size <= MAX_CACHED_TEXTURES) return;

    const candidates = Array.from(this.cache.entries())
      .filter(([key]) => {
        if (key.includes(`:${protectedFrame}:`)) return false;
        for (const pf of this.protectedFrames) {
          if (key.includes(`:${pf}:`)) return false;
        }
        return true;
      })
      .sort((a, b) => a[1].lastUsed - b[1].lastUsed);

    while (this.cache.size > MAX_CACHED_TEXTURES && candidates.length > 0) {
      const [evictKey, entry] = candidates.shift()!;
      entry.texture.dispose();
      this.cache.delete(evictKey);
    }
  }

  /**
   * Samples one physical scalar quantity (temp °C, wind speed m/s, or pressure hPa)
   * directly from cached CPU pixel buffers (zero network calls).
   */
  samplePhysicalValue(
    variable: 'temp' | 'wind' | 'pressure',
    lat: number,
    lng: number,
    frameA: number,
    frameB: number,
    mix: number,
  ): number | null {
    const a = this.getCached(frameA, variable);
    const b = this.getCached(frameB, variable) ?? a;
    if (!a || !b) return null;

    const u = (((lng + 180) / 360) % 1 + 1) % 1;
    const pyA = ((90 - lat) / 180) * (a.height - 1);
    const pyB = ((90 - lat) / 180) * (b.height - 1);

    if (variable === 'wind') {
      // B channel stores quantized wind speed [0 .. speedMax] m/s
      const sNA = bilinearSampleChannel(a.pixels, a.width, a.height, u, pyA, 2);
      const sNB = bilinearSampleChannel(b.pixels, b.width, b.height, u, pyB, 2);
      const sA = sNA * (a.meta.speedMax ?? 42);
      const sB = sNB * (b.meta.speedMax ?? a.meta.speedMax ?? 42);
      return sA * (1 - mix) + sB * mix;
    }

    const nA = bilinearSampleChannel(a.pixels, a.width, a.height, u, pyA, 0);
    const nB = bilinearSampleChannel(b.pixels, b.width, b.height, u, pyB, 0);
    const minA = a.meta.min ?? 0;
    const maxA = a.meta.max ?? 1;
    const minB = b.meta.min ?? minA;
    const maxB = b.meta.max ?? maxA;
    const vA = minA + nA * (maxA - minA);
    const vB = minB + nB * (maxB - minB);
    return vA * (1 - mix) + vB * mix;
  }

  /**
   * Samples interpolated weather values directly from already-loaded texture buffers
   * (zero network calls) for the desktop hover / mobile tap point probe.
   */
  sampleAtLatLng(
    lat: number,
    lng: number,
    frameA: number,
    frameB: number,
    mix: number,
    activeVars: readonly WeatherVariable[],
  ): PointProbeResult | null {
    if (!this.manifest || activeVars.length === 0) {
      return null;
    }

    const u = (((lng + 180) / 360) % 1 + 1) % 1;
    const result: PointProbeResult = { lat, lng };
    let hasAnyValue = false;

    const sampleScalar = (variable: WeatherVariable): number | null => {
      const a = this.getCached(frameA, variable);
      const b = this.getCached(frameB, variable) ?? a;
      if (!a || !b) return null;

      const pyA = ((90 - lat) / 180) * (a.height - 1);
      const pyB = ((90 - lat) / 180) * (b.height - 1);

      const nA = bilinearSampleChannel(a.pixels, a.width, a.height, u, pyA, 0);
      const nB = bilinearSampleChannel(b.pixels, b.width, b.height, u, pyB, 0);

      const minA = a.meta.min ?? 0;
      const maxA = a.meta.max ?? 1;
      const minB = b.meta.min ?? minA;
      const maxB = b.meta.max ?? maxA;

      const vA = minA + nA * (maxA - minA);
      const vB = minB + nB * (maxB - minB);
      return vA * (1 - mix) + vB * mix;
    };

    for (const variable of activeVars) {
      if (variable === 'wind') {
        const a = this.getCached(frameA, 'wind');
        const b = this.getCached(frameB, 'wind') ?? a;
        if (a && b) {
          const pyA = ((90 - lat) / 180) * (a.height - 1);
          const pyB = ((90 - lat) / 180) * (b.height - 1);

          const uNA = bilinearSampleChannel(a.pixels, a.width, a.height, u, pyA, 0);
          const vNA = bilinearSampleChannel(a.pixels, a.width, a.height, u, pyA, 1);
          const uNB = bilinearSampleChannel(b.pixels, b.width, b.height, u, pyB, 0);
          const vNB = bilinearSampleChannel(b.pixels, b.width, b.height, u, pyB, 1);

          const uA = (a.meta.uMin ?? -30) + uNA * ((a.meta.uMax ?? 30) - (a.meta.uMin ?? -30));
          const vA = (a.meta.vMin ?? -30) + vNA * ((a.meta.vMax ?? 30) - (a.meta.vMin ?? -30));
          const uB = (b.meta.uMin ?? -30) + uNB * ((b.meta.uMax ?? 30) - (b.meta.uMin ?? -30));
          const vB = (b.meta.vMin ?? -30) + vNB * ((b.meta.vMax ?? 30) - (b.meta.vMin ?? -30));

          const uMs = uA * (1 - mix) + uB * mix;
          const vMs = vA * (1 - mix) + vB * mix;
          const speedMs = Math.hypot(uMs, vMs);
          const dirFrom = (Math.atan2(-uMs, -vMs) * 180 / Math.PI + 360) % 360;

          result.wind = {
            uMs,
            vMs,
            speedMs,
            speedKt: speedMs * 1.94384,
            directionDeg: dirFrom,
            compass: directionToCompass(dirFrom),
          };
          hasAnyValue = true;
        }
      } else if (variable === 'temp') {
        const val = sampleScalar('temp');
        if (val !== null) {
          result.tempC = val;
          hasAnyValue = true;
        }
      } else if (variable === 'clouds') {
        const val = sampleScalar('clouds');
        if (val !== null) {
          result.cloudPct = Math.max(0, Math.min(100, val));
          hasAnyValue = true;
        }
      } else if (variable === 'precip') {
        const val = sampleScalar('precip');
        if (val !== null) {
          result.precipMmH = Math.max(0, val);
          hasAnyValue = true;
        }
      } else if (variable === 'pressure') {
        const val = sampleScalar('pressure');
        if (val !== null) {
          result.pressureHpa = val;
          hasAnyValue = true;
        }
      }
    }

    return hasAnyValue ? result : null;
  }

  getEstimatedTextureMemoryMB(): number {
    let totalBytes = 0;
    for (const entry of this.cache.values()) {
      totalBytes += entry.estimatedBytes;
    }
    return totalBytes / (1024 * 1024);
  }

  disposeAllTextures(): void {
    this.flushRetiredTextures();
    for (const entry of this.cache.values()) {
      entry.texture.dispose();
    }
    this.cache.clear();
    this.inFlight.clear();
  }

  dispose(): void {
    this.disposeAllTextures();
    this.manifest = null;
  }
}
