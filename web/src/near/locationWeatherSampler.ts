import type {
  SerializedWeatherRunManifest,
  WeatherFrameFile,
  WeatherVariable,
} from '@disaster-globe/shared';
import { getApiBaseUrl } from '../api';
import {
  findFrameBracketForValidTime,
  type WeatherTextureManager,
} from '../weather/weatherTextureManager';
import type { LocalWeatherAtTime } from './relevanceEngine';

export interface LocationForecastPoint {
  frameIndex: number;
  forecastHour: number;
  validTimeMs: number;
  tempC: number | null;
  windMs: number | null;
  precipMmH: number | null;
  pressureHpa: number | null;
}

export interface LocationForecastSeries {
  model: string;
  runId: string;
  points: LocationForecastPoint[];
  targetFrameCount: number;
  loadedFrameCount: number;
  loading: boolean;
}

interface CpuDecodedGrid {
  pixels: Uint8ClampedArray;
  width: number;
  height: number;
  meta: WeatherFrameFile;
}

const FORECAST_VARS: readonly WeatherVariable[] = ['temp', 'wind', 'precip', 'pressure'];

function bilinearChannel(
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

function sampleGridValue(
  grid: CpuDecodedGrid,
  variable: WeatherVariable,
  lat: number,
  lon: number,
): number {
  const u = (((lon + 180) / 360) % 1 + 1) % 1;
  const py = ((90 - lat) / 180) * (grid.height - 1);

  if (variable === 'wind') {
    const uN = bilinearChannel(grid.pixels, grid.width, grid.height, u, py, 0);
    const vN = bilinearChannel(grid.pixels, grid.width, grid.height, u, py, 1);
    const uMs = (grid.meta.uMin ?? -30) + uN * ((grid.meta.uMax ?? 30) - (grid.meta.uMin ?? -30));
    const vMs = (grid.meta.vMin ?? -30) + vN * ((grid.meta.vMax ?? 30) - (grid.meta.vMin ?? -30));
    return Math.hypot(uMs, vMs);
  }

  const n = bilinearChannel(grid.pixels, grid.width, grid.height, u, py, 0);
  const minV = grid.meta.min ?? 0;
  const maxV = grid.meta.max ?? 1;
  const val = minV + n * (maxV - minV);
  return variable === 'precip' ? Math.max(0, val) : val;
}

/**
 * Selects ~12-hour forecast steps from 0..120h (up to 11 timestamps) so the 5-day
 * meteogram gives full 5-day coverage while keeping background decoding very light.
 */
function pickFiveDayFrameIndices(manifest: SerializedWeatherRunManifest): number[] {
  const indices: number[] = [];
  for (let i = 0; i < manifest.frames.length; i++) {
    const fh = manifest.frames[i].forecastHour;
    if (fh > 120) continue;
    if (fh === 0 || fh % 12 === 0 || i === manifest.frames.length - 1) {
      indices.push(i);
    }
  }
  return indices;
}

/**
 * Samples local 5-day weather series strictly on the client from already-loaded
 * model textures (zero network on location set), with optional lazy background
 * Image decoding of static global forecast PNGs into CPU-only buffers (zero
 * WebGL GPU texture allocation, zero fetch/XHR, zero user coordinates ever sent).
 */
export class LocationWeatherSampler {
  private manifestKey: string | null = null;
  private cpuCache = new Map<string, CpuDecodedGrid>();
  private loadingToken = 0;
  private isBgLoading = false;
  private scratchCanvas: HTMLCanvasElement | null = null;
  private scratchCtx: CanvasRenderingContext2D | null = null;

  private getManifestKey(manifest: SerializedWeatherRunManifest | null): string | null {
    return manifest ? `${manifest.model}:${manifest.runId}` : null;
  }

  private ensureManifestFresh(manifest: SerializedWeatherRunManifest | null): void {
    const key = this.getManifestKey(manifest);
    if (key !== this.manifestKey) {
      this.loadingToken++;
      this.isBgLoading = false;
      this.cpuCache.clear();
      this.manifestKey = key;
    }
  }

  private getGrid(
    manifest: SerializedWeatherRunManifest,
    textureManager: WeatherTextureManager,
    frameIndex: number,
    variable: WeatherVariable,
  ): CpuDecodedGrid | null {
    // 1. Prefer already-loaded GPU texture CPU pixel buffer (zero network, zero decode)
    const cachedTex = textureManager.getCached(frameIndex, variable);
    if (cachedTex) {
      return {
        pixels: cachedTex.pixels,
        width: cachedTex.width,
        height: cachedTex.height,
        meta: cachedTex.meta,
      };
    }

    // 2. Fall back to CPU-only decoded buffer if background frame loader fetched it
    const k = `${this.getManifestKey(manifest)}:${frameIndex}:${variable}`;
    return this.cpuCache.get(k) ?? null;
  }

  /**
   * Synchronous zero-network sample of all currently cached 5-day forecast frames.
   */
  sampleSeriesNow(
    lat: number,
    lon: number,
    manifest: SerializedWeatherRunManifest | null,
    textureManager: WeatherTextureManager,
  ): LocationForecastSeries | null {
    this.ensureManifestFresh(manifest);
    if (!manifest || manifest.frames.length === 0) {
      return null;
    }

    const targetIndices = pickFiveDayFrameIndices(manifest);
    const points: LocationForecastPoint[] = [];
    let loadedFrames = 0;

    for (const idx of targetIndices) {
      const frame = manifest.frames[idx];
      const tempGrid = this.getGrid(manifest, textureManager, idx, 'temp');
      const windGrid = this.getGrid(manifest, textureManager, idx, 'wind');
      const precipGrid = this.getGrid(manifest, textureManager, idx, 'precip');
      const pressGrid = this.getGrid(manifest, textureManager, idx, 'pressure');

      const hasCore = Boolean(tempGrid || windGrid || precipGrid);
      if (tempGrid && windGrid && precipGrid) {
        loadedFrames++;
      }

      if (hasCore) {
        points.push({
          frameIndex: idx,
          forecastHour: frame.forecastHour,
          validTimeMs: Date.parse(frame.validTime),
          tempC: tempGrid ? sampleGridValue(tempGrid, 'temp', lat, lon) : null,
          windMs: windGrid ? sampleGridValue(windGrid, 'wind', lat, lon) : null,
          precipMmH: precipGrid ? sampleGridValue(precipGrid, 'precip', lat, lon) : null,
          pressureHpa: pressGrid ? sampleGridValue(pressGrid, 'pressure', lat, lon) : null,
        });
      }
    }

    return {
      model: manifest.model,
      runId: manifest.runId,
      points,
      targetFrameCount: targetIndices.length,
      loadedFrameCount: loadedFrames,
      loading: this.isBgLoading && loadedFrames < targetIndices.length,
    };
  }

  /**
   * Synchronous zero-network sample at an arbitrary validTimeMs (used for cyclone
   * closest-approach local wind and pressure estimates).
   */
  sampleAtValidTime(
    lat: number,
    lon: number,
    validTimeMs: number,
    manifest: SerializedWeatherRunManifest | null,
    textureManager: WeatherTextureManager,
  ): LocalWeatherAtTime | null {
    this.ensureManifestFresh(manifest);
    if (!manifest || manifest.frames.length === 0) return null;

    const bracket = findFrameBracketForValidTime(manifest, validTimeMs);
    if (!bracket) return null;

    const sampleVar = (v: WeatherVariable): number | null => {
      const gA = this.getGrid(manifest, textureManager, bracket.frameA, v);
      const gB = this.getGrid(manifest, textureManager, bracket.frameB, v) ?? gA;
      if (!gA || !gB) return null;
      const vA = sampleGridValue(gA, v, lat, lon);
      const vB = sampleGridValue(gB, v, lat, lon);
      return vA * (1 - bracket.mix) + vB * bracket.mix;
    };

    const windMs = sampleVar('wind');
    const pressureHpa = sampleVar('pressure');
    const tempC = sampleVar('temp');
    if (windMs === null && pressureHpa === null && tempC === null) {
      return null;
    }
    return { windMs, pressureHpa, tempC };
  }

  private decodeStaticPngToCpu(url: string, meta: WeatherFrameFile): Promise<CpuDecodedGrid | null> {
    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.decoding = 'async';

      img.onload = () => {
        const w = img.naturalWidth || 720;
        const h = img.naturalHeight || 361;
        if (!this.scratchCanvas) {
          this.scratchCanvas = document.createElement('canvas');
          this.scratchCtx = this.scratchCanvas.getContext('2d', { willReadFrequently: true });
        }
        if (!this.scratchCtx) {
          resolve(null);
          return;
        }
        if (this.scratchCanvas.width !== w || this.scratchCanvas.height !== h) {
          this.scratchCanvas.width = w;
          this.scratchCanvas.height = h;
        }
        this.scratchCtx.clearRect(0, 0, w, h);
        this.scratchCtx.drawImage(img, 0, 0, w, h);
        const pixels = this.scratchCtx.getImageData(0, 0, w, h).data;
        resolve({ pixels, width: w, height: h, meta });
      };

      img.onerror = () => resolve(null);
      img.src = url;
    });
  }

  /**
   * Lazily decodes remaining static global forecast PNGs in the background
   * (zero fetch/XHR, zero GPU texture allocation, zero coordinates sent).
   */
  async loadRemainingFramesInBackground(
    manifest: SerializedWeatherRunManifest | null,
    textureManager: WeatherTextureManager,
    onProgress: () => void,
  ): Promise<void> {
    this.ensureManifestFresh(manifest);
    if (!manifest || manifest.frames.length === 0) return;

    const myToken = ++this.loadingToken;
    const mKey = this.getManifestKey(manifest);
    const targetIndices = pickFiveDayFrameIndices(manifest);

    const queue: Array<{ frameIndex: number; variable: WeatherVariable; meta: WeatherFrameFile }> = [];
    for (const idx of targetIndices) {
      const frame = manifest.frames[idx];
      for (const variable of FORECAST_VARS) {
        const meta = frame?.files?.[variable];
        if (!meta) continue;
        if (this.getGrid(manifest, textureManager, idx, variable)) continue;
        queue.push({ frameIndex: idx, variable, meta });
      }
    }

    if (queue.length === 0) {
      this.isBgLoading = false;
      onProgress();
      return;
    }

    this.isBgLoading = true;
    onProgress();

    const CONCURRENCY = 2;
    let cursor = 0;

    const worker = async (): Promise<void> => {
      while (cursor < queue.length) {
        if (myToken !== this.loadingToken || this.manifestKey !== mKey) return;
        const job = queue[cursor++];
        const url = `${getApiBaseUrl()}${job.meta.texture}`;
        const decoded = await this.decodeStaticPngToCpu(url, job.meta);
        if (myToken !== this.loadingToken || this.manifestKey !== mKey) return;
        if (decoded) {
          this.cpuCache.set(`${mKey}:${job.frameIndex}:${job.variable}`, decoded);
          onProgress();
        }
      }
    };

    await Promise.all(Array.from({ length: Math.min(CONCURRENCY, queue.length) }, () => worker()));

    if (myToken === this.loadingToken && this.manifestKey === mKey) {
      this.isBgLoading = false;
      onProgress();
    }
  }

  cancelBackgroundLoads(): void {
    this.loadingToken++;
    this.isBgLoading = false;
  }

  dispose(): void {
    this.cancelBackgroundLoads();
    this.cpuCache.clear();
    this.scratchCanvas = null;
    this.scratchCtx = null;
  }
}
