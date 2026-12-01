import type {
  SerializedWeatherRunManifest,
  WeatherFrameFile,
} from '@disaster-globe/shared';
import type { DiffVariable } from './weatherOverlayLayer';
import {
  findFrameBracketForValidTime,
  type FrameBracket,
} from './weatherTextureManager';

export type ContrastMode = 'fixed' | 'auto';
export type ChangeReferenceMode = 'start' | 'prev' | '24h';
export type ScalarContrastVariable = 'temp' | 'clouds' | 'precip' | 'pressure';

export interface DisplayRange {
  min: number;
  max: number;
}

export interface ReferenceFrameResult extends FrameBracket {
  mode: ChangeReferenceMode;
  clampedToStart: boolean;
  shortLabel: string;
}

export const FIXED_DISPLAY_RANGES: Record<ScalarContrastVariable, DisplayRange> = {
  temp: { min: -40, max: 45 },
  clouds: { min: 0, max: 100 },
  precip: { min: 0, max: 25 },
  pressure: { min: 970, max: 1045 },
};

export const AUTO_MIN_SPAN: Record<ScalarContrastVariable, number> = {
  temp: 6,
  clouds: 15,
  precip: 1.5,
  pressure: 12,
};

export const AUTO_DIFF_MIN_MAX_ABS: Record<DiffVariable, number> = {
  temp: 2.0,
  wind: 3.0,
  pressure: 3.0,
};

export const CHANGE_DEFAULT_MAX_ABS: Record<DiffVariable, number> = {
  temp: 8,
  wind: 12,
  pressure: 10,
};

export const CHANGE_REF_LABELS: Record<ChangeReferenceMode, string> = {
  start: '+00h (start)',
  prev: 'Previous frame',
  '24h': '24 h earlier',
};

// Reusable 256-bin histogram scratch buffer (avoids allocations when scanning cached frames)
const _hist256 = new Int32Array(256);

function quantileFromHist(hist: Int32Array, total: number, pct: number): number {
  if (total <= 0) return 0;
  const target = (Math.max(0, Math.min(100, pct)) / 100) * total;
  let cum = 0;
  for (let bin = 0; bin < 256; bin++) {
    const count = hist[bin];
    if (count === 0) continue;
    const prevCum = cum;
    cum += count;
    if (cum >= target) {
      const frac = count > 0 ? Math.max(0, Math.min(1, (target - prevCum) / count)) : 0;
      return Math.min(255, bin + frac);
    }
  }
  return 255;
}

/**
 * Computes the [lowPct, highPct] (default 2nd–98th) physical percentile range from an
 * 8-bit RGBA weather texture buffer in O(N) time using a 256-bin histogram.
 *
 * For precipitation, dry pixels (<= 0.12 mm/h) are excluded when sufficient wet pixels
 * exist so the ramp stretches actual rainfall intensity while keeping dry pixels transparent.
 */
export function computePercentileRangeFromPixels(
  pixels: Uint8ClampedArray,
  width: number,
  height: number,
  variable: ScalarContrastVariable,
  meta: Pick<WeatherFrameFile, 'min' | 'max'> | undefined,
  lowPct = 2,
  highPct = 98,
): DisplayRange {
  const fixed = FIXED_DISPLAY_RANGES[variable];
  const minVal = meta?.min ?? fixed.min;
  const maxVal = meta?.max ?? fixed.max;
  const span = maxVal - minVal;

  if (width <= 0 || height <= 0 || pixels.length < width * height * 4 || span <= 1e-6) {
    return { min: fixed.min, max: fixed.max };
  }

  _hist256.fill(0);
  const totalPixels = width * height;
  let counted = 0;

  if (variable === 'precip') {
    const dryCutoffNorm = (0.12 - minVal) / span;
    const dryCutoffByte = Math.max(1, Math.ceil(dryCutoffNorm * 255));
    for (let p = 0; p < totalPixels; p++) {
      const byteVal = pixels[p * 4];
      if (byteVal >= dryCutoffByte) {
        _hist256[byteVal]++;
        counted++;
      }
    }
    if (counted < 32) {
      // Mostly/completely dry frame: keep gentle radar sensitivity without dividing by ~0
      return { min: 0.12, max: 5.0 };
    }
  } else {
    for (let p = 0; p < totalPixels; p++) {
      _hist256[pixels[p * 4]]++;
    }
    counted = totalPixels;
  }

  const lowBin = quantileFromHist(_hist256, counted, lowPct);
  const highBin = quantileFromHist(_hist256, counted, highPct);

  let pLow = minVal + (lowBin / 255) * span;
  let pHigh = minVal + (highBin / 255) * span;

  if (variable === 'clouds') {
    pLow = Math.max(0, Math.min(100, pLow));
    pHigh = Math.max(0, Math.min(100, pHigh));
  } else if (variable === 'precip') {
    pLow = Math.max(0.12, pLow);
  }

  const minSpan = AUTO_MIN_SPAN[variable];
  if (pHigh - pLow < minSpan) {
    const mid = 0.5 * (pLow + pHigh);
    pLow = mid - minSpan * 0.5;
    pHigh = mid + minSpan * 0.5;
    if (variable === 'clouds') {
      pLow = Math.max(0, pLow);
      pHigh = Math.min(100, Math.max(pLow + minSpan, pHigh));
    } else if (variable === 'precip') {
      pLow = Math.max(0.12, pLow);
      pHigh = pLow + minSpan;
    }
  }

  return { min: pLow, max: pHigh };
}

/**
 * Computes the symmetric 98th percentile of |value(now) - value(ref)| for Auto contrast
 * in Change over time / Difference mode. Always returns a finite positive maxAbs >= floor.
 */
export function computeDeltaPercentileMaxAbs(
  pixelsNow: Uint8ClampedArray,
  metaNow: Pick<WeatherFrameFile, 'min' | 'max' | 'speedMax'> | undefined,
  pixelsRef: Uint8ClampedArray,
  metaRef: Pick<WeatherFrameFile, 'min' | 'max' | 'speedMax'> | undefined,
  width: number,
  height: number,
  variable: DiffVariable,
  pct = 98,
): number {
  const floor = AUTO_DIFF_MIN_MAX_ABS[variable];
  const fallback = CHANGE_DEFAULT_MAX_ABS[variable];
  const totalPixels = width * height;
  if (
    width <= 0 ||
    height <= 0 ||
    pixelsNow.length < totalPixels * 4 ||
    pixelsRef.length < totalPixels * 4
  ) {
    return fallback;
  }

  const channelOffset = variable === 'wind' ? 2 : 0; // B channel holds wind speed
  const minA = variable === 'wind' ? 0 : (metaNow?.min ?? (variable === 'temp' ? -40 : 950));
  const maxA = variable === 'wind' ? (metaNow?.speedMax ?? 42) : (metaNow?.max ?? (variable === 'temp' ? 45 : 1055));
  const minB = variable === 'wind' ? 0 : (metaRef?.min ?? minA);
  const maxB = variable === 'wind' ? (metaRef?.speedMax ?? maxA) : (metaRef?.max ?? maxA);
  const spanA = maxA - minA;
  const spanB = maxB - minB;

  const upperCap = variable === 'temp' ? 40 : variable === 'wind' ? 35 : 40;
  _hist256.fill(0);
  let counted = 0;

  // Stride 2 samples ~65k evenly distributed pixels across the globe (< 0.4 ms)
  const stride = totalPixels > 80_000 ? 2 : 1;
  for (let p = 0; p < totalPixels; p += stride) {
    const idx = p * 4 + channelOffset;
    const vA = minA + (pixelsNow[idx] / 255) * spanA;
    const vB = minB + (pixelsRef[idx] / 255) * spanB;
    const absDelta = Math.abs(vA - vB);
    const bin = Math.min(255, Math.floor((absDelta / upperCap) * 255));
    _hist256[bin]++;
    counted++;
  }

  const qBin = quantileFromHist(_hist256, counted, pct);
  const qVal = (qBin / 255) * upperCap;
  return Math.max(floor, Math.min(upperCap, qVal));
}

/**
 * Exponentially smooths `current` toward `target` in place (zero allocations per frame).
 */
export function stepSmoothedRange(
  current: DisplayRange,
  target: DisplayRange,
  deltaSec: number,
  tauSec = 0.22,
): boolean {
  const dt = Math.max(0, Math.min(0.25, deltaSec));
  if (dt <= 0) return false;
  const alpha = 1 - Math.exp(-dt / Math.max(0.01, tauSec));

  const dMin = target.min - current.min;
  const dMax = target.max - current.max;
  if (Math.abs(dMin) < 1e-3 && Math.abs(dMax) < 1e-3) {
    const changed = current.min !== target.min || current.max !== target.max;
    current.min = target.min;
    current.max = target.max;
    return changed;
  }

  current.min += dMin * alpha;
  current.max += dMax * alpha;
  return true;
}

export function stepSmoothedScalar(
  current: number,
  target: number,
  deltaSec: number,
  tauSec = 0.22,
): number {
  const dt = Math.max(0, Math.min(0.25, deltaSec));
  if (dt <= 0) return current;
  const diff = target - current;
  if (Math.abs(diff) < 1e-3) return target;
  const alpha = 1 - Math.exp(-dt / Math.max(0.01, tauSec));
  return current + diff * alpha;
}

export function interpolateDisplayRange(
  a: DisplayRange,
  b: DisplayRange,
  mix: number,
  out: DisplayRange,
): DisplayRange {
  const t = Math.max(0, Math.min(1, mix));
  out.min = a.min + (b.min - a.min) * t;
  out.max = a.max + (b.max - a.max) * t;
  return out;
}

/**
 * Resolves the exact reference frame bracket for "Change over time" mode:
 * - 'start': +00h (frame 0)
 * - 'prev': one forecast step earlier (fractional position - 1, clamped at 0)
 * - '24h': 24 hours earlier than validTimeMs (clamped to +00h if < 24h from run start)
 */
export function resolveReferenceBracket(
  manifest: SerializedWeatherRunManifest | null,
  current: FrameBracket | null,
  mode: ChangeReferenceMode,
): ReferenceFrameResult | null {
  if (!manifest || !current || manifest.frames.length === 0) {
    return null;
  }

  const frames = manifest.frames;
  const firstFrame = frames[0];
  const firstMs = Date.parse(firstFrame.validTime);
  const fmtFh = (h: number) => `+${String(Math.max(0, Math.round(h))).padStart(2, '0')}h`;

  if (mode === 'start') {
    return {
      frameA: 0,
      frameB: 0,
      mix: 0,
      validTimeMs: firstMs,
      forecastHour: firstFrame.forecastHour,
      mode,
      clampedToStart: false,
      shortLabel: fmtFh(firstFrame.forecastHour),
    };
  }

  if (mode === 'prev') {
    const maxIdx = frames.length - 1;
    const currentPos = Math.max(0, Math.min(maxIdx, current.frameA + current.mix));
    const prevPos = Math.max(0, currentPos - 1);
    const clampedToStart = currentPos < 1;
    const fA = Math.floor(prevPos);
    const fB = Math.min(maxIdx, fA + 1);
    const mix = prevPos - fA;
    const tA = Date.parse(frames[fA].validTime);
    const tB = Date.parse(frames[fB].validTime);
    const fhA = frames[fA].forecastHour;
    const fhB = frames[fB].forecastHour;
    const fh = Math.round(fhA + (fhB - fhA) * mix);
    return {
      frameA: fA,
      frameB: fB,
      mix,
      validTimeMs: tA + (tB - tA) * mix,
      forecastHour: fh,
      mode,
      clampedToStart,
      shortLabel: fmtFh(fh),
    };
  }

  // '24h': 24 hours earlier than current validTimeMs
  const targetRefMs = current.validTimeMs - 24 * 3_600_000;
  const clampedToStart = targetRefMs <= firstMs;
  const bracket = findFrameBracketForValidTime(manifest, targetRefMs);
  if (!bracket) return null;

  return {
    ...bracket,
    mode,
    clampedToStart,
    shortLabel: fmtFh(bracket.forecastHour),
  };
}

export interface ChangeDeltaValue {
  valueNow: number;
  valueRef: number;
  delta: number;
}

export function computeChangeDelta(
  valueNow: number | null,
  valueRef: number | null,
): ChangeDeltaValue | null {
  if (
    valueNow === null ||
    valueRef === null ||
    !Number.isFinite(valueNow) ||
    !Number.isFinite(valueRef)
  ) {
    return null;
  }
  return {
    valueNow,
    valueRef,
    delta: valueNow - valueRef,
  };
}
