import { describe, expect, it } from 'vitest';
import type { SerializedWeatherRunManifest, WeatherFrameFile } from '@disaster-globe/shared';
import {
  AUTO_DIFF_MIN_MAX_ABS,
  AUTO_MIN_SPAN,
  computeChangeDelta,
  computeDeltaPercentileMaxAbs,
  computePercentileRangeFromPixels,
  interpolateDisplayRange,
  resolveReferenceBracket,
  stepSmoothedRange,
  stepSmoothedScalar,
  type DisplayRange,
} from '../changeAndContrast';
import { formatPointProbeHtml } from '../pointProbe';
import type { FrameBracket } from '../weatherTextureManager';

function makePixels(width: number, height: number, fillByte: (index: number) => [number, number, number, number]): Uint8ClampedArray {
  const buf = new Uint8ClampedArray(width * height * 4);
  const total = width * height;
  for (let i = 0; i < total; i++) {
    const [r, g, b, a] = fillByte(i);
    buf[i * 4] = r;
    buf[i * 4 + 1] = g;
    buf[i * 4 + 2] = b;
    buf[i * 4 + 3] = a;
  }
  return buf;
}

function makeManifest(stepHours: number, count: number): SerializedWeatherRunManifest {
  const startMs = Date.parse('2026-11-30T00:00:00Z');
  const stubFile = (name: string, unit: string, min: number, max: number): WeatherFrameFile => ({
    texture: `/weather/${name}.png`,
    meta: `/weather/${name}.json`,
    unit,
    min,
    max,
  });
  const frames = [];
  for (let i = 0; i < count; i++) {
    const fh = i * stepHours;
    frames.push({
      forecastHour: fh,
      validTime: new Date(startMs + fh * 3_600_000).toISOString(),
      files: {
        wind: { ...stubFile('wind', 'm/s', -30, 30), speedMax: 42 },
        temp: stubFile('temp', '°C', -40, 45),
        clouds: stubFile('clouds', '%', 0, 100),
        precip: stubFile('precip', 'mm/h', 0, 25),
        pressure: stubFile('pressure', 'hPa', 950, 1055),
      },
    });
  }
  return {
    model: stepHours === 3 ? 'gfs' : 'ifs',
    runId: '2026-11-30T00-00-00Z',
    runTime: '2026-11-30T00:00:00Z',
    cycle: '00Z',
    status: 'complete',
    resolutionDeg: 0.5,
    grid: {
      width: 720,
      height: 361,
      resolutionDeg: 0.5,
      lonMin: -180,
      lonMax: 180,
      latMin: -90,
      latMax: 90,
    },
    stepHours,
    variables: ['wind', 'temp', 'clouds', 'precip', 'pressure'],
    frames,
  };
}

describe('computePercentileRangeFromPixels (2nd–98th percentile stretch)', () => {
  it('computes accurate 2nd–98th percentile bounds on a linear temperature field', () => {
    // 1000 pixels evenly distributed from byte 0 (-40°C) to byte 255 (+45°C)
    const pixels = makePixels(100, 10, (i) => {
      const byteVal = Math.floor((i / 1000) * 256);
      return [byteVal, 0, 0, 255];
    });
    const range = computePercentileRangeFromPixels(
      pixels,
      100,
      10,
      'temp',
      { min: -40, max: 45 },
    );

    // 2% of 85°C span ≈ -38.3°C; 98% ≈ +43.3°C
    expect(range.min).toBeGreaterThan(-39.5);
    expect(range.min).toBeLessThan(-37.0);
    expect(range.max).toBeGreaterThan(42.0);
    expect(range.max).toBeLessThan(44.5);
  });

  it('clips extreme 1% outlier spikes at both tails', () => {
    // 1000 pixels: 10 pixels at byte 0 (-40°C), 980 pixels linearly in byte 100..150, 10 pixels at byte 255 (+45°C)
    const pixels = makePixels(100, 10, (i) => {
      if (i < 10) return [0, 0, 0, 255];
      if (i >= 990) return [255, 0, 0, 255];
      const frac = (i - 10) / 980;
      const b = Math.round(100 + frac * 50);
      return [b, 0, 0, 255];
    });
    const range = computePercentileRangeFromPixels(
      pixels,
      100,
      10,
      'temp',
      { min: -40, max: 45 },
    );

    const expectedLow = -40 + (100 / 255) * 85; // ≈ -6.67°C
    const expectedHigh = -40 + (150 / 255) * 85; // ≈ +10.0°C
    expect(range.min).toBeGreaterThan(expectedLow - 1.5);
    expect(range.min).toBeLessThan(expectedLow + 2.5);
    expect(range.max).toBeGreaterThan(expectedHigh - 2.5);
    expect(range.max).toBeLessThan(expectedHigh + 1.5);
  });

  it('enforces minimum span on uniform/constant fields to avoid division near zero', () => {
    const pixels = makePixels(20, 20, () => [128, 0, 0, 255]);
    const tempRange = computePercentileRangeFromPixels(pixels, 20, 20, 'temp', { min: -40, max: 45 });
    const presRange = computePercentileRangeFromPixels(pixels, 20, 20, 'pressure', { min: 950, max: 1055 });
    const cloudRange = computePercentileRangeFromPixels(pixels, 20, 20, 'clouds', { min: 0, max: 100 });

    expect(tempRange.max - tempRange.min).toBeGreaterThanOrEqual(AUTO_MIN_SPAN.temp - 1e-6);
    expect(presRange.max - presRange.min).toBeGreaterThanOrEqual(AUTO_MIN_SPAN.pressure - 1e-6);
    expect(cloudRange.max - cloudRange.min).toBeGreaterThanOrEqual(AUTO_MIN_SPAN.clouds - 1e-6);
  });

  it('filters dry precipitation pixels when wet pixels exist and falls back cleanly on dry frames', () => {
    // 90% dry (byte 0), 10% wet spanning 2..12 mm/h on a 0..25 mm/h texture
    const wetPixels = makePixels(100, 10, (i) => {
      if (i < 900) return [0, 0, 0, 255];
      const frac = (i - 900) / 100;
      const mmH = 2 + frac * 10;
      const b = Math.round((mmH / 25) * 255);
      return [b, 0, 0, 255];
    });
    const wetRange = computePercentileRangeFromPixels(wetPixels, 100, 10, 'precip', { min: 0, max: 25 });
    expect(wetRange.min).toBeGreaterThan(1.5);
    expect(wetRange.min).toBeLessThan(3.0);
    expect(wetRange.max).toBeGreaterThan(10.5);
    expect(wetRange.max).toBeLessThan(12.5);

    // Completely dry globe
    const dryPixels = makePixels(40, 20, () => [0, 0, 0, 255]);
    const dryRange = computePercentileRangeFromPixels(dryPixels, 40, 20, 'precip', { min: 0, max: 25 });
    expect(dryRange).toEqual({ min: 0.12, max: 5.0 });
  });
});

describe('computeDeltaPercentileMaxAbs (symmetric diverging Auto contrast)', () => {
  it('computes 98th percentile of |now - ref| for temperature and ignores 1% spikes', () => {
    // 1000 pixels: 990 with +4.0°C warming, 10 spike pixels with +30°C
    const refPixels = makePixels(100, 10, () => [120, 0, 0, 255]); // 0°C
    const nowPixels = makePixels(100, 10, (i) => {
      if (i >= 990) return [210, 0, 0, 255]; // +30°C spike (1% of frame)
      return [132, 0, 0, 255]; // +4.0°C (12/255 * 85 = 4.0°C)
    });

    const maxAbs = computeDeltaPercentileMaxAbs(
      nowPixels,
      { min: -40, max: 45 },
      refPixels,
      { min: -40, max: 45 },
      100,
      10,
      'temp',
    );
    expect(maxAbs).toBeGreaterThan(3.5);
    expect(maxAbs).toBeLessThan(5.0);
  });

  it('samples the B channel (speedMax) for wind speed deltas and respects floor when frames match', () => {
    // 100 pixels with 0 m/s in ref, 10 m/s in now (on speedMax=40 -> byte 64 in B channel)
    const refWind = makePixels(10, 10, () => [128, 128, 0, 255]);
    const nowWind = makePixels(10, 10, () => [128, 128, 64, 255]);

    const windDeltaMax = computeDeltaPercentileMaxAbs(
      nowWind,
      { min: -30, max: 30, speedMax: 40 },
      refWind,
      { min: -30, max: 30, speedMax: 40 },
      10,
      10,
      'wind',
    );
    expect(windDeltaMax).toBeGreaterThan(9.5);
    expect(windDeltaMax).toBeLessThan(10.8);

    // Identical frames -> floor prevents zero division
    const zeroDeltaMax = computeDeltaPercentileMaxAbs(
      refWind,
      { min: -30, max: 30, speedMax: 40 },
      refWind,
      { min: -30, max: 30, speedMax: 40 },
      10,
      10,
      'wind',
    );
    expect(zeroDeltaMax).toBe(AUTO_DIFF_MIN_MAX_ABS.wind);
  });
});

describe('temporal smoothing & interpolation (zero flicker)', () => {
  it('converges smoothly and monotonically toward target range without overshoot', () => {
    const current: DisplayRange = { min: -40, max: 45 };
    const target: DisplayRange = { min: -10, max: 35 };

    let prevMin = current.min;
    let prevMax = current.max;
    for (let step = 0; step < 30; step++) {
      stepSmoothedRange(current, target, 1 / 60, 0.2);
      expect(current.min).toBeGreaterThanOrEqual(prevMin);
      expect(current.min).toBeLessThanOrEqual(target.min);
      expect(current.max).toBeLessThanOrEqual(prevMax);
      expect(current.max).toBeGreaterThanOrEqual(target.max);
      prevMin = current.min;
      prevMax = current.max;
    }

    // Converges cleanly after ~2s
    for (let step = 0; step < 150; step++) {
      stepSmoothedRange(current, target, 1 / 60, 0.2);
    }
    expect(current.min).toBeCloseTo(target.min, 2);
    expect(current.max).toBeCloseTo(target.max, 2);
  });

  it('smooths scalar maxAbs and interpolates ranges in place', () => {
    let val = 8;
    for (let i = 0; i < 60; i++) {
      val = stepSmoothedScalar(val, 4, 1 / 60, 0.2);
    }
    expect(val).toBeGreaterThan(4);
    expect(val).toBeLessThan(4.2);

    const out: DisplayRange = { min: 0, max: 0 };
    const ret = interpolateDisplayRange({ min: -20, max: 30 }, { min: -10, max: 40 }, 0.25, out);
    expect(ret).toBe(out);
    expect(out.min).toBeCloseTo(-17.5, 6);
    expect(out.max).toBeCloseTo(32.5, 6);
  });
});

describe('resolveReferenceBracket & delta math', () => {
  const gfs = makeManifest(3, 41); // 0..120h every 3h
  const ifs = makeManifest(6, 21); // 0..120h every 6h

  function bracketAtHour(manifest: SerializedWeatherRunManifest, hour: number): FrameBracket {
    const startMs = Date.parse(manifest.frames[0].validTime);
    const pos = hour / manifest.stepHours;
    const fA = Math.floor(pos);
    const fB = Math.min(manifest.frames.length - 1, fA + 1);
    const mix = pos - fA;
    return {
      frameA: fA,
      frameB: fB,
      mix,
      validTimeMs: startMs + hour * 3_600_000,
      forecastHour: Math.round(hour),
    };
  }

  it('resolves +00h (start) reference accurately from any lead time', () => {
    const ref = resolveReferenceBracket(gfs, bracketAtHour(gfs, 72), 'start');
    expect(ref).not.toBeNull();
    expect(ref?.frameA).toBe(0);
    expect(ref?.frameB).toBe(0);
    expect(ref?.forecastHour).toBe(0);
    expect(ref?.shortLabel).toBe('+00h');
    expect(ref?.clampedToStart).toBe(false);
  });

  it('resolves previous frame for 3h GFS, 6h IFS, fractional mix, and clamps at +00h', () => {
    const refGfs = resolveReferenceBracket(gfs, bracketAtHour(gfs, 24), 'prev');
    expect(refGfs?.frameA).toBe(7);
    expect(refGfs?.forecastHour).toBe(21);
    expect(refGfs?.shortLabel).toBe('+21h');

    // Fractional mix midway between +24h (frame 8) and +27h (frame 9) -> midway between frame 7 and 8
    const refFrac = resolveReferenceBracket(gfs, bracketAtHour(gfs, 25.5), 'prev');
    expect(refFrac?.frameA).toBe(7);
    expect(refFrac?.frameB).toBe(8);
    expect(refFrac?.mix).toBeCloseTo(0.5, 5);

    const refIfs = resolveReferenceBracket(ifs, bracketAtHour(ifs, 72), 'prev');
    expect(refIfs?.frameA).toBe(11);
    expect(refIfs?.forecastHour).toBe(66);
    expect(refIfs?.shortLabel).toBe('+66h');

    // At +00h clamps cleanly to +00h
    const refStart = resolveReferenceBracket(gfs, bracketAtHour(gfs, 0), 'prev');
    expect(refStart?.frameA).toBe(0);
    expect(refStart?.clampedToStart).toBe(true);
  });

  it('resolves 24 h earlier across +72h, +24h, fractional lead times, and clamps when < 24h', () => {
    const ref72 = resolveReferenceBracket(gfs, bracketAtHour(gfs, 72), '24h');
    expect(ref72?.forecastHour).toBe(48);
    expect(ref72?.shortLabel).toBe('+48h');
    expect(ref72?.clampedToStart).toBe(false);

    const ref24 = resolveReferenceBracket(gfs, bracketAtHour(gfs, 24), '24h');
    expect(ref24?.forecastHour).toBe(0);
    expect(ref24?.shortLabel).toBe('+00h');

    const ref12 = resolveReferenceBracket(gfs, bracketAtHour(gfs, 12), '24h');
    expect(ref12?.forecastHour).toBe(0);
    expect(ref12?.shortLabel).toBe('+00h');
    expect(ref12?.clampedToStart).toBe(true);
  });

  it('computes value(now) - value(ref) delta accurately and formats point-probe tooltip', () => {
    const warm = computeChangeDelta(24.6, 21.2);
    expect(warm?.delta).toBeCloseTo(3.4, 5);

    const cool = computeChangeDelta(998.5, 1006.0);
    expect(cool?.delta).toBeCloseTo(-7.5, 5);

    expect(computeChangeDelta(null, 10)).toBeNull();
    expect(computeChangeDelta(Number.NaN, 10)).toBeNull();

    const html = formatPointProbeHtml({
      lat: 21.02,
      lng: 105.84,
      change: {
        variable: 'temp',
        label: 'Temperature (2m)',
        nowLabel: '+72h',
        refLabel: '+48h',
        valueNow: 24.6,
        valueRef: 21.2,
        delta: 3.4,
        unit: '°C',
      },
    });
    expect(html).toContain('Temperature (2m) (+72h)');
    expect(html).toContain('24.6 °C');
    expect(html).toContain('Ref (+48h)');
    expect(html).toContain('21.2 °C');
    expect(html).toContain('+3.4 °C');
  });
});
