import { describe, expect, it } from 'vitest';
import type { SerializedEvent } from '@disaster-globe/shared';
import { APP_I18N, localizeServerTruthLabel } from '../i18n';
import { formatEventTooltip, formatRelativeTime } from '../globeConfig';
import { formatPointProbeHtml } from '../weather/pointProbe';

describe('Unified EN / VI i18n dictionary and formatters', () => {
  it('defines matching non-empty keys across EN and VI dictionaries', () => {
    const enKeys = Object.keys(APP_I18N.en).sort();
    const viKeys = Object.keys(APP_I18N.vi).sort();
    expect(viKeys).toEqual(enKeys);
    expect(APP_I18N.en.langToggleShort).toBe('EN');
    expect(APP_I18N.vi.langToggleShort).toBe('VI');
    expect(APP_I18N.en.navEvents).not.toBe(APP_I18N.vi.navEvents);
    expect(APP_I18N.en.navLayers).not.toBe(APP_I18N.vi.navLayers);
    expect(APP_I18N.en.tabDetails).not.toBe(APP_I18N.vi.tabDetails);
  });

  it('localizes point-probe tooltips cleanly without mixing EN and VI', () => {
    const sample = {
      lat: 21.02,
      lng: 105.85,
      wind: { uMs: -5.0, vMs: 1.9, speedMs: 5.4, speedKt: 10, directionDeg: 110, compass: 'ESE' },
      tempC: 26.5,
      cloudPct: 40,
      precipMmH: 0.4,
      mslpHpa: 1011.2,
    };

    const enHtml = formatPointProbeHtml(sample, 'en');
    expect(enHtml).toContain('Wind (10m)');
    expect(enHtml).toContain('Temp (2m)');
    expect(enHtml).toContain('Cloud Cover');
    expect(enHtml).not.toContain('Nhiệt độ');

    const viHtml = formatPointProbeHtml(sample, 'vi');
    expect(viHtml).toContain('Gió (10m)');
    expect(viHtml).toContain('Nhiệt độ (2m)');
    expect(viHtml).toContain('Lượng mưa');
    expect(viHtml).not.toContain('Wind (10m)');
    expect(viHtml).not.toContain('Cloud Cover');
  });

  it('localizes event tooltips and relative timestamps cleanly', () => {
    const ev: SerializedEvent = {
      id: 'usgs:test-1',
      source: 'usgs',
      sourceId: 'test-1',
      type: 'earthquake',
      title: 'M 5.4 — Test Quake',
      startTime: new Date(Date.now() - 3 * 3600 * 1000).toISOString(),
      updatedTime: new Date().toISOString(),
      severity: 2,
      magnitude: 5.4,
      geometry: { type: 'Point', coordinates: [106.0, 16.0] },
      url: '',
      props: { country: 'Vietnam' },
    };

    const enTip = formatEventTooltip(ev, 'en');
    expect(enTip).toContain('Earthquake');
    expect(enTip).toContain('Strong (2)');
    expect(enTip).toContain('Click to inspect details');

    const viTip = formatEventTooltip(ev, 'vi');
    expect(viTip).toContain('Động đất');
    expect(viTip).toContain('Mạnh (2)');
    expect(viTip).toContain('Nhấn để xem chi tiết');
    expect(viTip).not.toContain('Click to inspect details');

    expect(formatRelativeTime(ev.startTime, 'en')).toContain('ago');
    expect(formatRelativeTime(ev.startTime, 'vi')).toContain('trước');
  });

  it('localizes known server truth source labels in VI and preserves them in EN', () => {
    expect(localizeServerTruthLabel('GFS + IFS Analysis Mean', 'en')).toBe(
      'GFS + IFS Analysis Mean',
    );
    expect(localizeServerTruthLabel('GFS + IFS Analysis Mean', 'vi')).toBe(
      'Trung bình phân tích GFS + IFS',
    );
    expect(localizeServerTruthLabel('ERA5 Reanalysis', 'vi')).toBe('Tái phân tích ERA5');
  });
});
