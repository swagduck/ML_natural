import { WEATHER_MODEL_CATALOG, type WeatherVariable } from '@disaster-globe/shared';
import { escapeHtml } from '../globeConfig';
import { APP_I18N, type AppLocale } from '../i18n';
import { M7_I18N } from '../lab/m7StationSection';
import type { DisplayRange, ScalarContrastVariable } from '../weather/changeAndContrast';
import { DIFF_MAX_ABS_BY_VAR } from '../weather/weatherOverlayLayer';
import type { WeatherLayersConfig } from '../weather/weatherPanel';

interface StripSpec {
  id: WeatherVariable;
  label: string;
  gradient: string;
  minLabel: string;
  maxLabel: string;
}

const STRIP_SPECS: readonly StripSpec[] = [
  {
    id: 'wind',
    label: 'Wind',
    gradient: 'linear-gradient(90deg, #66e0ff, #dbfaff, #ffe047, #ff852e, #ff4d7a)',
    minLabel: '0',
    maxLabel: '32+ m/s',
  },
  {
    id: 'temp',
    label: 'Temp',
    gradient: 'linear-gradient(90deg, #522eb8, #296beb, #2eccfa, #3dd685, #fadb3d, #fa7a24, #e62942)',
    minLabel: '-40°',
    maxLabel: '+45°C',
  },
  {
    id: 'clouds',
    label: 'Clouds',
    gradient: 'linear-gradient(90deg, rgba(148,163,184,0.18), #cbd5e1, #f8fafc)',
    minLabel: '0%',
    maxLabel: '100%',
  },
  {
    id: 'precip',
    label: 'Precip',
    gradient: 'linear-gradient(90deg, #42c7fa, #33e085, #fadb2e, #fa731f, #f238bf)',
    minLabel: '0.2',
    maxLabel: '25+ mm/h',
  },
  {
    id: 'pressure',
    label: 'MSLP',
    gradient: 'linear-gradient(90deg, #739efa, #94a3b8, #fac25c)',
    minLabel: '970',
    maxLabel: '1045 hPa',
  },
];

const DIFF_GRADIENT =
  'linear-gradient(90deg, #245cf0, #38c7fa, #e2e8f0, #fcc238, #f03842)';

export interface LegendStripDynamicState {
  ranges?: Record<ScalarContrastVariable, DisplayRange>;
  diffMaxAbs?: number;
  changeRefLabel?: string;
}

export interface LegendStripController {
  update(
    config: WeatherLayersConfig,
    weatherAvailable: boolean,
    dynamic?: LegendStripDynamicState,
  ): void;
  setCollapsed(collapsed: boolean): void;
  setLocale(locale: AppLocale): void;
}

function formatStripBounds(
  variable: ScalarContrastVariable,
  range: DisplayRange,
): { minLabel: string; maxLabel: string } {
  if (variable === 'temp') {
    const rMin = Math.round(range.min);
    const rMax = Math.round(range.max);
    return {
      minLabel: `${rMin > 0 ? '+' : ''}${rMin}°`,
      maxLabel: `${rMax > 0 ? '+' : ''}${rMax}°C`,
    };
  }
  if (variable === 'clouds') {
    return {
      minLabel: `${Math.round(range.min)}%`,
      maxLabel: `${Math.round(range.max)}%`,
    };
  }
  if (variable === 'precip') {
    const pMin = Math.max(0.1, range.min);
    const pMax = Math.max(pMin + 0.5, range.max);
    return {
      minLabel: pMin < 10 ? pMin.toFixed(1) : `${Math.round(pMin)}`,
      maxLabel: `${pMax < 10 ? pMax.toFixed(1) : Math.round(pMax)} mm/h`,
    };
  }
  return {
    minLabel: `${Math.round(range.min)}`,
    maxLabel: `${Math.round(range.max)} hPa`,
  };
}

export function createLegendStrip(onHeightChange?: () => void): LegendStripController {
  const stripEl = document.getElementById('legend-strip');
  const toggleBtn = document.getElementById('legend-strip-toggle') as HTMLButtonElement | null;
  const itemsEl = document.getElementById('legend-strip-items');

  let collapsed = false;
  let lastConfig: WeatherLayersConfig | null = null;
  let lastAvailable = false;
  let lastDynamic: LegendStripDynamicState | undefined;
  let lastHtml = '';
  let lastVisible = false;
  let locale: AppLocale = 'en';

  function render(): void {
    if (!stripEl || !itemsEl || !toggleBtn) return;
    const s = APP_I18N[locale];

    if (!lastConfig || !lastAvailable) {
      if (lastVisible || !stripEl.hidden) {
        stripEl.hidden = true;
        lastVisible = false;
        lastHtml = '';
        onHeightChange?.();
      }
      return;
    }

    const chips: string[] = [];

    if (lastConfig.change.enabled) {
      const spec = DIFF_MAX_ABS_BY_VAR[lastConfig.change.variable];
      const shortVar = s.stripShortLabel[lastConfig.change.variable];
      const maxAbs =
        lastConfig.contrastMode === 'auto' && lastDynamic?.diffMaxAbs
          ? lastDynamic.diffMaxAbs
          : spec.maxAbs;
      const fmt = maxAbs < 10 ? maxAbs.toFixed(1) : `${Math.round(maxAbs)}`;
      const refText = lastDynamic?.changeRefLabel
        ? `vs ${lastDynamic.changeRefLabel}`
        : lastConfig.change.reference === 'start'
          ? s.refStartShort
          : lastConfig.change.reference === 'prev'
            ? s.refPrevShort
            : s.ref24hShort;
      chips.push(`
        <div class="legend-chip">
          <span class="legend-chip-label">Δ ${escapeHtml(shortVar)} (${escapeHtml(refText)})</span>
          <span class="legend-chip-tick">-${fmt}</span>
          <span class="legend-chip-bar" style="background: ${DIFF_GRADIENT}"></span>
          <span class="legend-chip-tick">+${fmt} ${escapeHtml(spec.unit)}</span>
        </div>
      `);
      if (lastConfig.layers.wind.enabled) {
        const w = STRIP_SPECS[0];
        chips.push(`
          <div class="legend-chip">
            <span class="legend-chip-label">${escapeHtml(s.stripShortLabel.wind)}</span>
            <span class="legend-chip-tick">${w.minLabel}</span>
            <span class="legend-chip-bar" style="background: ${w.gradient}"></span>
            <span class="legend-chip-tick">${w.maxLabel}</span>
          </div>
        `);
      }
    } else if (lastConfig.diff.enabled) {
      const a = WEATHER_MODEL_CATALOG[lastConfig.diff.modelA].shortLabel;
      const b = WEATHER_MODEL_CATALOG[lastConfig.diff.modelB].shortLabel;
      const spec = DIFF_MAX_ABS_BY_VAR[lastConfig.diff.variable];
      const maxAbs =
        lastConfig.contrastMode === 'auto' && lastDynamic?.diffMaxAbs
          ? lastDynamic.diffMaxAbs
          : spec.maxAbs;
      const fmt = maxAbs < 10 ? maxAbs.toFixed(1) : `${Math.round(maxAbs)}`;
      chips.push(`
        <div class="legend-chip">
          <span class="legend-chip-label">${escapeHtml(a)}−${escapeHtml(b)}</span>
          <span class="legend-chip-tick">-${fmt}</span>
          <span class="legend-chip-bar" style="background: ${DIFF_GRADIENT}"></span>
          <span class="legend-chip-tick">+${fmt} ${escapeHtml(spec.unit)}</span>
        </div>
      `);
      if (lastConfig.layers.wind.enabled) {
        const w = STRIP_SPECS[0];
        chips.push(`
          <div class="legend-chip">
            <span class="legend-chip-label">${escapeHtml(s.stripShortLabel.wind)}</span>
            <span class="legend-chip-tick">${w.minLabel}</span>
            <span class="legend-chip-bar" style="background: ${w.gradient}"></span>
            <span class="legend-chip-tick">${w.maxLabel}</span>
          </div>
        `);
      }
    } else {
      for (const spec of STRIP_SPECS) {
        if (!lastConfig.layers[spec.id].enabled) continue;
        let minLabel = spec.minLabel;
        let maxLabel = spec.maxLabel;
        if (spec.id !== 'wind' && lastConfig.contrastMode === 'auto' && lastDynamic?.ranges) {
          const bounds = formatStripBounds(
            spec.id as ScalarContrastVariable,
            lastDynamic.ranges[spec.id as ScalarContrastVariable],
          );
          minLabel = bounds.minLabel;
          maxLabel = bounds.maxLabel;
        }
        chips.push(`
          <div class="legend-chip">
            <span class="legend-chip-label">${escapeHtml(s.stripShortLabel[spec.id])}</span>
            <span class="legend-chip-tick">${escapeHtml(minLabel)}</span>
            <span class="legend-chip-bar" style="background: ${spec.gradient}"></span>
            <span class="legend-chip-tick">${escapeHtml(maxLabel)}</span>
          </div>
        `);
      }
      if (lastConfig.activeModel === 'gfs_ml' && chips.length > 0) {
        chips.push(`
          <div class="legend-chip legend-chip-note">
            <span class="legend-chip-label">GFS-ML</span>
            <span class="legend-chip-tick">${escapeHtml(s.gfsMlStripNote)}</span>
          </div>
        `);
      } else if (lastConfig.activeModel === 'gfs_ml2' && chips.length > 0) {
        chips.push(`
          <div class="legend-chip legend-chip-note">
            <span class="legend-chip-label">GFS-ML v2</span>
            <span class="legend-chip-tick">${escapeHtml(M7_I18N[locale].gfsMl2StripNote)}</span>
          </div>
        `);
      }
    }

    if (chips.length === 0) {
      if (lastVisible || !stripEl.hidden) {
        stripEl.hidden = true;
        lastVisible = false;
        lastHtml = '';
        onHeightChange?.();
      }
      return;
    }

    const html = chips.join('');
    const visibilityChanged = !lastVisible;
    const htmlChanged = html !== lastHtml;

    stripEl.hidden = false;
    lastVisible = true;
    stripEl.classList.toggle('is-collapsed', collapsed);
    toggleBtn.setAttribute('aria-expanded', String(!collapsed));
    toggleBtn.textContent = collapsed ? s.legendsClosed(chips.length) : s.legendsOpen;
    itemsEl.hidden = collapsed;
    if (htmlChanged) {
      itemsEl.innerHTML = html;
      lastHtml = html;
    }
    if (visibilityChanged || htmlChanged) {
      onHeightChange?.();
    }
  }

  toggleBtn?.addEventListener('click', () => {
    collapsed = !collapsed;
    lastHtml = ''; // force layout notification on collapse toggle
    render();
  });

  return {
    update(config, weatherAvailable, dynamic): void {
      lastConfig = config;
      lastAvailable = weatherAvailable;
      lastDynamic = dynamic;
      render();
    },

    setCollapsed(next: boolean): void {
      if (collapsed === next) return;
      collapsed = next;
      lastHtml = '';
      render();
    },

    setLocale(next: AppLocale): void {
      if (locale === next) return;
      locale = next;
      lastHtml = '';
      render();
    },
  };
}
