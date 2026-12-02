import {
  WEATHER_MODELS,
  WEATHER_MODEL_CATALOG,
  type SerializedWeatherRunManifest,
  type WeatherModelId,
  type WeatherModelSummary,
  type WeatherVariable,
} from '@disaster-globe/shared';
import { escapeHtml } from '../globeConfig';
import { APP_I18N, type AppLocale } from '../i18n';
import { M7_I18N } from '../lab/m7StationSection';
import { TRAINING_I18N, type NearLocale } from '../near/i18n';
import {
  CHANGE_DEFAULT_MAX_ABS,
  FIXED_DISPLAY_RANGES,
  type ChangeReferenceMode,
  type ContrastMode,
  type DisplayRange,
  type ScalarContrastVariable,
} from './changeAndContrast';
import { DIFF_MAX_ABS_BY_VAR, type DiffVariable } from './weatherOverlayLayer';

export interface LayerToggleState {
  enabled: boolean;
  opacity: number;
}

export interface DiffModeConfig {
  enabled: boolean;
  modelA: WeatherModelId;
  modelB: WeatherModelId;
  variable: DiffVariable;
  opacity: number;
}

export interface ChangeOverTimeConfig {
  enabled: boolean;
  variable: DiffVariable;
  reference: ChangeReferenceMode;
  opacity: number;
}

export interface ChangeReferenceStatus {
  nowLabel: string;
  refLabel: string;
  loading: boolean;
}

export interface WeatherLayersConfig {
  disastersVisible: boolean;
  activeModel: WeatherModelId;
  contrastMode: ContrastMode;
  layers: Record<WeatherVariable, LayerToggleState>;
  diff: DiffModeConfig;
  change: ChangeOverTimeConfig;
}

interface LayerSpec {
  id: WeatherVariable;
  label: string;
  unit: string;
  gradient: string;
  ticks: [string, string, string];
  defaultEnabled: boolean;
  defaultOpacity: number;
}

const LAYER_SPECS: readonly LayerSpec[] = [
  {
    id: 'wind',
    label: 'Wind Particles',
    unit: 'm/s',
    gradient: 'linear-gradient(90deg, #66e0ff, #dbfaff, #ffe047, #ff852e, #ff4d7a)',
    ticks: ['0', '16', '32+ m/s'],
    defaultEnabled: true,
    defaultOpacity: 0.85,
  },
  {
    id: 'temp',
    label: 'Temperature',
    unit: '°C',
    gradient: 'linear-gradient(90deg, #522eb8, #296beb, #2eccfa, #3dd685, #fadb3d, #fa7a24, #e62942)',
    ticks: ['-40°C', '10°C', '+45°C'],
    defaultEnabled: true,
    defaultOpacity: 0.45,
  },
  {
    id: 'clouds',
    label: 'Cloud Cover',
    unit: '%',
    gradient: 'linear-gradient(90deg, rgba(148,163,184,0.12), #cbd5e1, #f8fafc)',
    ticks: ['0%', '50%', '100%'],
    defaultEnabled: false,
    defaultOpacity: 0.55,
  },
  {
    id: 'precip',
    label: 'Precipitation',
    unit: 'mm/h',
    gradient: 'linear-gradient(90deg, #42c7fa, #33e085, #fadb2e, #fa731f, #f238bf)',
    ticks: ['0.2', '5', '25+ mm/h'],
    defaultEnabled: false,
    defaultOpacity: 0.8,
  },
  {
    id: 'pressure',
    label: 'Pressure (MSLP)',
    unit: 'hPa',
    gradient: 'linear-gradient(90deg, #739efa, #94a3b8, #fac25c)',
    ticks: ['970', '1013', '1045 hPa'],
    defaultEnabled: false,
    defaultOpacity: 0.65,
  },
];

const DIFF_GRADIENT =
  'linear-gradient(90deg, #245cf0, #38c7fa, #e2e8f0, #fcc238, #f03842)';

const STALE_RUN_MS = 12 * 60 * 60 * 1000;

export function formatModelRunLabel(
  manifest: SerializedWeatherRunManifest | null,
  locale: AppLocale = 'en',
): {
  label: string;
  isStale: boolean;
} {
  const s = APP_I18N[locale];
  if (!manifest) {
    return { label: s.modelRunUnavailable, isStale: false };
  }

  const runDate = manifest.runTime.slice(0, 10);
  const cycle = manifest.cycle || `${manifest.runTime.slice(11, 13)}Z`;
  const runMs = Date.parse(manifest.runTime);
  const isStale = !Number.isNaN(runMs) && Date.now() - runMs > STALE_RUN_MS;

  const modelId = manifest.model.toLowerCase() as WeatherModelId;
  const catalog = WEATHER_MODEL_CATALOG[modelId];
  const shortName = catalog?.shortLabel ?? manifest.model.toUpperCase();
  const kindTag = catalog ? s.modelKindLabel[catalog.kind] : '';

  return {
    label: `${shortName}${kindTag ? ` (${kindTag})` : ''} · ${runDate} ${cycle}`,
    isStale,
  };
}

export interface WeatherPanelCallbacks {
  onConfigChange(config: WeatherLayersConfig): void;
  onModelChange(model: WeatherModelId): void;
  onDiffConfigChange(diff: DiffModeConfig): void;
  onChangeConfigChange(change: ChangeOverTimeConfig): void;
}

export interface WeatherPanelController {
  getConfig(): WeatherLayersConfig;
  getActiveWeatherVariables(): WeatherVariable[];
  setLayerEnabled(variable: WeatherVariable, enabled: boolean, opacity?: number): void;
  setDisastersVisible(visible: boolean): void;
  setActiveModel(model: WeatherModelId): void;
  setDiffConfig(partial: Partial<DiffModeConfig>): void;
  setChangeConfig(partial: Partial<ChangeOverTimeConfig>): void;
  setContrastMode(mode: ContrastMode): void;
  setChangeReferenceStatus(status: ChangeReferenceStatus | null): void;
  setDynamicRanges(
    ranges: Record<ScalarContrastVariable, DisplayRange>,
    diffMaxAbs: number,
  ): void;
  setModelsMeta(models: WeatherModelSummary[]): void;
  setManifest(manifest: SerializedWeatherRunManifest | null): void;
  setModelSwitching(loading: boolean): void;
  setLocale(locale: NearLocale): void;
}

function formatTickValue(variable: ScalarContrastVariable, value: number): string {
  if (variable === 'temp') {
    const rounded = Math.round(value);
    return `${rounded > 0 ? '+' : ''}${rounded}°C`;
  }
  if (variable === 'clouds') {
    return `${Math.round(value)}%`;
  }
  if (variable === 'precip') {
    return value < 10 ? value.toFixed(1) : `${Math.round(value)}`;
  }
  return `${Math.round(value)}`;
}

function formatScalarTicks(
  variable: ScalarContrastVariable,
  range: DisplayRange,
): [string, string, string] {
  const mid = 0.5 * (range.min + range.max);
  if (variable === 'precip') {
    return [
      `${formatTickValue('precip', Math.max(0.1, range.min))}`,
      `${formatTickValue('precip', mid)}`,
      `${formatTickValue('precip', range.max)} mm/h`,
    ];
  }
  if (variable === 'pressure') {
    return [
      `${formatTickValue('pressure', range.min)}`,
      `${formatTickValue('pressure', mid)}`,
      `${formatTickValue('pressure', range.max)} hPa`,
    ];
  }
  return [
    formatTickValue(variable, range.min),
    formatTickValue(variable, mid),
    formatTickValue(variable, range.max),
  ];
}

export function createWeatherPanel(callbacks: WeatherPanelCallbacks): WeatherPanelController {
  const bodyEl = document.getElementById('layers-body');
  const runInfoEl = document.getElementById('layers-run-info');

  const config: WeatherLayersConfig = {
    disastersVisible: true,
    activeModel: 'gfs',
    contrastMode: 'fixed',
    layers: {
      wind: { enabled: LAYER_SPECS[0].defaultEnabled, opacity: LAYER_SPECS[0].defaultOpacity },
      temp: { enabled: LAYER_SPECS[1].defaultEnabled, opacity: LAYER_SPECS[1].defaultOpacity },
      clouds: { enabled: LAYER_SPECS[2].defaultEnabled, opacity: LAYER_SPECS[2].defaultOpacity },
      precip: { enabled: LAYER_SPECS[3].defaultEnabled, opacity: LAYER_SPECS[3].defaultOpacity },
      pressure: { enabled: LAYER_SPECS[4].defaultEnabled, opacity: LAYER_SPECS[4].defaultOpacity },
    },
    diff: {
      enabled: false,
      modelA: 'gfs',
      modelB: 'ifs',
      variable: 'temp',
      opacity: 0.78,
    },
    change: {
      enabled: false,
      variable: 'temp',
      reference: 'start',
      opacity: 0.82,
    },
  };

  let dynamicRanges: Record<ScalarContrastVariable, DisplayRange> = {
    temp: { ...FIXED_DISPLAY_RANGES.temp },
    clouds: { ...FIXED_DISPLAY_RANGES.clouds },
    precip: { ...FIXED_DISPLAY_RANGES.precip },
    pressure: { ...FIXED_DISPLAY_RANGES.pressure },
  };
  let dynamicDiffMaxAbs: number = CHANGE_DEFAULT_MAX_ABS.temp;
  let changeRefStatus: ChangeReferenceStatus | null = null;

  let currentManifest: SerializedWeatherRunManifest | null = null;
  let modelsMeta: WeatherModelSummary[] = WEATHER_MODELS.map((id) => {
    const d = WEATHER_MODEL_CATALOG[id];
    return {
      id,
      label: d.label,
      shortLabel: d.shortLabel,
      kind: d.kind,
      provider: d.provider,
      color: d.color,
      available: id === 'gfs',
      latestRunId: null,
      latestRunTime: null,
      cycle: null,
      stepHours: d.defaultStepHours,
      frameCount: 0,
      validTimes: [],
      ageHours: null,
      isStale: false,
    };
  });
  let modelSwitching = false;
  let locale: NearLocale = 'en';

  function renderRunBadge(): void {
    if (!runInfoEl) return;
    const s = APP_I18N[locale];
    if (config.change.enabled) {
      const mLabel = WEATHER_MODEL_CATALOG[config.activeModel].shortLabel;
      const vLabel = s.stripShortLabel[config.change.variable];
      const refText = changeRefStatus
        ? `${changeRefStatus.nowLabel} − ${changeRefStatus.refLabel}`
        : config.change.reference === 'start'
          ? s.refStartShort
          : config.change.reference === 'prev'
            ? s.refPrevShort
            : s.ref24hShort;
      const isLoading = modelSwitching || Boolean(changeRefStatus?.loading);
      runInfoEl.innerHTML = `
        <span class="model-run-text">${escapeHtml(s.changeOverTime)} (${escapeHtml(mLabel)}): ${escapeHtml(vLabel)} · ${escapeHtml(refText)}</span>
        ${isLoading ? `<span class="loading-pill">${escapeHtml(s.loadingRef)}</span>` : ''}
      `;
      return;
    }

    if (config.diff.enabled) {
      const a = WEATHER_MODEL_CATALOG[config.diff.modelA].shortLabel;
      const b = WEATHER_MODEL_CATALOG[config.diff.modelB].shortLabel;
      const vLabel = s.stripShortLabel[config.diff.variable];
      runInfoEl.innerHTML = `
        <span class="model-run-text">${escapeHtml(s.differenceMode)}: ${escapeHtml(a)} − ${escapeHtml(b)} (${escapeHtml(vLabel)})</span>
        ${modelSwitching ? `<span class="loading-pill">${escapeHtml(s.loadingText)}</span>` : ''}
      `;
      return;
    }

    const { label, isStale } = formatModelRunLabel(currentManifest, locale);
    runInfoEl.innerHTML = `
      <span class="model-run-text">${escapeHtml(label)}</span>
      ${modelSwitching ? `<span class="loading-pill">${escapeHtml(s.loadingText)}</span>` : ''}
      ${isStale ? `<span class="stale-badge">${escapeHtml(s.staleBadge)}</span>` : ''}
    `;
  }

  function updateDynamicTickLabelsInPlace(): void {
    if (!bodyEl) return;
    if (config.contrastMode === 'auto') {
      const scalarVars: ScalarContrastVariable[] = ['temp', 'clouds', 'precip', 'pressure'];
      for (const v of scalarVars) {
        const ticksEl = bodyEl.querySelector<HTMLElement>(`[data-ticks-for="${v}"]`);
        if (!ticksEl) continue;
        const [t0, t1, t2] = formatScalarTicks(v, dynamicRanges[v]);
        const spans = ticksEl.children;
        if (spans.length === 3) {
          spans[0].textContent = t0;
          spans[1].textContent = t1;
          spans[2].textContent = t2;
        }
      }
    }

    const diffTicksEl = bodyEl.querySelector<HTMLElement>('[data-ticks-for="diverging"]');
    if (diffTicksEl) {
      const activeDiffVar = config.change.enabled ? config.change.variable : config.diff.variable;
      const spec = DIFF_MAX_ABS_BY_VAR[activeDiffVar];
      const maxAbs =
        config.contrastMode === 'auto' ? dynamicDiffMaxAbs : spec.maxAbs;
      const fmt = maxAbs < 10 ? maxAbs.toFixed(1) : `${Math.round(maxAbs)}`;
      const spans = diffTicksEl.children;
      if (spans.length === 3) {
        spans[0].textContent = `-${fmt} ${spec.unit}`;
        spans[1].textContent = '0';
        spans[2].textContent = `+${fmt} ${spec.unit}`;
      }
    }

    const refMetaEl = bodyEl.querySelector<HTMLElement>('[data-change-meta="1"]');
    if (refMetaEl && changeRefStatus) {
      refMetaEl.textContent = `${changeRefStatus.nowLabel} − ${changeRefStatus.refLabel}${changeRefStatus.loading ? ' (loading…)' : ''}`;
    }
  }

  function formatShortRun(summary: WeatherModelSummary | undefined): string {
    if (!summary || !summary.available || !summary.latestRunTime) {
      return 'No run';
    }
    const md = summary.latestRunTime.slice(5, 10);
    const cyc = summary.cycle || `${summary.latestRunTime.slice(11, 13)}Z`;
    return `${md} ${cyc}`;
  }

  function render(): void {
    if (!bodyEl) return;
    const s = APP_I18N[locale];

    const weatherAvailable = Boolean(currentManifest && currentManifest.frames.length > 0);
    const availableCount = modelsMeta.filter((m) => m.available).length;
    const summaryById = new Map(modelsMeta.map((m) => [m.id, m]));

    // 1. Model Switcher segmented control
    const modelButtonsHtml = WEATHER_MODELS.map((id) => {
      const desc = WEATHER_MODEL_CATALOG[id];
      const meta = summaryById.get(id);
      const isSelected = config.activeModel === id;
      const isAvail = meta ? meta.available : id === 'gfs';
      const kindLabel = s.modelKindChip[desc.kind];
      const kindTitle =
        id === 'gfs_ml2'
          ? M7_I18N[locale].gfsMl2ModelTag
          : desc.kind === 'hybrid'
            ? TRAINING_I18N[locale].gfsMlModelTag
            : s.modelKindLong[desc.kind];
      return `
        <button
          type="button"
          class="model-seg-btn ${isSelected ? 'is-active' : ''}"
          data-model="${id}"
          aria-pressed="${String(isSelected)}"
          ${isAvail ? '' : 'disabled'}
          title="${escapeHtml(desc.label)} (${escapeHtml(kindTitle)})"
        >
          <span class="model-seg-top">
            <span class="model-dot" style="background: ${desc.color}"></span>
            <span class="model-seg-name">${escapeHtml(desc.shortLabel)}</span>
            <span class="model-kind-chip model-kind-${desc.kind}">${escapeHtml(kindLabel)}</span>
          </span>
          <span class="model-seg-run">${escapeHtml(formatShortRun(meta))}</span>
        </button>
      `;
    }).join('');

    const showGfsMlScopeNote =
      config.activeModel === 'gfs_ml' ||
      (config.diff.enabled &&
        (config.diff.modelA === 'gfs_ml' || config.diff.modelB === 'gfs_ml'));
    const showGfsMl2ScopeNote =
      config.activeModel === 'gfs_ml2' ||
      (config.diff.enabled &&
        (config.diff.modelA === 'gfs_ml2' || config.diff.modelB === 'gfs_ml2'));
    const gfsMlNoteHtml = [
      showGfsMlScopeNote
        ? `<div class="gfs-ml-scope-note" role="note"><strong>${escapeHtml(TRAINING_I18N[locale].gfsMlModelTag)}:</strong> ${escapeHtml(TRAINING_I18N[locale].gfsMlLegendNote)}</div>`
        : '',
      showGfsMl2ScopeNote
        ? `<div class="gfs-ml-scope-note gfs-ml2-scope-note" role="note"><strong>${escapeHtml(M7_I18N[locale].gfsMl2ModelTag)}:</strong> ${escapeHtml(M7_I18N[locale].gfsMl2ScopeNote)}</div>`
        : '',
    ].join('');

    // 2. Difference Mode (A - B) controls
    const diffSpec = DIFF_MAX_ABS_BY_VAR[config.diff.variable];
    const diffPct = Math.round(config.diff.opacity * 100);
    const diffModelOptions = (selected: WeatherModelId): string =>
      WEATHER_MODELS.map((id) => {
        const meta = summaryById.get(id);
        const disabled = meta && !meta.available ? 'disabled' : '';
        const kindTxt = s.modelKindLabel[WEATHER_MODEL_CATALOG[id].kind];
        return `<option value="${id}" ${selected === id ? 'selected' : ''} ${disabled}>${WEATHER_MODEL_CATALOG[id].shortLabel} (${escapeHtml(kindTxt)})</option>`;
      }).join('');

    const diffMaxAbsVal =
      config.contrastMode === 'auto' ? dynamicDiffMaxAbs : diffSpec.maxAbs;
    const diffMaxFmt =
      diffMaxAbsVal < 10 ? diffMaxAbsVal.toFixed(1) : `${Math.round(diffMaxAbsVal)}`;

    const diffBodyHtml = config.diff.enabled
      ? `
        <div class="diff-controls">
          <div class="diff-pair-row">
            <label class="diff-field">
              <span class="diff-field-label">${escapeHtml(s.modelA)}</span>
              <select class="diff-select" data-diff="modelA" aria-label="${escapeHtml(s.modelA)}">
                ${diffModelOptions(config.diff.modelA)}
              </select>
            </label>
            <span class="diff-minus" aria-hidden="true">−</span>
            <label class="diff-field">
              <span class="diff-field-label">${escapeHtml(s.modelB)}</span>
              <select class="diff-select" data-diff="modelB" aria-label="${escapeHtml(s.modelB)}">
                ${diffModelOptions(config.diff.modelB)}
              </select>
            </label>
          </div>
          <label class="diff-field">
            <span class="diff-field-label">${escapeHtml(s.variableLabel)}</span>
            <select class="diff-select" data-diff="variable" aria-label="${escapeHtml(s.variableLabel)}">
              <option value="temp" ${config.diff.variable === 'temp' ? 'selected' : ''}>${escapeHtml(s.diffVarTemp)}</option>
              <option value="wind" ${config.diff.variable === 'wind' ? 'selected' : ''}>${escapeHtml(s.diffVarWind)}</option>
              <option value="pressure" ${config.diff.variable === 'pressure' ? 'selected' : ''}>${escapeHtml(s.diffVarPressure)}</option>
            </select>
          </label>
          <div class="opacity-row">
            <label class="opacity-label" for="opacity-diff">${escapeHtml(s.opacityLabel)}</label>
            <input
              id="opacity-diff"
              class="opacity-slider"
              type="range"
              min="20"
              max="100"
              step="5"
              value="${diffPct}"
              data-diff-opacity="1"
              aria-label="${escapeHtml(s.opacityLabel)}"
            />
            <span class="opacity-val">${diffPct}%</span>
          </div>
          <div class="color-legend" aria-label="Difference scale in ${escapeHtml(diffSpec.unit)}">
            <div class="color-bar" style="background: ${DIFF_GRADIENT}"></div>
            <div class="color-ticks" data-ticks-for="diverging">
              <span>-${diffMaxFmt} ${escapeHtml(diffSpec.unit)}</span>
              <span>0</span>
              <span>+${diffMaxFmt} ${escapeHtml(diffSpec.unit)}</span>
            </div>
            <div class="diff-legend-note">
              <span>${escapeHtml(WEATHER_MODEL_CATALOG[config.diff.modelA].shortLabel)} &lt; ${escapeHtml(WEATHER_MODEL_CATALOG[config.diff.modelB].shortLabel)}</span>
              <span>${escapeHtml(WEATHER_MODEL_CATALOG[config.diff.modelA].shortLabel)} &gt; ${escapeHtml(WEATHER_MODEL_CATALOG[config.diff.modelB].shortLabel)}</span>
            </div>
          </div>
        </div>
      `
      : '';

    // 2b. Change over time controls (active model: value(now) - value(reference))
    const changeSpec = DIFF_MAX_ABS_BY_VAR[config.change.variable];
    const changePct = Math.round(config.change.opacity * 100);
    const changeMaxAbsVal =
      config.contrastMode === 'auto' ? dynamicDiffMaxAbs : changeSpec.maxAbs;
    const changeMaxFmt =
      changeMaxAbsVal < 10 ? changeMaxAbsVal.toFixed(1) : `${Math.round(changeMaxAbsVal)}`;
    const changeRefMetaText = changeRefStatus
      ? `${changeRefStatus.nowLabel} − ${changeRefStatus.refLabel}${changeRefStatus.loading ? ` (${s.loadingText})` : ''}`
      : config.change.reference === 'start'
        ? s.refStartShort
        : config.change.reference === 'prev'
          ? s.refPrevShort
          : s.ref24hShort;

    const changeBodyHtml = config.change.enabled
      ? `
        <div class="diff-controls">
          <div class="diff-field">
            <span class="diff-field-label">${escapeHtml(s.compareVs)}</span>
            <div class="change-ref-segmented" role="group" aria-label="${escapeHtml(s.compareVs)}">
              <button type="button" class="seg-mini-btn ${config.change.reference === 'start' ? 'is-active' : ''}" data-change-ref="start" aria-pressed="${String(config.change.reference === 'start')}">${escapeHtml(s.refStart)}</button>
              <button type="button" class="seg-mini-btn ${config.change.reference === 'prev' ? 'is-active' : ''}" data-change-ref="prev" aria-pressed="${String(config.change.reference === 'prev')}">${escapeHtml(s.refPrev)}</button>
              <button type="button" class="seg-mini-btn ${config.change.reference === '24h' ? 'is-active' : ''}" data-change-ref="24h" aria-pressed="${String(config.change.reference === '24h')}">${escapeHtml(s.ref24h)}</button>
            </div>
          </div>
          <label class="diff-field">
            <span class="diff-field-label">${escapeHtml(s.variableLabel)}</span>
            <select class="diff-select" data-change="variable" aria-label="${escapeHtml(s.variableLabel)}">
              <option value="temp" ${config.change.variable === 'temp' ? 'selected' : ''}>${escapeHtml(s.diffVarTemp)}</option>
              <option value="wind" ${config.change.variable === 'wind' ? 'selected' : ''}>${escapeHtml(s.diffVarWind)}</option>
              <option value="pressure" ${config.change.variable === 'pressure' ? 'selected' : ''}>${escapeHtml(s.diffVarPressure)}</option>
            </select>
          </label>
          <div class="opacity-row">
            <label class="opacity-label" for="opacity-change">${escapeHtml(s.opacityLabel)}</label>
            <input
              id="opacity-change"
              class="opacity-slider"
              type="range"
              min="20"
              max="100"
              step="5"
              value="${changePct}"
              data-change-opacity="1"
              aria-label="${escapeHtml(s.opacityLabel)}"
            />
            <span class="opacity-val">${changePct}%</span>
          </div>
          <div class="color-legend" aria-label="Change scale in ${escapeHtml(changeSpec.unit)}">
            <div class="color-bar" style="background: ${DIFF_GRADIENT}"></div>
            <div class="color-ticks" data-ticks-for="diverging">
              <span>-${changeMaxFmt} ${escapeHtml(changeSpec.unit)}</span>
              <span>0</span>
              <span>+${changeMaxFmt} ${escapeHtml(changeSpec.unit)}</span>
            </div>
            <div class="diff-legend-note">
              <span>${escapeHtml(s.lowerThanRef)}</span>
              <span data-change-meta="1">${escapeHtml(changeRefMetaText)}</span>
              <span>${escapeHtml(s.higherThanRef)}</span>
            </div>
          </div>
        </div>
      `
      : '';

    const disastersHtml = `
      <div class="layer-section">
        <div class="layer-section-label">${escapeHtml(s.hazardsSectionTitle)}</div>
        <label class="layer-toggle-row">
          <input
            type="checkbox"
            class="layer-checkbox"
            data-layer="disasters"
            ${config.disastersVisible ? 'checked' : ''}
          />
          <span class="layer-name">${escapeHtml(s.disasterEventsLabel)}</span>
          <span class="layer-tag">${escapeHtml(config.disastersVisible ? s.statusOn : s.statusOff)}</span>
        </label>
        ${
          config.disastersVisible
            ? `
          <div class="track-legend-row" aria-label="Cyclone track model color legend">
            ${WEATHER_MODELS.filter((id) => id !== 'gfs_ml' && id !== 'gfs_ml2').map(
              (id) => `
              <span class="track-legend-chip">
                <span class="track-dash-swatch" style="border-color: ${WEATHER_MODEL_CATALOG[id].color}"></span>
                ${escapeHtml(WEATHER_MODEL_CATALOG[id].shortLabel)}
              </span>
            `,
            ).join('')}
            <span class="track-legend-chip">
              <span class="track-dash-swatch" style="border-color: #f8fafc"></span>
              ${escapeHtml(s.officialTrack)}
            </span>
          </div>
        `
            : ''
        }
      </div>
    `;

    const divergingActive = config.diff.enabled || config.change.enabled;

    const weatherRowsHtml = LAYER_SPECS.map((spec) => {
      const state = config.layers[spec.id];
      const disabledByDiff = divergingActive && spec.id !== 'wind';
      const pct = Math.round(state.opacity * 100);
      const isScalar = spec.id !== 'wind';
      const layerLabel = s.layerNames[spec.id];
      const ticks =
        isScalar && config.contrastMode === 'auto'
          ? formatScalarTicks(spec.id as ScalarContrastVariable, dynamicRanges[spec.id as ScalarContrastVariable])
          : spec.ticks;
      const legendHtml =
        state.enabled && !disabledByDiff
          ? `
          <div class="layer-details">
            <div class="opacity-row">
              <label class="opacity-label" for="opacity-${spec.id}">${escapeHtml(s.opacityLabel)}</label>
              <input
                id="opacity-${spec.id}"
                class="opacity-slider"
                type="range"
                min="10"
                max="100"
                step="5"
                value="${pct}"
                data-opacity="${spec.id}"
                aria-label="${escapeHtml(layerLabel)} ${escapeHtml(s.opacityLabel)}"
              />
              <span class="opacity-val">${pct}%</span>
            </div>
            <div class="color-legend" aria-label="${escapeHtml(layerLabel)} scale in ${escapeHtml(spec.unit)}">
              <div class="color-bar" style="background: ${spec.gradient}"></div>
              <div class="color-ticks" ${isScalar ? `data-ticks-for="${spec.id}"` : ''}>
                <span>${escapeHtml(ticks[0])}</span>
                <span>${escapeHtml(ticks[1])}</span>
                <span>${escapeHtml(ticks[2])}</span>
              </div>
            </div>
          </div>
        `
          : '';

      return `
        <div class="layer-item ${state.enabled && !disabledByDiff ? 'is-enabled' : ''} ${disabledByDiff ? 'is-muted' : ''}">
          <label class="layer-toggle-row">
            <input
              type="checkbox"
              class="layer-checkbox"
              data-layer="${spec.id}"
              ${state.enabled ? 'checked' : ''}
              ${weatherAvailable && !disabledByDiff ? '' : 'disabled'}
            />
            <span class="layer-name">${escapeHtml(layerLabel)}</span>
            <span class="layer-unit">${escapeHtml(spec.unit)}</span>
          </label>
          ${legendHtml}
        </div>
      `;
    }).join('');

    const pausedNote = config.change.enabled
      ? s.pausedChangeMode
      : config.diff.enabled
        ? s.pausedDiffMode
        : weatherAvailable
          ? ''
          : s.noRunLoaded;

    bodyEl.innerHTML = `
      <div class="layer-section">
        <div class="layer-section-label">${escapeHtml(s.forecastModel)}</div>
        <div class="model-segmented" role="group" aria-label="${escapeHtml(s.forecastModel)}">
          ${modelButtonsHtml}
        </div>
        ${gfsMlNoteHtml}
      </div>

      <div class="layer-section">
        <div class="layer-item ${config.change.enabled ? 'is-enabled' : ''}">
          <label class="layer-toggle-row">
            <input
              type="checkbox"
              class="layer-checkbox"
              data-change="enabled"
              ${config.change.enabled ? 'checked' : ''}
              ${weatherAvailable ? '' : 'disabled'}
            />
            <span class="layer-name">${escapeHtml(s.changeOverTime)}</span>
            <span class="layer-tag">${escapeHtml(config.change.enabled ? s.statusActive : s.statusOff)}</span>
          </label>
          ${changeBodyHtml}
        </div>

        <div class="layer-item ${config.diff.enabled ? 'is-enabled' : ''}">
          <label class="layer-toggle-row">
            <input
              type="checkbox"
              class="layer-checkbox"
              data-diff="enabled"
              ${config.diff.enabled ? 'checked' : ''}
              ${availableCount >= 2 ? '' : 'disabled'}
            />
            <span class="layer-name">${escapeHtml(s.differenceMode)} (A − B)</span>
            <span class="layer-tag">${escapeHtml(config.diff.enabled ? s.statusActive : availableCount >= 2 ? s.statusOff : '2+')}</span>
          </label>
          ${diffBodyHtml}
        </div>
      </div>

      ${disastersHtml}

      <div class="layer-section">
        <div class="layer-section-row">
          <span class="layer-section-label">${escapeHtml(s.weatherLayersTitle)} ${escapeHtml(pausedNote)}</span>
          <div class="contrast-segmented" role="group" aria-label="${escapeHtml(s.contrastTitle)}">
            <button
              type="button"
              class="seg-mini-btn ${config.contrastMode === 'fixed' ? 'is-active' : ''}"
              data-contrast="fixed"
              aria-pressed="${String(config.contrastMode === 'fixed')}"
              title="${escapeHtml(s.contrastHintFixed)}"
            >
              ${escapeHtml(s.contrastFixed)}
            </button>
            <button
              type="button"
              class="seg-mini-btn ${config.contrastMode === 'auto' ? 'is-active' : ''}"
              data-contrast="auto"
              aria-pressed="${String(config.contrastMode === 'auto')}"
              title="${escapeHtml(s.contrastHintAuto)}"
            >
              ${escapeHtml(s.contrastAuto)}
            </button>
          </div>
        </div>
        ${weatherRowsHtml}
      </div>
    `;

    renderRunBadge();
  }

  bodyEl?.addEventListener('click', (ev) => {
    const target = ev.target as HTMLElement;

    const contrastBtn = target.closest<HTMLButtonElement>('button[data-contrast]');
    if (contrastBtn) {
      const mode = contrastBtn.dataset.contrast as ContrastMode | undefined;
      if (mode && (mode === 'fixed' || mode === 'auto') && mode !== config.contrastMode) {
        config.contrastMode = mode;
        render();
        callbacks.onConfigChange(config);
      }
      return;
    }

    const changeRefBtn = target.closest<HTMLButtonElement>('button[data-change-ref]');
    if (changeRefBtn) {
      const ref = changeRefBtn.dataset.changeRef as ChangeReferenceMode | undefined;
      if (ref && (ref === 'start' || ref === 'prev' || ref === '24h') && ref !== config.change.reference) {
        config.change.reference = ref;
        render();
        callbacks.onChangeConfigChange({ ...config.change });
      }
      return;
    }

    const btn = target.closest<HTMLButtonElement>('button[data-model]');
    if (!btn || btn.disabled) return;
    const nextModel = btn.dataset.model as WeatherModelId | undefined;
    if (!nextModel || !(nextModel in WEATHER_MODEL_CATALOG)) return;
    if (nextModel === config.activeModel && !config.diff.enabled) return;

    config.activeModel = nextModel;
    if (config.diff.enabled) {
      // Clicking a single model exits diff mode so the chosen model is immediately visible
      config.diff.enabled = false;
      callbacks.onDiffConfigChange({ ...config.diff });
    }
    render();
    callbacks.onModelChange(nextModel);
  });

  bodyEl?.addEventListener('change', (ev) => {
    const target = ev.target as HTMLInputElement | HTMLSelectElement | null;
    if (!target) return;

    const changeKey = target.dataset.change;
    if (changeKey === 'enabled' && target instanceof HTMLInputElement) {
      config.change.enabled = target.checked;
      if (config.change.enabled && config.diff.enabled) {
        config.diff.enabled = false;
        callbacks.onDiffConfigChange({ ...config.diff });
      }
      render();
      callbacks.onChangeConfigChange({ ...config.change });
      return;
    }

    if (changeKey === 'variable' && target instanceof HTMLSelectElement) {
      config.change.variable = target.value as DiffVariable;
      render();
      callbacks.onChangeConfigChange({ ...config.change });
      return;
    }

    const diffKey = target.dataset.diff;
    if (diffKey === 'enabled' && target instanceof HTMLInputElement) {
      config.diff.enabled = target.checked;
      if (config.diff.enabled && config.change.enabled) {
        config.change.enabled = false;
        callbacks.onChangeConfigChange({ ...config.change });
      }
      if (config.diff.modelA === config.diff.modelB) {
        const alt = modelsMeta.find((m) => m.available && m.id !== config.diff.modelA)?.id ?? 'ifs';
        config.diff.modelB = alt;
      }
      render();
      callbacks.onDiffConfigChange({ ...config.diff });
      return;
    }

    if (diffKey === 'modelA' && target instanceof HTMLSelectElement) {
      const nextA = target.value as WeatherModelId;
      if (nextA === config.diff.modelB) {
        config.diff.modelB = config.diff.modelA;
      }
      config.diff.modelA = nextA;
      render();
      callbacks.onDiffConfigChange({ ...config.diff });
      return;
    }

    if (diffKey === 'modelB' && target instanceof HTMLSelectElement) {
      const nextB = target.value as WeatherModelId;
      if (nextB === config.diff.modelA) {
        config.diff.modelA = config.diff.modelB;
      }
      config.diff.modelB = nextB;
      render();
      callbacks.onDiffConfigChange({ ...config.diff });
      return;
    }

    if (diffKey === 'variable' && target instanceof HTMLSelectElement) {
      config.diff.variable = target.value as DiffVariable;
      render();
      callbacks.onDiffConfigChange({ ...config.diff });
      return;
    }

    if (!(target instanceof HTMLInputElement)) return;

    const layerId = target.dataset.layer;
    if (layerId === 'disasters') {
      config.disastersVisible = target.checked;
      render();
      callbacks.onConfigChange(config);
      return;
    }

    if (layerId && layerId in config.layers) {
      config.layers[layerId as WeatherVariable].enabled = target.checked;
      render();
      callbacks.onConfigChange(config);
    }
  });

  bodyEl?.addEventListener('input', (ev) => {
    const input = ev.target as HTMLInputElement | null;
    if (!input) return;

    if (input.dataset.changeOpacity === '1') {
      const pct = Number(input.value);
      config.change.opacity = Math.max(0.2, Math.min(1, pct / 100));
      const valSpan = input.parentElement?.querySelector('.opacity-val');
      if (valSpan) valSpan.textContent = `${pct}%`;
      callbacks.onChangeConfigChange({ ...config.change });
      return;
    }

    if (input.dataset.diffOpacity === '1') {
      const pct = Number(input.value);
      config.diff.opacity = Math.max(0.2, Math.min(1, pct / 100));
      const valSpan = input.parentElement?.querySelector('.opacity-val');
      if (valSpan) valSpan.textContent = `${pct}%`;
      callbacks.onDiffConfigChange({ ...config.diff });
      return;
    }

    const opacityVar = input.dataset.opacity as WeatherVariable | undefined;
    if (!opacityVar || !(opacityVar in config.layers)) return;

    const pct = Number(input.value);
    config.layers[opacityVar].opacity = Math.max(0.05, Math.min(1, pct / 100));
    const valSpan = input.parentElement?.querySelector('.opacity-val');
    if (valSpan) {
      valSpan.textContent = `${pct}%`;
    }
    callbacks.onConfigChange(config);
  });

  render();

  return {
    getConfig: () => config,

    getActiveWeatherVariables(): WeatherVariable[] {
      const active: WeatherVariable[] = [];
      for (const spec of LAYER_SPECS) {
        if (config.layers[spec.id].enabled) {
          active.push(spec.id);
        }
      }
      return active;
    },

    setLayerEnabled(variable: WeatherVariable, enabled: boolean, opacity?: number): void {
      config.layers[variable].enabled = enabled;
      if (opacity !== undefined) {
        config.layers[variable].opacity = Math.max(0.05, Math.min(1, opacity));
      }
      render();
      callbacks.onConfigChange(config);
    },

    setDisastersVisible(visible: boolean): void {
      config.disastersVisible = visible;
      render();
      callbacks.onConfigChange(config);
    },

    setActiveModel(model: WeatherModelId): void {
      config.activeModel = model;
      if (config.diff.enabled) {
        config.diff.enabled = false;
        callbacks.onDiffConfigChange({ ...config.diff });
      }
      render();
      callbacks.onModelChange(model);
    },

    setDiffConfig(partial: Partial<DiffModeConfig>): void {
      Object.assign(config.diff, partial);
      if (config.diff.enabled && config.change.enabled) {
        config.change.enabled = false;
        callbacks.onChangeConfigChange({ ...config.change });
      }
      if (config.diff.modelA === config.diff.modelB) {
        config.diff.modelB = config.diff.modelA === 'gfs' ? 'ifs' : 'gfs';
      }
      render();
      callbacks.onDiffConfigChange({ ...config.diff });
    },

    setChangeConfig(partial: Partial<ChangeOverTimeConfig>): void {
      Object.assign(config.change, partial);
      if (config.change.enabled && config.diff.enabled) {
        config.diff.enabled = false;
        callbacks.onDiffConfigChange({ ...config.diff });
      }
      render();
      callbacks.onChangeConfigChange({ ...config.change });
    },

    setContrastMode(mode: ContrastMode): void {
      if (config.contrastMode === mode) return;
      config.contrastMode = mode;
      render();
      callbacks.onConfigChange(config);
    },

    setChangeReferenceStatus(status: ChangeReferenceStatus | null): void {
      changeRefStatus = status;
      renderRunBadge();
      updateDynamicTickLabelsInPlace();
    },

    setDynamicRanges(
      ranges: Record<ScalarContrastVariable, DisplayRange>,
      diffMaxAbs: number,
    ): void {
      dynamicRanges.temp.min = ranges.temp.min;
      dynamicRanges.temp.max = ranges.temp.max;
      dynamicRanges.clouds.min = ranges.clouds.min;
      dynamicRanges.clouds.max = ranges.clouds.max;
      dynamicRanges.precip.min = ranges.precip.min;
      dynamicRanges.precip.max = ranges.precip.max;
      dynamicRanges.pressure.min = ranges.pressure.min;
      dynamicRanges.pressure.max = ranges.pressure.max;
      dynamicDiffMaxAbs = diffMaxAbs;
      updateDynamicTickLabelsInPlace();
    },

    setModelsMeta(models: WeatherModelSummary[]): void {
      modelsMeta = models;
      // Ensure diff model pair selects two available models if available
      const avail = models.filter((m) => m.available).map((m) => m.id);
      if (avail.length >= 2) {
        if (!avail.includes(config.diff.modelA)) config.diff.modelA = avail[0];
        if (!avail.includes(config.diff.modelB) || config.diff.modelB === config.diff.modelA) {
          config.diff.modelB = avail.find((id) => id !== config.diff.modelA) ?? avail[1];
        }
      }
      render();
    },

    setManifest(manifest: SerializedWeatherRunManifest | null): void {
      currentManifest = manifest;
      render();
    },

    setModelSwitching(loading: boolean): void {
      if (modelSwitching === loading) return;
      modelSwitching = loading;
      renderRunBadge();
    },

    setLocale(next: NearLocale): void {
      if (locale === next) return;
      locale = next;
      render();
    },
  };
}
