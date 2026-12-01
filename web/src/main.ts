import './styles.css';
import Globe from 'globe.gl';
import type { PerspectiveCamera } from 'three';
import {
  WEATHER_MODEL_CATALOG,
  type EventType,
  type SerializedEvent,
  type SerializedWeatherRunManifest,
  type WeatherModelId,
  type WeatherVariable,
} from '@disaster-globe/shared';
import {
  fetchEventById,
  fetchEvents,
  fetchStats,
  fetchWeatherManifest,
  fetchWeatherModels,
  type TimeRangeOption,
} from './api';
import { formatEventTooltip, getEventKey } from './globeConfig';
import { createDetailPanel } from './detailPanel';
import { createSidebar } from './sidebar';
import { createHazardLayerManager } from './layers/hazardLayerManager';
import { createPerfOverlay, type PerfSnapshot } from './dev/perfOverlay';
import { computeStatsFromEvents, generateSyntheticEvents } from './dev/syntheticEvents';
import {
  WeatherTextureManager,
  findFrameBracketForValidTime,
  type LoadedWeatherTexture,
} from './weather/weatherTextureManager';
import {
  DIFF_MAX_ABS_BY_VAR,
  createWeatherOverlayLayer,
  type DiffVariable,
} from './weather/weatherOverlayLayer';
import { createWindParticlesLayer } from './weather/windParticlesLayer';
import {
  createWeatherPanel,
  type ChangeOverTimeConfig,
  type DiffModeConfig,
  type WeatherLayersConfig,
} from './weather/weatherPanel';
import {
  CHANGE_DEFAULT_MAX_ABS,
  FIXED_DISPLAY_RANGES,
  computeChangeDelta,
  computeDeltaPercentileMaxAbs,
  computePercentileRangeFromPixels,
  interpolateDisplayRange,
  resolveReferenceBracket,
  stepSmoothedRange,
  stepSmoothedScalar,
  type ChangeReferenceMode,
  type ContrastMode,
  type DisplayRange,
  type ScalarContrastVariable,
} from './weather/changeAndContrast';
import { createTimeSlider, type TimeSliderState } from './weather/timeSlider';
import { createGlobeSurfacePicker, formatPointProbeHtml } from './weather/pointProbe';
import { createModelLabPanel } from './lab/modelLabPanel';
import { createNearMeGlobeLayer } from './layers/nearMeLayer';
import { APP_I18N, saveLocalePreference, type AppLocale } from './i18n';
import { NEAR_I18N, type NearLocale } from './near/i18n';
import type { UserLocation } from './near/locationStore';
import { LocationWeatherSampler } from './near/locationWeatherSampler';
import { createNearMePanel } from './near/nearMePanel';
import type { RadiusPresetKm } from './near/relevanceConfig';
import {
  detectNewWatchOrCloseHazards,
  evaluateNearbyHazards,
  type NearbyReport,
} from './near/relevanceEngine';
import {
  createLayoutManager,
  type LayoutStateSnapshot,
  type RightTabId,
  type SheetSnap,
} from './ui/layoutManager';
import { createLegendStrip } from './ui/legendStrip';

const REFRESH_INTERVAL_MS = 5 * 60 * 1000;
const HOVER_RAYCAST_THROTTLE_MS = 40;
const CLICK_DRAG_THRESHOLD_PX = 6;
const EARTH_NIGHT_TEXTURE_URL =
  'https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-night.jpg';
const EARTH_BUMP_TEXTURE_URL =
  'https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-topology.png';
const NIGHT_SKY_TEXTURE_URL =
  'https://cdn.jsdelivr.net/npm/three-globe/example/img/night-sky.png';

const container = document.getElementById('globe-container');
const detailContentEl = document.getElementById('detail-content');
const tooltipEl = document.getElementById('globe-tooltip');

if (!container || !detailContentEl || !tooltipEl) {
  throw new Error('Missing required application DOM elements');
}

const urlParams = new URLSearchParams(window.location.search);
// Dev-only perf overlay (strictly excluded from production builds; hidden by default, F to toggle)
const perfEnabled = import.meta.env.DEV;

// Honor prefers-reduced-motion media query reactively
const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
let reducedMotion = reducedMotionQuery.matches;
let userAutoRotateEnabled = !reducedMotion;
let activeTimeRange: TimeRangeOption = 'active';
let syntheticCount: number | null = null;
let activeListController: AbortController | null = null;
let activeDetailController: AbortController | null = null;
let activeWeatherController: AbortController | null = null;
let activeDiffController: AbortController | null = null;

// Manifest cache keyed by model ID for fast, clean model switching & diff mode
const manifestsByModel = new Map<WeatherModelId, SerializedWeatherRunManifest | null>();
let activeModelId: WeatherModelId = 'gfs';

// Initialize Globe (GPU layers handle both weather and disasters cleanly under ~30 draw calls)
const globe = new Globe(container)
  .width(window.innerWidth)
  .height(window.innerHeight)
  .globeImageUrl(EARTH_NIGHT_TEXTURE_URL)
  .bumpImageUrl(EARTH_BUMP_TEXTURE_URL)
  .backgroundImageUrl(NIGHT_SKY_TEXTURE_URL)
  .showAtmosphere(true)
  .atmosphereColor('#3b82f6')
  .atmosphereAltitude(0.18)
  .enablePointerInteraction(false);

const renderer = globe.renderer();
const applyCappedPixelRatio = (): void => {
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
};
applyCappedPixelRatio();

const controls = globe.controls();
controls.autoRotate = userAutoRotateEnabled;
controls.autoRotateSpeed = 0.35;
controls.enableDamping = true;
controls.dampingFactor = 0.08;

// Start facing the Pacific / East Asia where global weather & seismic features are rich
globe.pointOfView({ lat: 18, lng: -155, altitude: 2.15 });

const globeRadius = globe.getGlobeRadius();
const scene = globe.scene();

// 1. Global Weather Layer (sits underneath the disaster layer)
const weatherOverlay = createWeatherOverlayLayer(globeRadius);
scene.add(weatherOverlay.mesh);

const windLayer = createWindParticlesLayer(globeRadius, renderer);
windLayer.setReducedMotion(reducedMotion);
scene.add(windLayer.mesh);

// 2. GPU InstancedMesh Disaster Layer (sits above the weather layer)
const hazardManager = createHazardLayerManager(globeRadius);
hazardManager.setReducedMotion(reducedMotion);
scene.add(hazardManager.group);

// 3. Single-Draw-Call "Near me" Overlay Layer (marker + radius/accuracy ring + Watch/Close arcs)
const nearMeLayer = createNearMeGlobeLayer(globeRadius);
nearMeLayer.setReducedMotion(reducedMotion);
scene.add(nearMeLayer.mesh);

const surfacePicker = createGlobeSurfacePicker(globeRadius);
const locationWeatherSampler = new LocationWeatherSampler();

let currentSliderState: TimeSliderState | null = null;
let latestNearReport: NearbyReport | null = null;
let knownNearEventKeys = new Set<string>();
let hasNearAlertBaseline = false;
let unreadNearAlerts = 0;
let nearBgWeatherTimer: number | null = null;

const primaryTextures = new WeatherTextureManager(() => {
  syncWeatherFrameBindings();
  refreshNearWeatherNow(false);
});

// Secondary texture cache used exclusively for Model B in Difference Mode (disposed on exit)
const diffCompareTextures = new WeatherTextureManager(() => {
  syncWeatherFrameBindings();
});

const weatherPanel = createWeatherPanel({
  onConfigChange: (config) => {
    applyWeatherLayerConfig(config);
  },
  onModelChange: (nextModel) => {
    void switchActiveModel(nextModel);
  },
  onDiffConfigChange: (diffCfg) => {
    void handleDiffConfigChange(diffCfg);
  },
  onChangeConfigChange: (changeCfg) => {
    handleChangeConfigChange(changeCfg);
  },
});

const modelLab = createModelLabPanel();

const detailPanel = createDetailPanel(detailContentEl);

function applyGlobeCenterOffset(snap: LayoutStateSnapshot): void {
  const cam = globe.camera() as PerspectiveCamera | null;
  if (!cam || typeof cam.setViewOffset !== 'function') return;
  if (snap.globeOffsetX !== 0 || snap.globeOffsetY !== 0) {
    cam.setViewOffset(
      snap.viewportWidth,
      snap.viewportHeight,
      -snap.globeOffsetX,
      -snap.globeOffsetY,
      snap.viewportWidth,
      snap.viewportHeight,
    );
  } else {
    cam.clearViewOffset();
  }
}

const layoutManager = createLayoutManager({
  onLayoutChange: (snap) => {
    applyGlobeCenterOffset(snap);
    if (
      snap.creditsOpen ||
      (snap.mode === 'phone-portrait' && snap.mobileSurface !== null && snap.phoneSnap === 'full')
    ) {
      hoveredEvent = null;
      activeProbeHtml = null;
      hideTooltipImmediately();
    } else if (!tooltipEl.hidden) {
      scheduleTooltipUpdate();
    }
  },
  onRightTabActivated: (tab) => {
    if (tab === 'lab') {
      void modelLab.refresh();
    } else if (tab === 'near') {
      if (unreadNearAlerts > 0) {
        unreadNearAlerts = 0;
        nearMePanel.setUnreadBadgeCount(0);
      }
      scheduleNearBgWeatherLoad();
    }
  },
  onDetailsClosed: () => {
    activeDetailController?.abort();
    sidebar.setSelectedKey(null);
    hazardManager.setSelectedEvent(null);
    detailPanel.clear();
    controls.autoRotate = userAutoRotateEnabled && !reducedMotion;
  },
  onEscapeIntercept: () => {
    if (nearMePanel.isPickingOnGlobe()) {
      nearMePanel.setPickingOnGlobe(false);
      return true;
    }
    return false;
  },
});

const detailBackNearBtn = document.getElementById('detail-back-near') as HTMLButtonElement | null;
const navLangBtn = document.getElementById('nav-lang-btn') as HTMLButtonElement | null;

function syncNearBackLabel(locale: NearLocale): void {
  if (detailBackNearBtn) {
    detailBackNearBtn.textContent = NEAR_I18N[locale].backToNearMe;
  }
}

function syncStaticChromeLocale(locale: AppLocale): void {
  const s = APP_I18N[locale];
  document.documentElement.lang = locale;

  if (navLangBtn) {
    navLangBtn.textContent = s.langToggleShort;
    navLangBtn.title = s.langToggleTitle;
    navLangBtn.setAttribute('aria-label', s.langToggleAria);
  }

  const setText = (id: string, text: string): void => {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  };

  setText('nav-events-label', s.navEvents);
  setText('nav-layers-label', s.navLayers);
  setText('nav-lab-full', s.navLabFull);
  setText('nav-lab-short', s.navLabShort);
  setText('rail-events-label', s.navEvents);
  setText('left-sheet-title', s.sheetEvents);
  setText('right-sheet-title', s.sheetInspector);
  setText('tab-btn-layers', s.tabLayers);
  setText('tab-btn-details', s.tabDetails);
  setText('tab-btn-lab', s.tabLab);
  setText('refresh-interval-label', s.refreshInterval);
  setText('lab-subtitle-text', s.labSubtitle);
  setText('credits-popover-title', s.creditsTitle);
  setText('credits-grp-weather', s.creditsGroupWeather);
  setText('credits-grp-hazards', s.creditsGroupHazards);
  setText('credits-grp-geo', s.creditsGroupGeo);

  const snapLabels: Record<string, string> = {
    peek: s.snapPeek,
    half: s.snapHalf,
    full: s.snapFull,
  };
  for (const btn of document.querySelectorAll<HTMLButtonElement>('button[data-sheet-snap]')) {
    const snapKey = btn.dataset.sheetSnap;
    if (snapKey && snapLabels[snapKey]) {
      btn.textContent = snapLabels[snapKey];
    }
  }
}

function getDiffVarLabel(variable: DiffVariable, locale: AppLocale): string {
  const s = APP_I18N[locale];
  if (variable === 'temp') return s.layerNames.temp;
  if (variable === 'wind') return s.stripShortLabel.wind;
  return s.stripShortLabel.pressure;
}

function refreshNearWeatherNow(recomputeCycloneWeather = false): void {
  const loc = nearMePanel.getLocation();
  if (!loc) {
    nearMePanel.setWeatherSeries(null, activeModelId);
    return;
  }
  const series = locationWeatherSampler.sampleSeriesNow(
    loc.lat,
    loc.lon,
    primaryTextures.getManifest(),
    primaryTextures,
  );
  nearMePanel.setWeatherSeries(series, activeModelId);
  if (recomputeCycloneWeather && latestNearReport?.hazards.some((h) => h.type === 'cyclone')) {
    recomputeNearMe({ checkForNewAlerts: false, startBgWeather: false });
  }
}

function scheduleNearBgWeatherLoad(): void {
  if (nearBgWeatherTimer !== null) {
    window.clearTimeout(nearBgWeatherTimer);
    nearBgWeatherTimer = null;
  }
  const loc = nearMePanel.getLocation();
  const snap = layoutManager.getState();
  const isNearTabOpen = snap.rightDockOpen && snap.activeRightTab === 'near';
  const manifest = primaryTextures.getManifest();
  if (!loc || !isNearTabOpen || !manifest) {
    return;
  }
  // Lazy background Image decode (zero fetch/XHR, zero GPU textures, zero coordinates sent)
  nearBgWeatherTimer = window.setTimeout(() => {
    nearBgWeatherTimer = null;
    void locationWeatherSampler.loadRemainingFramesInBackground(
      primaryTextures.getManifest(),
      primaryTextures,
      () => {
        refreshNearWeatherNow(true);
      },
    );
  }, 600);
}

function recomputeNearMe(opts: {
  checkForNewAlerts?: boolean;
  startBgWeather?: boolean;
  resetBaseline?: boolean;
} = {}): void {
  const loc = nearMePanel.getLocation();
  if (!loc) {
    latestNearReport = null;
    knownNearEventKeys.clear();
    hasNearAlertBaseline = false;
    unreadNearAlerts = 0;
    nearMePanel.setUnreadBadgeCount(0);
    nearMeLayer.updateState(null, nearMePanel.getRadiusKm(), []);
    nearMePanel.setReport(null, sidebar.getSelectedType());
    nearMePanel.setWeatherSeries(null, activeModelId);
    locationWeatherSampler.cancelBackgroundLoads();
    return;
  }

  if (opts.resetBaseline) {
    knownNearEventKeys.clear();
    hasNearAlertBaseline = false;
  }

  const allEvents = sidebar.getAllEvents();
  const report = evaluateNearbyHazards(allEvents, loc.lat, loc.lon, {
    radiusKm: nearMePanel.getRadiusKm(),
    locale: nearMePanel.getLocale(),
    sampleWeatherAtTime: (lat, lon, validMs) =>
      locationWeatherSampler.sampleAtValidTime(
        lat,
        lon,
        validMs,
        primaryTextures.getManifest(),
        primaryTextures,
      ),
  });

  latestNearReport = report;
  nearMeLayer.updateState(loc, report.radiusKm, report.hazards);
  nearMePanel.setReport(report, sidebar.getSelectedType());
  refreshNearWeatherNow(false);

  if (opts.checkForNewAlerts && hasNearAlertBaseline) {
    const freshAlerts = detectNewWatchOrCloseHazards(knownNearEventKeys, report.hazards);
    if (freshAlerts.length > 0) {
      nearMePanel.showAlertToast(freshAlerts, () => {
        layoutManager.openRightTab('near');
      });
      const snap = layoutManager.getState();
      const nearOpen = snap.rightDockOpen && snap.activeRightTab === 'near';
      if (!nearOpen) {
        unreadNearAlerts += freshAlerts.length;
        nearMePanel.setUnreadBadgeCount(unreadNearAlerts);
      }
      nearMePanel.maybeSendBrowserNotifications(freshAlerts);
    }
  }

  if (allEvents.length > 0) {
    knownNearEventKeys = new Set(report.hazards.map((h) => h.key));
    hasNearAlertBaseline = true;
  }

  if (opts.startBgWeather) {
    scheduleNearBgWeatherLoad();
  }
}

const nearMePanel = createNearMePanel({
  onLocationChange: () => {
    recomputeNearMe({ checkForNewAlerts: false, startBgWeather: true, resetBaseline: true });
  },
  onRadiusChange: () => {
    recomputeNearMe({ checkForNewAlerts: false, startBgWeather: false, resetBaseline: true });
  },
  onLocaleChange: (nextLocale) => {
    applyGlobalLocale(nextLocale);
    recomputeNearMe({ checkForNewAlerts: false, startBgWeather: false });
  },
  onPickModeChange: (active) => {
    container.style.cursor = active ? 'crosshair' : 'grab';
    if (active) {
      setHoverState(null, null);
      const snap = layoutManager.getState();
      if (snap.mode === 'phone-portrait') {
        layoutManager.setPhoneSnap('peek');
      }
    }
  },
  onSelectHazard: (event) => {
    selectEvent(event);
  },
  onTypeFilterChange: (nextType) => {
    sidebar.setSelectedType(nextType);
  },
  onRequestFlyToLocation: (lat, lon) => {
    controls.autoRotate = false;
    globe.pointOfView({ lat, lng: lon, altitude: 1.55 }, reducedMotion ? 0 : 750);
  },
});

const legendStrip = createLegendStrip(() => {
  layoutManager.notifyBarsChanged();
});

const timeSlider = createTimeSlider((sliderState) => {
  currentSliderState = sliderState;
  syncWeatherFrameBindings();
  hazardManager.setForecastTime(sliderState.validTimeMs);
});
timeSlider.setReducedMotion(reducedMotion);

const SCALAR_CONTRAST_VARS: readonly ScalarContrastVariable[] = [
  'temp',
  'clouds',
  'precip',
  'pressure',
];

// Cached per-frame 2nd-98th percentile ranges and symmetric delta 98th maxAbs
const framePercentileCache = new Map<string, DisplayRange>();
const deltaMaxAbsCache = new Map<string, number>();
let lastPercentileManifestKey: string | null = null;

// Pre-allocated smoothing state (updated in-place inside scene.onBeforeRender with zero allocations)
const smoothedRanges: Record<ScalarContrastVariable, DisplayRange> = {
  temp: { ...FIXED_DISPLAY_RANGES.temp },
  clouds: { ...FIXED_DISPLAY_RANGES.clouds },
  precip: { ...FIXED_DISPLAY_RANGES.precip },
  pressure: { ...FIXED_DISPLAY_RANGES.pressure },
};
const targetRanges: Record<ScalarContrastVariable, DisplayRange> = {
  temp: { ...FIXED_DISPLAY_RANGES.temp },
  clouds: { ...FIXED_DISPLAY_RANGES.clouds },
  precip: { ...FIXED_DISPLAY_RANGES.precip },
  pressure: { ...FIXED_DISPLAY_RANGES.pressure },
};
let smoothedDiffMaxAbs: number = CHANGE_DEFAULT_MAX_ABS.temp;
let targetDiffMaxAbs: number = CHANGE_DEFAULT_MAX_ABS.temp;
let dynamicLabelsDirty = false;
let lastLegendUiSyncMs = 0;
let activeChangeRefLabel: string | undefined;

function ensurePercentileCacheForManifest(manifest: SerializedWeatherRunManifest | null): void {
  const key = manifest ? `${manifest.model}:${manifest.runId}` : null;
  if (key !== lastPercentileManifestKey) {
    framePercentileCache.clear();
    deltaMaxAbsCache.clear();
    lastPercentileManifestKey = key;
  }
}

function getOrComputeFramePercentile(
  manifest: SerializedWeatherRunManifest,
  frameIndex: number,
  variable: ScalarContrastVariable,
): DisplayRange | null {
  ensurePercentileCacheForManifest(manifest);
  const cacheKey = `${manifest.model}:${manifest.runId}:${frameIndex}:${variable}`;
  const cached = framePercentileCache.get(cacheKey);
  if (cached) return cached;

  const tex = primaryTextures.getCached(frameIndex, variable);
  if (!tex) return null;
  const computed = computePercentileRangeFromPixels(
    tex.pixels,
    tex.width,
    tex.height,
    variable,
    tex.meta,
  );
  framePercentileCache.set(cacheKey, computed);
  return computed;
}

function getOrComputeDeltaMaxAbs(
  cacheKey: string,
  texNow: LoadedWeatherTexture | null,
  texRef: LoadedWeatherTexture | null,
  variable: DiffVariable,
): number | null {
  const cached = deltaMaxAbsCache.get(cacheKey);
  if (cached !== undefined) return cached;
  if (!texNow || !texRef) return null;
  if (texNow.width !== texRef.width || texNow.height !== texRef.height) {
    return CHANGE_DEFAULT_MAX_ABS[variable];
  }
  const maxAbs = computeDeltaPercentileMaxAbs(
    texNow.pixels,
    texNow.meta,
    texRef.pixels,
    texRef.meta,
    texNow.width,
    texNow.height,
    variable,
  );
  deltaMaxAbsCache.set(cacheKey, maxAbs);
  return maxAbs;
}

function syncPerfModelLabel(): void {
  const cfg = weatherPanel.getConfig();
  if (cfg.change.enabled) {
    const m = WEATHER_MODEL_CATALOG[activeModelId].shortLabel;
    perfOverlay.setActiveModelLabel(`Δ ${m}`);
  } else if (cfg.diff.enabled) {
    const a = WEATHER_MODEL_CATALOG[cfg.diff.modelA].shortLabel;
    const b = WEATHER_MODEL_CATALOG[cfg.diff.modelB].shortLabel;
    perfOverlay.setActiveModelLabel(`${a}−${b}`);
  } else {
    perfOverlay.setActiveModelLabel(WEATHER_MODEL_CATALOG[activeModelId].shortLabel);
  }
}

function syncLegendStrip(): void {
  const hasWeather = Boolean(primaryTextures.getManifest()?.frames.length);
  legendStrip.update(weatherPanel.getConfig(), hasWeather, {
    ranges: smoothedRanges,
    diffMaxAbs: smoothedDiffMaxAbs,
    changeRefLabel: activeChangeRefLabel,
  });
}

function applyFixedContrastRanges(): void {
  for (let i = 0; i < SCALAR_CONTRAST_VARS.length; i++) {
    const v = SCALAR_CONTRAST_VARS[i];
    const fixed = FIXED_DISPLAY_RANGES[v];
    targetRanges[v].min = fixed.min;
    targetRanges[v].max = fixed.max;
    smoothedRanges[v].min = fixed.min;
    smoothedRanges[v].max = fixed.max;
    weatherOverlay.setDisplayRange(v, fixed.min, fixed.max);
  }
  const cfg = weatherPanel.getConfig();
  const activeDiffVar = cfg.change.enabled ? cfg.change.variable : cfg.diff.variable;
  targetDiffMaxAbs = DIFF_MAX_ABS_BY_VAR[activeDiffVar].maxAbs;
  smoothedDiffMaxAbs = targetDiffMaxAbs;
  weatherOverlay.setDiffMaxAbs(null);
  dynamicLabelsDirty = false;
}

function stepContrastSmoothing(deltaSec: number, nowMs: number): void {
  const cfg = weatherPanel.getConfig();
  if (cfg.contrastMode !== 'auto') return;

  if (cfg.change.enabled || cfg.diff.enabled) {
    const nextMaxAbs = stepSmoothedScalar(smoothedDiffMaxAbs, targetDiffMaxAbs, deltaSec, 0.22);
    if (nextMaxAbs !== smoothedDiffMaxAbs) {
      smoothedDiffMaxAbs = nextMaxAbs;
      dynamicLabelsDirty = true;
    }
    weatherOverlay.setDiffMaxAbs(smoothedDiffMaxAbs);
  } else {
    for (let i = 0; i < SCALAR_CONTRAST_VARS.length; i++) {
      const v = SCALAR_CONTRAST_VARS[i];
      if (!cfg.layers[v].enabled) continue;
      if (stepSmoothedRange(smoothedRanges[v], targetRanges[v], deltaSec, 0.22)) {
        dynamicLabelsDirty = true;
      }
      weatherOverlay.setDisplayRange(v, smoothedRanges[v].min, smoothedRanges[v].max);
    }
  }

  if (dynamicLabelsDirty && nowMs - lastLegendUiSyncMs >= 180) {
    dynamicLabelsDirty = false;
    lastLegendUiSyncMs = nowMs;
    weatherPanel.setDynamicRanges(smoothedRanges, smoothedDiffMaxAbs);
    syncLegendStrip();
  }
}

function applyWeatherLayerConfig(config: WeatherLayersConfig): void {
  hazardManager.setVisible(config.disastersVisible);
  weatherOverlay.setLayerStates({
    temp: config.layers.temp,
    clouds: config.layers.clouds,
    precip: config.layers.precip,
    pressure: config.layers.pressure,
  });
  if (config.change.enabled) {
    weatherOverlay.setDiffMode({
      enabled: true,
      variable: config.change.variable,
      opacity: config.change.opacity,
    });
  } else {
    weatherOverlay.setDiffMode({
      enabled: config.diff.enabled,
      variable: config.diff.variable,
      opacity: config.diff.opacity,
    });
  }
  windLayer.setEnabled(config.layers.wind.enabled);
  windLayer.setOpacity(config.layers.wind.opacity);
  if (config.contrastMode === 'fixed') {
    applyFixedContrastRanges();
  } else {
    dynamicLabelsDirty = true;
  }
  syncWeatherFrameBindings();
  weatherPanel.setDynamicRanges(smoothedRanges, smoothedDiffMaxAbs);
  syncLegendStrip();
}

function syncWeatherFrameBindings(): void {
  const cfg = weatherPanel.getConfig();

  if (cfg.change.enabled) {
    const manifest = primaryTextures.getManifest();
    if (!currentSliderState || !manifest) {
      timeSlider.setLoading(true);
      return;
    }

    const changeVar = cfg.change.variable;
    const { frameA, frameB, mix } = currentSliderState;
    const ref = resolveReferenceBracket(manifest, currentSliderState, cfg.change.reference);
    if (!ref) return;

    const preloadVars: WeatherVariable[] =
      cfg.layers.wind.enabled && changeVar !== 'wind' ? [changeVar, 'wind'] : [changeVar];
    primaryTextures.preloadAround(frameA, frameB, preloadVars);
    primaryTextures.preloadReferenceFrames(ref.frameA, ref.frameB, changeVar);

    const loadingNow = primaryTextures.isLoadingFrame(frameA, frameB, [changeVar]);
    const loadingRef = primaryTextures.isLoadingFrame(ref.frameA, ref.frameB, [changeVar]);
    const loadingChange = loadingNow || loadingRef;

    const nowLabel = `+${String(Math.max(0, Math.round(currentSliderState.forecastHour))).padStart(2, '0')}h`;
    const refLabelChanged = activeChangeRefLabel !== ref.shortLabel;
    activeChangeRefLabel = ref.shortLabel;

    timeSlider.setLoading(loadingChange);
    weatherPanel.setModelSwitching(loadingChange);
    weatherPanel.setChangeReferenceStatus({
      nowLabel,
      refLabel: ref.shortLabel,
      loading: loadingChange,
    });

    const loc = nearMePanel.getLocale();
    const mLabel = WEATHER_MODEL_CATALOG[activeModelId].shortLabel;
    const varLabel = getDiffVarLabel(changeVar, loc);
    timeSlider.setHeaderNote(APP_I18N[loc].timebarChangeNote(mLabel, varLabel, nowLabel, ref.shortLabel));

    const nowA = primaryTextures.getCached(frameA, changeVar);
    const nowB = primaryTextures.getCached(frameB, changeVar);
    const refA = primaryTextures.getCached(ref.frameA, changeVar);
    const refB = primaryTextures.getCached(ref.frameB, changeVar);

    const bound = weatherOverlay.bindDiffTextures(
      changeVar,
      nowA,
      nowB,
      mix,
      refA,
      refB,
      ref.mix,
    );

    if (bound && primaryTextures.hasRetiredTextures()) {
      primaryTextures.flushRetiredTextures();
    }

    if (cfg.contrastMode === 'auto') {
      ensurePercentileCacheForManifest(manifest);
      const kA = `chg:${manifest.model}:${manifest.runId}:${changeVar}:${frameA}:${ref.frameA}`;
      const kB = `chg:${manifest.model}:${manifest.runId}:${changeVar}:${frameB}:${ref.frameB}`;
      const mA = getOrComputeDeltaMaxAbs(kA, nowA, refA, changeVar);
      const mB = getOrComputeDeltaMaxAbs(kB, nowB, refB, changeVar);
      if (mA !== null && mB !== null) {
        targetDiffMaxAbs = mA + (mB - mA) * mix;
        dynamicLabelsDirty = true;
      } else if (mA !== null) {
        targetDiffMaxAbs = mA;
        dynamicLabelsDirty = true;
      } else if (mB !== null) {
        targetDiffMaxAbs = mB;
        dynamicLabelsDirty = true;
      }
    } else {
      targetDiffMaxAbs = DIFF_MAX_ABS_BY_VAR[changeVar].maxAbs;
      smoothedDiffMaxAbs = targetDiffMaxAbs;
      weatherOverlay.setDiffMaxAbs(null);
    }

    if (cfg.layers.wind.enabled) {
      windLayer.setFrameMix(mix);
      windLayer.bindWindTextures(
        primaryTextures.getCached(frameA, 'wind'),
        primaryTextures.getCached(frameB, 'wind'),
      );
    }
    if (refLabelChanged) {
      syncLegendStrip();
    }
    return;
  }

  if (cfg.diff.enabled) {
    const manifestA = primaryTextures.getManifest();
    const manifestB = diffCompareTextures.getManifest();
    if (!currentSliderState || !manifestA || !manifestB) {
      timeSlider.setLoading(true);
      return;
    }

    const diffVar = cfg.diff.variable;
    const brA = findFrameBracketForValidTime(manifestA, currentSliderState.validTimeMs);
    const brB = findFrameBracketForValidTime(manifestB, currentSliderState.validTimeMs);
    if (!brA || !brB) return;

    const preloadVarsA: WeatherVariable[] = cfg.layers.wind.enabled && diffVar !== 'wind'
      ? [diffVar, 'wind']
      : [diffVar];
    primaryTextures.preloadAround(brA.frameA, brA.frameB, preloadVarsA);
    diffCompareTextures.preloadAround(brB.frameA, brB.frameB, [diffVar]);

    const loadingDiff =
      primaryTextures.isLoadingFrame(brA.frameA, brA.frameB, [diffVar]) ||
      diffCompareTextures.isLoadingFrame(brB.frameA, brB.frameB, [diffVar]);
    timeSlider.setLoading(loadingDiff);
    weatherPanel.setModelSwitching(loadingDiff);

    const a1 = primaryTextures.getCached(brA.frameA, diffVar);
    const a2 = primaryTextures.getCached(brA.frameB, diffVar);
    const b1 = diffCompareTextures.getCached(brB.frameA, diffVar);
    const b2 = diffCompareTextures.getCached(brB.frameB, diffVar);

    const bound = weatherOverlay.bindDiffTextures(
      diffVar,
      a1,
      a2,
      brA.mix,
      b1,
      b2,
      brB.mix,
    );

    if (bound) {
      primaryTextures.flushRetiredTextures();
      diffCompareTextures.flushRetiredTextures();
    }

    if (cfg.contrastMode === 'auto') {
      ensurePercentileCacheForManifest(manifestA);
      const k1 = `dif:${manifestA.model}:${manifestA.runId}:${manifestB.model}:${manifestB.runId}:${diffVar}:${brA.frameA}:${brB.frameA}`;
      const k2 = `dif:${manifestA.model}:${manifestA.runId}:${manifestB.model}:${manifestB.runId}:${diffVar}:${brA.frameB}:${brB.frameB}`;
      const m1 = getOrComputeDeltaMaxAbs(k1, a1, b1, diffVar);
      const m2 = getOrComputeDeltaMaxAbs(k2, a2, b2, diffVar);
      if (m1 !== null && m2 !== null) {
        targetDiffMaxAbs = m1 + (m2 - m1) * brA.mix;
        dynamicLabelsDirty = true;
      } else if (m1 !== null) {
        targetDiffMaxAbs = m1;
        dynamicLabelsDirty = true;
      } else if (m2 !== null) {
        targetDiffMaxAbs = m2;
        dynamicLabelsDirty = true;
      }
    } else {
      targetDiffMaxAbs = DIFF_MAX_ABS_BY_VAR[diffVar].maxAbs;
      smoothedDiffMaxAbs = targetDiffMaxAbs;
      weatherOverlay.setDiffMaxAbs(null);
    }

    if (cfg.layers.wind.enabled) {
      windLayer.setFrameMix(brA.mix);
      windLayer.bindWindTextures(
        primaryTextures.getCached(brA.frameA, 'wind'),
        primaryTextures.getCached(brA.frameB, 'wind'),
      );
    }
    return;
  }

  primaryTextures.clearProtectedFrames();
  const manifest = primaryTextures.getManifest();
  if (!currentSliderState || !manifest) {
    return;
  }

  const activeVars = weatherPanel.getActiveWeatherVariables();
  const { frameA, frameB, mix } = currentSliderState;

  primaryTextures.preloadAround(frameA, frameB, activeVars);
  const loading = primaryTextures.isLoadingFrame(frameA, frameB, activeVars);
  timeSlider.setLoading(loading);
  weatherPanel.setModelSwitching(loading);

  weatherOverlay.setFrameMix(mix);
  windLayer.setFrameMix(mix);

  let allReady = true;
  for (const v of SCALAR_CONTRAST_VARS) {
    if (cfg.layers[v].enabled) {
      const tA = primaryTextures.getCached(frameA, v);
      const tB = primaryTextures.getCached(frameB, v);
      if (tA || tB) {
        weatherOverlay.bindTextures(v, tA, tB);
      } else {
        allReady = false;
      }

      if (cfg.contrastMode === 'auto') {
        const rA = getOrComputeFramePercentile(manifest, frameA, v);
        const rB = getOrComputeFramePercentile(manifest, frameB, v);
        if (rA && rB) {
          interpolateDisplayRange(rA, rB, mix, targetRanges[v]);
          dynamicLabelsDirty = true;
        } else if (rA) {
          targetRanges[v].min = rA.min;
          targetRanges[v].max = rA.max;
          dynamicLabelsDirty = true;
        } else if (rB) {
          targetRanges[v].min = rB.min;
          targetRanges[v].max = rB.max;
          dynamicLabelsDirty = true;
        }
      } else {
        const fixed = FIXED_DISPLAY_RANGES[v];
        targetRanges[v].min = fixed.min;
        targetRanges[v].max = fixed.max;
        smoothedRanges[v].min = fixed.min;
        smoothedRanges[v].max = fixed.max;
        weatherOverlay.setDisplayRange(v, fixed.min, fixed.max);
      }
    }
  }

  if (cfg.layers.wind.enabled) {
    const wA = primaryTextures.getCached(frameA, 'wind');
    const wB = primaryTextures.getCached(frameB, 'wind');
    if (wA || wB) {
      windLayer.bindWindTextures(wA, wB);
    } else {
      allReady = false;
    }
  }

  // Once all active layers for the new model have bound fresh GPU textures,
  // safely dispose the retired GPU textures from the previous model (zero black flash, zero leak).
  if (allReady && primaryTextures.hasRetiredTextures()) {
    primaryTextures.flushRetiredTextures();
  }
}

async function ensureManifestForModel(
  model: WeatherModelId,
  signal?: AbortSignal,
  forceRefresh = false,
): Promise<SerializedWeatherRunManifest | null> {
  if (!forceRefresh && manifestsByModel.has(model)) {
    return manifestsByModel.get(model) ?? null;
  }
  const manifest = await fetchWeatherManifest(model, signal);
  manifestsByModel.set(model, manifest);
  return manifest;
}

async function switchActiveModel(nextModel: WeatherModelId): Promise<void> {
  activeModelId = nextModel;
  syncPerfModelLabel();
  weatherPanel.setModelSwitching(true);
  timeSlider.setLoading(true);
  if (!weatherPanel.getConfig().change.enabled) {
    timeSlider.setHeaderNote(null);
  }

  activeWeatherController?.abort();
  activeWeatherController = new AbortController();
  const signal = activeWeatherController.signal;

  const preservedValidMs = currentSliderState?.validTimeMs ?? null;

  try {
    const manifest = await ensureManifestForModel(nextModel, signal);
    if (signal.aborted) return;

    // Defer disposal until new textures bind so the globe never flashes black
    primaryTextures.setManifest(manifest, true);
    weatherPanel.setManifest(manifest);
    timeSlider.setManifest(manifest, preservedValidMs);
    syncLegendStrip();
    layoutManager.notifyBarsChanged();
    syncWeatherFrameBindings();
    refreshNearWeatherNow(true);
    scheduleNearBgWeatherLoad();
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') return;
    console.error(`Failed to switch model to ${nextModel}:`, err);
    weatherPanel.setModelSwitching(false);
    timeSlider.setLoading(false);
  }
}

function handleChangeConfigChange(changeCfg: ChangeOverTimeConfig): void {
  syncPerfModelLabel();

  if (!changeCfg.enabled) {
    primaryTextures.clearProtectedFrames();
    activeChangeRefLabel = undefined;
    weatherPanel.setChangeReferenceStatus(null);
    const cfg = weatherPanel.getConfig();
    if (!cfg.diff.enabled) {
      weatherOverlay.clearDiffTextures();
      weatherOverlay.setDiffMode({
        enabled: false,
        variable: changeCfg.variable,
        opacity: changeCfg.opacity,
      });
      timeSlider.setHeaderNote(null);
    }
    syncLegendStrip();
    layoutManager.notifyBarsChanged();
    syncWeatherFrameBindings();
    return;
  }

  const loc = nearMePanel.getLocale();
  const s = APP_I18N[loc];
  const mLabel = WEATHER_MODEL_CATALOG[activeModelId].shortLabel;
  const varLabel = getDiffVarLabel(changeCfg.variable, loc);
  const refShort =
    changeCfg.reference === 'start'
      ? s.refStartShort
      : changeCfg.reference === 'prev'
        ? s.refPrevShort
        : s.ref24hShort;
  timeSlider.setHeaderNote(s.timebarChangeVsNote(mLabel, varLabel, refShort));
  weatherOverlay.setDiffMode({
    enabled: true,
    variable: changeCfg.variable,
    opacity: changeCfg.opacity,
  });

  const defMax = CHANGE_DEFAULT_MAX_ABS[changeCfg.variable];
  targetDiffMaxAbs = defMax;
  if (weatherPanel.getConfig().contrastMode === 'fixed') {
    smoothedDiffMaxAbs = defMax;
    weatherOverlay.setDiffMaxAbs(null);
  } else {
    dynamicLabelsDirty = true;
  }

  syncLegendStrip();
  layoutManager.notifyBarsChanged();
  syncWeatherFrameBindings();
}

async function handleDiffConfigChange(diffCfg: DiffModeConfig): Promise<void> {
  syncPerfModelLabel();

  if (!diffCfg.enabled) {
    activeDiffController?.abort();
    diffCompareTextures.setManifest(null, false); // Dispose all Model B GPU textures immediately
    const cfg = weatherPanel.getConfig();
    if (!cfg.change.enabled) {
      weatherOverlay.clearDiffTextures();
      timeSlider.setHeaderNote(null);
      weatherOverlay.setDiffMode({
        enabled: false,
        variable: diffCfg.variable,
        opacity: diffCfg.opacity,
      });
    }
    // Restore activeModelId as primary if diff mode had swapped Model A
    if (primaryTextures.getManifest()?.model !== activeModelId) {
      await switchActiveModel(activeModelId);
    } else {
      syncLegendStrip();
      syncWeatherFrameBindings();
    }
    return;
  }

  activeDiffController?.abort();
  activeDiffController = new AbortController();
  const signal = activeDiffController.signal;

  const loc = nearMePanel.getLocale();
  const aLabel = WEATHER_MODEL_CATALOG[diffCfg.modelA].shortLabel;
  const bLabel = WEATHER_MODEL_CATALOG[diffCfg.modelB].shortLabel;
  const varLabel = getDiffVarLabel(diffCfg.variable, loc);
  timeSlider.setHeaderNote(APP_I18N[loc].timebarDiffNote(aLabel, bLabel, varLabel));
  weatherPanel.setModelSwitching(true);
  timeSlider.setLoading(true);

  const preservedValidMs = currentSliderState?.validTimeMs ?? null;

  try {
    const [manifestA, manifestB] = await Promise.all([
      ensureManifestForModel(diffCfg.modelA, signal),
      ensureManifestForModel(diffCfg.modelB, signal),
    ]);
    if (signal.aborted) return;

    primaryTextures.setManifest(manifestA, true);
    diffCompareTextures.setManifest(manifestB, true);
    weatherOverlay.setDiffMode({
      enabled: true,
      variable: diffCfg.variable,
      opacity: diffCfg.opacity,
    });
    timeSlider.setManifest(manifestA, preservedValidMs);
    syncLegendStrip();
    layoutManager.notifyBarsChanged();
    syncWeatherFrameBindings();
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') return;
    console.error('Failed to initialize Difference Mode:', err);
    weatherPanel.setModelSwitching(false);
    timeSlider.setLoading(false);
  }
}

const sidebar = createSidebar({
  onSelectEvent: (event) => selectEvent(event),
  onFilterChange: (filtered) => {
    hazardManager.setEvents(filtered);
  },
  onTimeRangeChange: (nextRange) => {
    activeTimeRange = nextRange;
    if (syntheticCount === null) {
      void refreshData();
    }
  },
  onToggleAutoRotate: () => {
    userAutoRotateEnabled = !userAutoRotateEnabled;
    const layoutState = layoutManager.getState();
    const detailsOpen = layoutState.rightDockOpen && layoutState.activeRightTab === 'details';
    controls.autoRotate = userAutoRotateEnabled && !detailsOpen;
    sidebar.setAutoRotate(userAutoRotateEnabled);
  },
  onTypeFilterChange: (selectedType) => {
    if (latestNearReport) {
      nearMePanel.setReport(latestNearReport, selectedType);
    }
  },
});

sidebar.setAutoRotate(userAutoRotateEnabled);

function applyGlobalLocale(nextLocale: AppLocale): void {
  saveLocalePreference(nextLocale);
  syncStaticChromeLocale(nextLocale);
  syncNearBackLabel(nextLocale);
  sidebar.setLocale(nextLocale);
  detailPanel.setLocale(nextLocale);
  weatherPanel.setLocale(nextLocale);
  legendStrip.setLocale(nextLocale);
  timeSlider.setLocale(nextLocale);
  modelLab.setLocale(nextLocale);

  const cfg = weatherPanel.getConfig();
  if (cfg.diff.enabled) {
    const aLabel = WEATHER_MODEL_CATALOG[cfg.diff.modelA].shortLabel;
    const bLabel = WEATHER_MODEL_CATALOG[cfg.diff.modelB].shortLabel;
    const varLabel = getDiffVarLabel(cfg.diff.variable, nextLocale);
    timeSlider.setHeaderNote(APP_I18N[nextLocale].timebarDiffNote(aLabel, bLabel, varLabel));
  } else if (cfg.change.enabled) {
    syncWeatherFrameBindings();
  }
  layoutManager.notifyBarsChanged();
}

navLangBtn?.addEventListener('click', () => {
  const next: AppLocale = nearMePanel.getLocale() === 'en' ? 'vi' : 'en';
  nearMePanel.setLocale(next);
});

applyGlobalLocale(nearMePanel.getLocale());

const perfOverlay = createPerfOverlay(
  perfEnabled,
  (nextCount) => {
    setSyntheticMode(nextCount);
  },
  (visible) => {
    layoutManager.setPerfVisible(visible);
    layoutManager.notifyBarsChanged();
  },
);
syncPerfModelLabel();
applyWeatherLayerConfig(weatherPanel.getConfig());
applyGlobeCenterOffset(layoutManager.getState());

// Single GPU frame hook inside globe.gl's render loop (zero per-frame allocations)
let lastFrameMs = performance.now();
let tabHidden = document.hidden;

scene.onBeforeRender = (_renderer, _scene, camera) => {
  const now = performance.now();
  const deltaSec = Math.min(0.1, Math.max(0, (now - lastFrameMs) / 1000));
  hazardManager.updateFrame(deltaSec, camera);
  nearMeLayer.updateFrame(deltaSec, camera);
  windLayer.updateCamera(camera);
  timeSlider.stepPlayback(deltaSec);
  stepContrastSmoothing(deltaSec, now);
};

scene.onAfterRender = (activeRenderer) => {
  const now = performance.now();
  const frameDeltaMs = now - lastFrameMs;
  lastFrameMs = now;

  const mainDrawCalls = activeRenderer.info.render.calls;
  const mainTriangles = activeRenderer.info.render.triangles;

  if (!tabHidden) {
    windLayer.stepSimulation(activeRenderer, frameDeltaMs / 1000);

    const stats = hazardManager.getLayerStats();
    const totalDrawCalls = mainDrawCalls + (windLayer.isActive() ? 1 : 0);
    const textureMemMB =
      primaryTextures.getEstimatedTextureMemoryMB() +
      diffCompareTextures.getEstimatedTextureMemoryMB() +
      windLayer.getRenderTargetMemoryMB();

    perfOverlay.recordFrame(
      frameDeltaMs,
      totalDrawCalls,
      mainTriangles,
      stats.totalInstances,
      stats.activeLayers +
        (weatherOverlay.mesh.visible ? 1 : 0) +
        (windLayer.isActive() ? 1 : 0) +
        (nearMeLayer.isActive() ? 1 : 0),
      stats.lodPercent,
      activeRenderer.getPixelRatio(),
      textureMemMB,
      windLayer.getActiveParticleCount(),
    );
  }
};

// Pause WebGL rendering cleanly when browser tab is hidden
const handleVisibilityChange = (): void => {
  tabHidden = document.hidden;
  if (tabHidden) {
    globe.pauseAnimation();
  } else {
    lastFrameMs = performance.now();
    globe.resumeAnimation();
  }
};
document.addEventListener('visibilitychange', handleVisibilityChange);

// React to prefers-reduced-motion changes
const handleReducedMotionChange = (ev: MediaQueryListEvent): void => {
  reducedMotion = ev.matches;
  hazardManager.setReducedMotion(reducedMotion);
  nearMeLayer.setReducedMotion(reducedMotion);
  windLayer.setReducedMotion(reducedMotion);
  timeSlider.setReducedMotion(reducedMotion);
  if (reducedMotion) {
    userAutoRotateEnabled = false;
    controls.autoRotate = false;
    sidebar.setAutoRotate(false);
  }
};
reducedMotionQuery.addEventListener('change', handleReducedMotionChange);

// Single throttled raycaster for disaster hover/click + zero-network weather point probe
let hoveredEvent: SerializedEvent | null = null;
let activeProbeHtml: string | null = null;
let lastRaycastMs = 0;
let pointerDown = false;
let pointerDownX = 0;
let pointerDownY = 0;
let pointerX = 0;
let pointerY = 0;
let tooltipRafPending = false;
let lastTooltipSignature: string | null = null;
let cachedTooltipW = 240;
let cachedTooltipH = 112;
const _probeLatLng: [number, number] = [0, 0];

// Track tooltip dimensions via ResizeObserver so flushTooltip never forces synchronous layout reads
const tooltipResizeObserver = new ResizeObserver((entries) => {
  for (const entry of entries) {
    const w = Math.ceil(entry.borderBoxSize?.[0]?.inlineSize ?? entry.contentRect.width);
    const h = Math.ceil(entry.borderBoxSize?.[0]?.blockSize ?? entry.contentRect.height);
    if (w > 0 && h > 0 && (w !== cachedTooltipW || h !== cachedTooltipH)) {
      cachedTooltipW = w;
      cachedTooltipH = h;
      if (!tooltipEl.hidden) {
        scheduleTooltipUpdate();
      }
    }
  }
});
tooltipResizeObserver.observe(tooltipEl);

function hideTooltipImmediately(): void {
  if (!tooltipEl!.hidden) {
    tooltipEl!.hidden = true;
    lastTooltipSignature = null;
  }
}

function flushTooltip(): void {
  tooltipRafPending = false;

  const snap = layoutManager.getState();
  const blockedByOverlay =
    snap.creditsOpen ||
    (snap.mode === 'phone-portrait' && snap.mobileSurface !== null && snap.phoneSnap === 'full');

  if (
    blockedByOverlay ||
    layoutManager.isPointInsideUi(pointerX, pointerY) ||
    (!hoveredEvent && !activeProbeHtml)
  ) {
    hideTooltipImmediately();
    return;
  }

  if (hoveredEvent) {
    const loc = nearMePanel.getLocale();
    const sig = `ev:${loc}:${getEventKey(hoveredEvent)}`;
    if (sig !== lastTooltipSignature) {
      tooltipEl!.innerHTML = formatEventTooltip(hoveredEvent, loc);
      lastTooltipSignature = sig;
    }
  } else if (activeProbeHtml) {
    if (activeProbeHtml !== lastTooltipSignature) {
      tooltipEl!.innerHTML = activeProbeHtml;
      lastTooltipSignature = activeProbeHtml;
    }
  }

  const free = snap.freeRect;
  const pad = 4;
  const tipW = Math.max(120, cachedTooltipW);
  const tipH = Math.max(64, cachedTooltipH);

  // If the unobstructed free area is too small to fit the tooltip cleanly, hide it rather than overlap UI
  if (free.width < tipW + pad * 2 || free.height < tipH + pad * 2) {
    hideTooltipImmediately();
    return;
  }

  // Flip horizontally near the right edge of free space, then clamp strictly inside free space
  let tx = pointerX + 14;
  if (tx + tipW > free.right - pad) {
    tx = pointerX - tipW - 14;
  }
  tx = Math.max(free.left + pad, Math.min(tx, free.right - tipW - pad));

  // Flip vertically near the bottom edge of free space, then clamp strictly inside free space
  let ty = pointerY + 14;
  if (ty + tipH > free.bottom - pad) {
    ty = pointerY - tipH - 14;
  }
  ty = Math.max(free.top + pad, Math.min(ty, free.bottom - tipH - pad));

  tooltipEl!.hidden = false;
  tooltipEl!.style.transform = `translate3d(${Math.round(tx)}px, ${Math.round(ty)}px, 0)`;
}

function scheduleTooltipUpdate(): void {
  if (!tooltipRafPending) {
    tooltipRafPending = true;
    window.requestAnimationFrame(flushTooltip);
  }
}

function setHoverState(event: SerializedEvent | null, probeHtml: string | null): void {
  const prevKey = hoveredEvent ? getEventKey(hoveredEvent) : null;
  const nextKey = event ? getEventKey(event) : null;
  hoveredEvent = event;
  activeProbeHtml = probeHtml;

  if (prevKey !== nextKey) {
    container!.style.cursor = event ? 'pointer' : 'grab';
    if (event) {
      controls.autoRotate = false;
    } else {
      const snap = layoutManager.getState();
      const detailsOpen = snap.rightDockOpen && snap.activeRightTab === 'details';
      if (!detailsOpen) {
        controls.autoRotate = userAutoRotateEnabled && !reducedMotion;
      }
    }
  }
  if (!event && !probeHtml) {
    hideTooltipImmediately();
    return;
  }
  scheduleTooltipUpdate();
}

function samplePointProbeAt(clientX: number, clientY: number): string | null {
  if (!currentSliderState || !primaryTextures.getManifest()) {
    return null;
  }

  const hitGlobe = surfacePicker.pickLatLng(
    clientX,
    clientY,
    window.innerWidth,
    window.innerHeight,
    globe.camera(),
    _probeLatLng,
  );
  if (!hitGlobe) {
    return null;
  }

  const cfg = weatherPanel.getConfig();
  if (cfg.change.enabled) {
    const manifest = primaryTextures.getManifest();
    if (!manifest) return null;
    const ref = resolveReferenceBracket(manifest, currentSliderState, cfg.change.reference);
    if (!ref) return null;

    const changeVar = cfg.change.variable;
    const valNow = primaryTextures.samplePhysicalValue(
      changeVar,
      _probeLatLng[0],
      _probeLatLng[1],
      currentSliderState.frameA,
      currentSliderState.frameB,
      currentSliderState.mix,
    );
    const valRef = primaryTextures.samplePhysicalValue(
      changeVar,
      _probeLatLng[0],
      _probeLatLng[1],
      ref.frameA,
      ref.frameB,
      ref.mix,
    );
    const computed = computeChangeDelta(valNow, valRef);
    if (!computed) return null;

    const spec = DIFF_MAX_ABS_BY_VAR[changeVar];
    const nowLabel = `+${String(Math.max(0, Math.round(currentSliderState.forecastHour))).padStart(2, '0')}h`;
    const windSample =
      cfg.layers.wind.enabled && changeVar !== 'wind'
        ? primaryTextures.sampleAtLatLng(
            _probeLatLng[0],
            _probeLatLng[1],
            currentSliderState.frameA,
            currentSliderState.frameB,
            currentSliderState.mix,
            ['wind'],
          )?.wind
        : undefined;

    const loc = nearMePanel.getLocale();
    return formatPointProbeHtml(
      {
        lat: _probeLatLng[0],
        lng: _probeLatLng[1],
        wind: windSample,
        change: {
          variable: changeVar,
          label: getDiffVarLabel(changeVar, loc),
          nowLabel,
          refLabel: ref.shortLabel,
          valueNow: computed.valueNow,
          valueRef: computed.valueRef,
          delta: computed.delta,
          unit: spec.unit,
        },
      },
      loc,
    );
  }

  if (cfg.diff.enabled) {
    const manifestA = primaryTextures.getManifest();
    const manifestB = diffCompareTextures.getManifest();
    if (!manifestA || !manifestB) return null;
    const brA = findFrameBracketForValidTime(manifestA, currentSliderState.validTimeMs);
    const brB = findFrameBracketForValidTime(manifestB, currentSliderState.validTimeMs);
    if (!brA || !brB) return null;

    const valA = primaryTextures.samplePhysicalValue(
      cfg.diff.variable,
      _probeLatLng[0],
      _probeLatLng[1],
      brA.frameA,
      brA.frameB,
      brA.mix,
    );
    const valB = diffCompareTextures.samplePhysicalValue(
      cfg.diff.variable,
      _probeLatLng[0],
      _probeLatLng[1],
      brB.frameA,
      brB.frameB,
      brB.mix,
    );
    if (valA === null || valB === null) return null;
    const spec = DIFF_MAX_ABS_BY_VAR[cfg.diff.variable];
    const loc = nearMePanel.getLocale();
    return formatPointProbeHtml(
      {
        lat: _probeLatLng[0],
        lng: _probeLatLng[1],
        diff: {
          variable: cfg.diff.variable,
          modelALabel: WEATHER_MODEL_CATALOG[cfg.diff.modelA].shortLabel,
          modelBLabel: WEATHER_MODEL_CATALOG[cfg.diff.modelB].shortLabel,
          valueA: valA,
          valueB: valB,
          delta: valA - valB,
          unit: spec.unit,
        },
      },
      loc,
    );
  }

  const activeVars = weatherPanel.getActiveWeatherVariables();
  if (activeVars.length === 0) {
    return null;
  }

  const probe = primaryTextures.sampleAtLatLng(
    _probeLatLng[0],
    _probeLatLng[1],
    currentSliderState.frameA,
    currentSliderState.frameB,
    currentSliderState.mix,
    activeVars,
  );
  if (!probe) {
    return null;
  }
  return formatPointProbeHtml(probe, nearMePanel.getLocale()) || null;
}

const handlePointerMove = (ev: PointerEvent): void => {
  pointerX = ev.clientX;
  pointerY = ev.clientY;

  if (pointerDown || layoutManager.isPointInsideUi(ev.clientX, ev.clientY)) {
    if (hoveredEvent || activeProbeHtml) {
      setHoverState(null, null);
    }
    return;
  }

  if (hoveredEvent || activeProbeHtml) {
    scheduleTooltipUpdate();
  }

  const now = performance.now();
  if (now - lastRaycastMs < HOVER_RAYCAST_THROTTLE_MS) {
    return;
  }
  lastRaycastMs = now;

  const hitEvent = hazardManager.pickEventAt(
    ev.clientX,
    ev.clientY,
    window.innerWidth,
    window.innerHeight,
    globe.camera(),
  );
  if (hitEvent) {
    setHoverState(hitEvent, null);
    return;
  }

  const probeHtml = samplePointProbeAt(ev.clientX, ev.clientY);
  setHoverState(null, probeHtml);
};

// Immediately dismiss hover/point-probe tooltips when the pointer enters any UI surface or scrim
const handleWindowPointerMove = (ev: PointerEvent): void => {
  if (!hoveredEvent && !activeProbeHtml && tooltipEl.hidden) {
    return;
  }
  const target = ev.target as Element | null;
  if (
    target?.closest('[data-ui-surface], #layout-scrim, #credits-popover') ||
    layoutManager.isPointInsideUi(ev.clientX, ev.clientY)
  ) {
    setHoverState(null, null);
  }
};
window.addEventListener('pointermove', handleWindowPointerMove, { passive: true });

const handlePointerDown = (ev: PointerEvent): void => {
  pointerDown = true;
  pointerDownX = ev.clientX;
  pointerDownY = ev.clientY;
};

const handlePointerUp = (ev: PointerEvent): void => {
  if (!pointerDown) return;
  pointerDown = false;

  const dx = ev.clientX - pointerDownX;
  const dy = ev.clientY - pointerDownY;
  if (dx * dx + dy * dy > CLICK_DRAG_THRESHOLD_PX * CLICK_DRAG_THRESHOLD_PX) {
    return;
  }

  pointerX = ev.clientX;
  pointerY = ev.clientY;

  if (nearMePanel.isPickingOnGlobe()) {
    const picked = surfacePicker.pickLatLng(
      ev.clientX,
      ev.clientY,
      window.innerWidth,
      window.innerHeight,
      globe.camera(),
      _probeLatLng,
    );
    if (picked) {
      nearMePanel.setLocationFromGlobePick(_probeLatLng[0], _probeLatLng[1]);
    }
    return;
  }

  const hit = hazardManager.pickEventAt(
    ev.clientX,
    ev.clientY,
    window.innerWidth,
    window.innerHeight,
    globe.camera(),
  );
  if (hit) {
    setHoverState(null, null);
    selectEvent(hit);
    return;
  }

  const probeHtml = samplePointProbeAt(ev.clientX, ev.clientY);
  setHoverState(null, probeHtml);
};

const handlePointerLeave = (): void => {
  pointerDown = false;
  if (hoveredEvent || activeProbeHtml) {
    setHoverState(null, null);
  }
};

container.addEventListener('pointermove', handlePointerMove, { passive: true });
container.addEventListener('pointerdown', handlePointerDown, { passive: true });
container.addEventListener('pointerup', handlePointerUp, { passive: true });
container.addEventListener('pointerleave', handlePointerLeave, { passive: true });

function selectEvent(event: SerializedEvent): void {
  const [lng, lat] = event.geometry.coordinates;
  const key = getEventKey(event);

  sidebar.setSelectedKey(key);
  hazardManager.setSelectedEvent(event);

  controls.autoRotate = false;
  globe.pointOfView({ lat, lng, altitude: 1.4 }, reducedMotion ? 0 : 850);

  if (event.id?.startsWith('synth-')) {
    activeDetailController?.abort();
    detailPanel.showEvent(event, false);
    layoutManager.openRightTab('details');
    return;
  }

  const detailId = event.id ?? `${event.source}:${event.sourceId}`;
  detailPanel.showEvent(event, true);
  layoutManager.openRightTab('details');

  activeDetailController?.abort();
  activeDetailController = new AbortController();
  const signal = activeDetailController.signal;

  void fetchEventById(detailId, signal)
    .then((fullEvent) => {
      if (!signal.aborted) {
        detailPanel.update(fullEvent);
      }
    })
    .catch((err) => {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      console.error('Failed to load event detail:', err);
      detailPanel.showDetailError(APP_I18N[nearMePanel.getLocale()].detailErrorExtended);
    });
}

async function refreshWeatherManifests(): Promise<void> {
  activeWeatherController?.abort();
  activeWeatherController = new AbortController();
  const signal = activeWeatherController.signal;

  try {
    const modelsRes = await fetchWeatherModels(signal).catch(() => null);
    if (signal.aborted) return;

    if (modelsRes) {
      weatherPanel.setModelsMeta(modelsRes.models);
      const currentMeta = modelsRes.models.find((m) => m.id === activeModelId);
      if (currentMeta && !currentMeta.available) {
        const firstAvail = modelsRes.models.find((m) => m.available);
        if (firstAvail) {
          activeModelId = firstAvail.id;
          weatherPanel.setActiveModel(firstAvail.id);
          return;
        }
      }
    }

    const manifest = await ensureManifestForModel(activeModelId, signal, true);
    if (signal.aborted) return;

    const cfg = weatherPanel.getConfig();
    if (!cfg.diff.enabled) {
      primaryTextures.setManifest(manifest, true);
      weatherPanel.setManifest(manifest);
      timeSlider.setManifest(manifest, currentSliderState?.validTimeMs ?? null);
      syncLegendStrip();
      layoutManager.notifyBarsChanged();
      syncWeatherFrameBindings();
      refreshNearWeatherNow(true);
      scheduleNearBgWeatherLoad();
    } else {
      await handleDiffConfigChange(cfg.diff);
    }
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      return;
    }
    console.error('Failed to fetch weather manifest:', err);
  }
}

async function refreshData(): Promise<void> {
  if (syntheticCount !== null) {
    return;
  }

  activeListController?.abort();
  activeListController = new AbortController();
  const signal = activeListController.signal;

  sidebar.setStatus('loading');

  try {
    const [events, stats] = await Promise.all([
      fetchEvents(activeTimeRange, signal),
      fetchStats(activeTimeRange, signal).catch(() => null),
    ]);

    if (signal.aborted) {
      return;
    }

    sidebar.setStatus('live');
    sidebar.setEvents(events, stats);
    perfOverlay.setModeLabel('Live');
    recomputeNearMe({ checkForNewAlerts: true, startBgWeather: false });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      return;
    }
    const message = err instanceof Error ? err.message : APP_I18N[nearMePanel.getLocale()].apiUnreachable;
    console.error('Failed to refresh global events:', err);
    sidebar.setStatus('error', message);
  }
}

function setSyntheticMode(count: number | null): void {
  syntheticCount = count;
  if (count === null) {
    perfOverlay.setModeLabel('Live');
    perfOverlay.reset();
    void refreshData();
    return;
  }

  activeListController?.abort();
  const synthetic = generateSyntheticEvents(count);
  const stats = computeStatsFromEvents(synthetic);
  sidebar.setStatus('live');
  sidebar.setEvents(synthetic, stats);
  perfOverlay.setModeLabel(`Synthetic ${count.toLocaleString()}`);
  perfOverlay.reset();
  recomputeNearMe({ checkForNewAlerts: false, startBgWeather: false });
}

// Dev benchmark & layout-test API (dev builds only)
if (perfEnabled) {
  const benchApi = {
    setSyntheticCount: (count: number | null) => setSyntheticMode(count),
    setOverlayVisible: (visible: boolean) => perfOverlay.setVisible(visible),
    setLeftDockOpen: (open: boolean) => layoutManager.setLeftDockOpen(open),
    openRightTab: (tab: RightTabId) => layoutManager.openRightTab(tab),
    closeRightDock: () => layoutManager.closeRightDock(),
    setLayersPanelOpen: (open: boolean) => {
      if (open) layoutManager.openRightTab('layers');
      else layoutManager.closeRightDock();
    },
    setModelLabOpen: (open: boolean) => {
      if (open) layoutManager.openRightTab('lab');
      else layoutManager.closeRightDock();
    },
    setNearMeOpen: (open: boolean) => {
      if (open) layoutManager.openRightTab('near');
      else layoutManager.closeRightDock();
    },
    setNearLocation: (loc: UserLocation | null) => nearMePanel.setLocationProgrammatic(loc),
    setNearRadius: (km: RadiusPresetKm) => nearMePanel.setRadiusKm(km),
    setNearLocale: (loc: NearLocale) => nearMePanel.setLocale(loc),
    getNearReport: (): NearbyReport | null => latestNearReport,
    injectRefreshEvents: (extraEvents: SerializedEvent[]) => {
      const merged = [...sidebar.getAllEvents(), ...extraEvents];
      sidebar.setEvents(merged, computeStatsFromEvents(merged));
      recomputeNearMe({ checkForNewAlerts: true, startBgWeather: false });
    },
    setPhoneSnap: (snap: SheetSnap) => layoutManager.setPhoneSnap(snap),
    setCreditsOpen: (open: boolean) => layoutManager.setCreditsOpen(open),
    setLegendStripCollapsed: (collapsed: boolean) => legendStrip.setCollapsed(collapsed),
    getLayoutState: (): LayoutStateSnapshot => layoutManager.getState(),
    setModel: (model: WeatherModelId) => weatherPanel.setActiveModel(model),
    setDiffMode: (
      enabled: boolean,
      modelA: WeatherModelId = 'gfs',
      modelB: WeatherModelId = 'ifs',
      variable: DiffVariable = 'temp',
    ) => weatherPanel.setDiffConfig({ enabled, modelA, modelB, variable }),
    setChangeOverTime: (
      enabled: boolean,
      variable: DiffVariable = 'temp',
      reference: ChangeReferenceMode = 'start',
      opacity = 0.82,
    ) => weatherPanel.setChangeConfig({ enabled, variable, reference, opacity }),
    setContrastMode: (mode: ContrastMode) => weatherPanel.setContrastMode(mode),
    getContrastState: () => ({
      mode: weatherPanel.getConfig().contrastMode,
      ranges: {
        temp: { ...smoothedRanges.temp },
        clouds: { ...smoothedRanges.clouds },
        precip: { ...smoothedRanges.precip },
        pressure: { ...smoothedRanges.pressure },
      },
      targetRanges: {
        temp: { ...targetRanges.temp },
        clouds: { ...targetRanges.clouds },
        precip: { ...targetRanges.precip },
        pressure: { ...targetRanges.pressure },
      },
      diffMaxAbs: smoothedDiffMaxAbs,
      targetDiffMaxAbs,
      changeRefLabel: activeChangeRefLabel ?? null,
    }),
    setWeatherLayer: (variable: WeatherVariable, enabled: boolean, opacity?: number) =>
      weatherPanel.setLayerEnabled(variable, enabled, opacity),
    setDisastersVisible: (visible: boolean) => weatherPanel.setDisastersVisible(visible),
    setTimePosition: (pos: number) => timeSlider.setPosition(pos),
    setTimePlaying: (playing: boolean) => timeSlider.setPlaying(playing),
    resetStats: () => perfOverlay.reset(),
    getMetrics: (): PerfSnapshot => perfOverlay.getSnapshot(),
    flyTo: (lat: number, lng: number, altitude = 1.6) =>
      globe.pointOfView({ lat, lng, altitude }, 0),
    selectEventByType: (type: EventType): boolean => {
      const target = sidebar.getFilteredEvents().find((ev) => ev.type === type);
      if (!target) return false;
      selectEvent(target);
      return true;
    },
    probeAt: (clientX: number, clientY: number): boolean => {
      pointerX = clientX;
      pointerY = clientY;
      if (layoutManager.isPointInsideUi(clientX, clientY)) {
        setHoverState(null, null);
        return false;
      }
      const html = samplePointProbeAt(clientX, clientY);
      setHoverState(null, html);
      flushTooltip();
      return Boolean(html) && !tooltipEl.hidden;
    },
  };
  (window as unknown as Record<string, unknown>).__disasterGlobeBench = benchApi;
}

// Load weather models/manifest and disaster events on startup
void refreshWeatherManifests();

const syntheticParam = urlParams.get('synthetic');
if (perfEnabled && syntheticParam) {
  const parsed = Number(syntheticParam);
  if (Number.isInteger(parsed) && parsed > 0 && parsed <= 5000) {
    setSyntheticMode(parsed);
  } else {
    void refreshData();
  }
} else {
  void refreshData();
}

const handleResize = (): void => {
  applyCappedPixelRatio();
  globe.width(window.innerWidth).height(window.innerHeight);
  applyGlobeCenterOffset(layoutManager.getState());
};
window.addEventListener('resize', handleResize);

const refreshTimer = window.setInterval(() => {
  void refreshData();
  void refreshWeatherManifests();
}, REFRESH_INTERVAL_MS);

window.addEventListener('beforeunload', () => {
  window.clearInterval(refreshTimer);
  window.removeEventListener('resize', handleResize);
  window.removeEventListener('pointermove', handleWindowPointerMove);
  document.removeEventListener('visibilitychange', handleVisibilityChange);
  reducedMotionQuery.removeEventListener('change', handleReducedMotionChange);
  container.removeEventListener('pointermove', handlePointerMove);
  container.removeEventListener('pointerdown', handlePointerDown);
  container.removeEventListener('pointerup', handlePointerUp);
  container.removeEventListener('pointerleave', handlePointerLeave);
  activeListController?.abort();
  activeDetailController?.abort();
  activeWeatherController?.abort();
  activeDiffController?.abort();
  modelLab.abort();
  if (nearBgWeatherTimer !== null) {
    window.clearTimeout(nearBgWeatherTimer);
  }
  nearMePanel.dispose();
  locationWeatherSampler.dispose();
  nearMeLayer.dispose();
  tooltipResizeObserver.disconnect();
  layoutManager.dispose();
  perfOverlay.dispose();
  primaryTextures.dispose();
  diffCompareTextures.dispose();
  weatherOverlay.dispose();
  windLayer.dispose();
  hazardManager.dispose();
  globe._destructor();
});
