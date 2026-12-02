import type {
  EventSeverity,
  EventType,
  VerificationRegion,
  VerificationVariable,
  WeatherModelKind,
  WeatherVariable,
} from '@disaster-globe/shared';
import { detectDefaultLocale, type NearLocale } from './near/i18n';

export type AppLocale = NearLocale;

const LOCALE_STORAGE_KEY = 'disaster-globe:locale';

export function loadInitialLocale(): AppLocale {
  try {
    const saved = window.localStorage.getItem(LOCALE_STORAGE_KEY);
    if (saved === 'en' || saved === 'vi') {
      return saved;
    }
  } catch {
    // Ignore storage access restrictions
  }
  return detectDefaultLocale();
}

export function saveLocalePreference(locale: AppLocale): void {
  try {
    window.localStorage.setItem(LOCALE_STORAGE_KEY, locale);
  } catch {
    // Ignore storage access restrictions
  }
}

export interface AppStrings {
  langToggleShort: string;
  langToggleTitle: string;
  langToggleAria: string;
  // Top bar & docks
  navEvents: string;
  navNear: string;
  navLayers: string;
  navLabFull: string;
  navLabShort: string;
  tabLayers: string;
  tabDetails: string;
  tabLab: string;
  tabNear: string;
  sheetEvents: string;
  sheetInspector: string;
  snapPeek: string;
  snapHalf: string;
  snapFull: string;
  creditsTitle: string;
  creditsGroupWeather: string;
  creditsGroupHazards: string;
  creditsGroupGeo: string;
  // Sidebar
  rotateOn: string;
  rotateOff: string;
  loadingFeeds: string;
  syncing: string;
  refreshInterval: string;
  searchPlaceholder: string;
  rangeActive: string;
  range24h: string;
  range7d: string;
  range30d: string;
  filterAll: string;
  noMatchingEvents: string;
  activeGlobalEvents: (n: number) => string;
  showingFilteredEvents: (shown: number, total: number) => string;
  updatedAt: (timeText: string) => string;
  apiErrorPrefix: string;
  groupOverflow: (shown: number, extra: number) => string;
  typeSingular: Record<EventType, string>;
  typePlural: Record<EventType, string>;
  severityLabel: Record<EventSeverity, string>;
  // Details panel
  detailEmpty: string;
  detailOpenOcean: string;
  detailLoading: string;
  detailNoNarrative: string;
  detailTime: string;
  detailUpdated: string;
  detailLocation: string;
  detailKeyMetrics: string;
  detailSummary: string;
  detailReportedBy: (sources: string) => string;
  detailSevTag: (label: string, level: number) => string;
  metricMagnitude: string;
  metricDepth: string;
  metricMaxWind: string;
  metricCategory: string;
  metricCentralPressure: string;
  metricBurnedArea: string;
  metricIceArea: string;
  metricAffectedArea: string;
  metricAlertLevel: string;
  metricPopExposed: string;
  metricPopEst: (val: string) => string;
  metricStatus: string;
  metricSeverity: string;
  metricReportingAgency: string;
  modelTracksTitle: string;
  modelTracksLead: string;
  modelTracksVortexNote: string;
  modelTracksErrorsVs: (isFinal: boolean) => string;
  modelTracksLostAt: (lh: number) => string;
  timelineTitle: string;
  timelineNoPositions: string;
  timelinePastForecastTitle: string;
  timelineSummaryCounts: (past: number, forecast: number) => string;
  timelineTagForecast: string;
  timelineTagPast: string;
  timelineLabelForecast: string;
  timelineLabelObserved: string;
  // Layers panel & weather
  modelRunUnavailable: string;
  modelKindLabel: Record<WeatherModelKind, string>;
  modelKindChip: Record<WeatherModelKind, string>;
  modelKindLong: Record<WeatherModelKind, string>;
  forecastModel: string;
  changeOverTime: string;
  differenceMode: string;
  contrastTitle: string;
  contrastFixed: string;
  contrastAuto: string;
  contrastHintAuto: string;
  contrastHintFixed: string;
  statusActive: string;
  statusOn: string;
  statusOff: string;
  compareVs: string;
  refStart: string;
  refPrev: string;
  ref24h: string;
  refStartShort: string;
  refPrevShort: string;
  ref24hShort: string;
  loadingRef: string;
  lowerThanRef: string;
  higherThanRef: string;
  modelA: string;
  modelB: string;
  variableLabel: string;
  diffVarTemp: string;
  diffVarWind: string;
  diffVarPressure: string;
  opacityLabel: string;
  hazardsSectionTitle: string;
  disasterEventsLabel: string;
  officialTrack: string;
  weatherLayersTitle: string;
  pausedChangeMode: string;
  pausedDiffMode: string;
  noRunLoaded: string;
  layerNames: Record<WeatherVariable, string>;
  // Legend strip & time slider
  legendsOpen: string;
  legendsClosed: (count: number) => string;
  stripShortLabel: Record<WeatherVariable, string>;
  gfsMlStripNote: string;
  playLabel: string;
  pauseLabel: string;
  loadingText: string;
  staleBadge: string;
  // Point probe tooltip & event tooltip
  probeWind: string;
  probeTemp: string;
  probeClouds: string;
  probePrecip: string;
  probeMslp: string;
  probeRef: string;
  probeChange: string;
  tooltipClickInspect: string;
  unknownTime: string;
  unknown: string;
  relSecAgo: (n: number) => string;
  relMinAgo: (n: number) => string;
  relHourAgo: (h: number, m: number) => string;
  relDayAgo: (n: number) => string;
  timebarChangeNote: (model: string, varLabel: string, nowLabel: string, refLabel: string) => string;
  timebarChangeVsNote: (model: string, varLabel: string, refLabel: string) => string;
  timebarDiffNote: (modelA: string, modelB: string, varLabel: string) => string;
  detailErrorExtended: string;
  apiUnreachable: string;
  nearSevShort: (lvl: number) => string;
  // Model Lab
  labSubtitle: string;
  labVariable: string;
  labRegion: string;
  labTruth: string;
  labSubRegion: string;
  labDomain: string;
  labPersistence: string;
  labLoading: string;
  labLoadError: string;
  labRegions: Record<VerificationRegion, string>;
  labVariables: Record<VerificationVariable, string>;
  labFieldTruthSource: string;
  labSampleSize: string;
  labFieldPeriod: string;
  labCycloneTrackTruth: string;
  labNoScoredPeriod: string;
  labRunsStorms: (runs: number, storms: number) => string;
  labSmallSampleHeading: string;
  labSmallSampleRuns: (n: number) => string;
  labSmallSampleStorms: (n: number) => string;
  labSmallSampleTail: string;
  labOwnAnalysisDefault: string;
  labPrecipExcluded: string;
  labNoLeadData: string;
  labRmseTitleEra5: (v: string, r: string) => string;
  labRmseTitleObs: (v: string, r: string) => string;
  labSkillTitleEra5: string;
  labSkillTitleObs: string;
  labCycloneChartTitle: string;
  labCycloneEmptyTracked: (n: number) => string;
  labCycloneEmptyNone: string;
  // Training Report & Drift Monitor additions
  trTrainLegend: string;
  trValLegend: string;
  trRmseByLead: (unit: string) => string;
  trRefCell: string;
  trSamplesWord: string;
  trTopFeatures: (n: number) => string;
  trValShort: string;
  trTestShort: string;
  trDaysSuffix: string;
  trPeakShort: string;
  trNoLearningCurve: (subTitle: string) => string;
  trLgbCurveTitle: (unit: string) => string;
  trCnnCurveTitle: (unit: string) => string;
  trStormExceeds1Pct: string;
  trStormAllWind: (uR: string, gR: string, cost: string, uM: string, gM: string, uB: string, gB: string) => string;
  trStormTop5Wind: (thresh: string, uB: string, gB: string, uR: string, gR: string, rawR: string) => string;
  trStormCase: (date: string, lh: number, lat: number, lon: number, raw: string, ung: string, grd: string, era: string) => string;
  trEra5ConsistencyVi: string;
  trGfsDriftVi: string[];
  trGateRationalePassVi: (modelLabel: string) => string;
  trGateRationaleFailVi: string;
  trModelLabels: Record<string, string>;
  trTruthLevelProvisional: string;
  trTruthLevelFinal: string;
  driftMarginLabel: string;
  driftTempShort: string;
  driftWindShort: string;
  driftMarginDescVi: string;
  driftResolutionNoteVi: string;
  // Station Check additions
  stStationsCardLabel: string;
  stStationsCardVal: (shown: number, tBox: number, tVn: number, wBox: number, wVn: number) => string;
  stTestCardLabel: string;
  stTestCardVal: (start: string, end: string, days: number, pairs: number) => string;
  stDomainShortVn: string;
  stDomainShortBox: string;
  stCoastalTag: string;
  stInlandTag: string;
  stElevMeta: (elevM: number, gridM: number) => string;
  stScatterEmpty: (modelName: string) => string;
  stPairedHeading: string;
  stPairedNote: string;
  stPairedColDomain: string;
  stPairedColVsIfs: string;
  stPairedColVsAifs: string;
  stPairedDomainVn: (nSt: number, isWind: boolean) => string;
  stPairedDomainBox: (nSt: number) => string;
  stOpRunsLine: (runs: number, cycles: string, start: string, end: string) => string;
  stOpPolicyNote: string;
  stOpBucketCol: (dom: string) => string;
  stOpBeforeCol: string;
  stOpAfterCol: string;
  stOpDeltaCol: string;
  stOpBuckets: Record<string, string>;
  stExpNote: string;
  stExpSplitCol: string;
  stExpSplits: Record<string, string>;
  stNoteStationBiasLabel: string;
  stNoteStationBiasBody: string;
  stNoteIfsAifsLabel: string;
  stNoteIfsAifsBody: string;
  stNoteLocalTimeLabel: string;
  stNoteLocalTimeBody: string;
  stNoteRepLabel: string;
  stNoteRepBody: string;
  stNoteVnSampleLabel: string;
  stNoteVnSampleBody: (tVn: number, wVn: number) => string;
  stNoteWindHazardLabel: string;
  stNoteWindHazardBody: string;
  stNoteEra5Label: string;
  stNoteSourceLabel: string;
  stNoteSourceBody: string;
}

export const APP_I18N: Record<AppLocale, AppStrings> = {
  en: {
    langToggleShort: 'EN',
    langToggleTitle: 'Switch language (English / Tiếng Việt)',
    langToggleAria: 'Language: English. Click to switch to Vietnamese',
    navEvents: 'Events',
    navNear: 'Near me',
    navLayers: 'Layers',
    navLabFull: 'Model Lab',
    navLabShort: 'Lab',
    tabLayers: 'Layers',
    tabDetails: 'Details',
    tabLab: 'Lab',
    tabNear: 'Near me',
    sheetEvents: 'Events',
    sheetInspector: 'Inspector',
    snapPeek: 'Peek',
    snapHalf: 'Half',
    snapFull: 'Full',
    creditsTitle: 'Data Sources & Attribution',
    creditsGroupWeather: 'Weather Forecasts & Reanalysis Reference:',
    creditsGroupHazards: 'Global Hazards & Cyclone Best Tracks:',
    creditsGroupGeo: 'Offline City Search & Globe Basemap:',
    rotateOn: 'Rotate: On',
    rotateOff: 'Rotate: Off',
    loadingFeeds: 'Loading global hazard feeds…',
    syncing: 'Syncing…',
    refreshInterval: 'Refresh 5m',
    searchPlaceholder: 'Search title, country, or type…',
    rangeActive: 'Active',
    range24h: '24h',
    range7d: '7d',
    range30d: '30d',
    filterAll: 'All',
    noMatchingEvents: 'No active events match your current filters.',
    activeGlobalEvents: (n) => `${n.toLocaleString()} active global events`,
    showingFilteredEvents: (shown, total) =>
      `Showing ${shown.toLocaleString()} of ${total.toLocaleString()} active events`,
    updatedAt: (t) => `Updated ${t}`,
    apiErrorPrefix: 'API error',
    groupOverflow: (shown, extra) =>
      `Showing top ${shown} by severity (+${extra.toLocaleString()} more — search to narrow)`,
    typeSingular: {
      earthquake: 'Earthquake',
      wildfire: 'Wildfire',
      volcano: 'Volcano',
      cyclone: 'Tropical Cyclone',
      flood: 'Flood',
      severe_storm: 'Severe Storm',
      drought: 'Drought',
      dust_haze: 'Dust & Haze',
      landslide: 'Landslide',
      sea_lake_ice: 'Sea & Lake Ice',
      tsunami: 'Tsunami',
      other: 'Other Hazard',
    },
    typePlural: {
      earthquake: 'Earthquakes',
      wildfire: 'Wildfires',
      volcano: 'Volcanoes',
      cyclone: 'Tropical Cyclones',
      flood: 'Floods',
      severe_storm: 'Severe Storms',
      drought: 'Droughts',
      dust_haze: 'Dust & Haze',
      landslide: 'Landslides',
      sea_lake_ice: 'Sea & Lake Ice',
      tsunami: 'Tsunamis',
      other: 'Other Hazards',
    },
    severityLabel: {
      0: 'Minor',
      1: 'Light',
      2: 'Strong',
      3: 'Major',
    },
    detailEmpty:
      'Select any hazard marker on the globe or in the Events list to inspect full details, metrics, and cyclone forecast tracks.',
    detailOpenOcean: 'Open Ocean / Unspecified',
    detailLoading: 'Loading full report…',
    detailNoNarrative: 'No additional narrative provided for this event.',
    detailTime: 'Time',
    detailUpdated: 'Updated',
    detailLocation: 'Location',
    detailKeyMetrics: 'Key Metrics',
    detailSummary: 'Summary',
    detailReportedBy: (s) => `Reported by ${s}`,
    detailSevTag: (lbl, lvl) => `${lbl} · Sev ${lvl}`,
    metricMagnitude: 'Magnitude',
    metricDepth: 'Depth',
    metricMaxWind: 'Max Wind',
    metricCategory: 'Category',
    metricCentralPressure: 'Central Pressure',
    metricBurnedArea: 'Burned / Active Area',
    metricIceArea: 'Ice Area',
    metricAffectedArea: 'Affected Area',
    metricAlertLevel: 'Alert Level',
    metricPopExposed: 'Population Exposed',
    metricPopEst: (v) => `${v} est.`,
    metricStatus: 'Status',
    metricSeverity: 'Severity',
    metricReportingAgency: 'Reporting Agency',
    modelTracksTitle: 'Model Forecast Tracks',
    modelTracksLead: 'Lead',
    modelTracksVortexNote: '0.25° MSLP vortex tracker',
    modelTracksErrorsVs: (isFinal) =>
      `Errors vs ${isFinal ? 'IBTrACS (final)' : 'GDACS (provisional)'}`,
    modelTracksLostAt: (lh) => ` · lost +${lh}h`,
    timelineTitle: 'Track Timeline',
    timelineNoPositions: 'No past or forecast track positions provided for this cyclone yet.',
    timelinePastForecastTitle: 'Past & Official Forecast',
    timelineSummaryCounts: (p, f) => `${p} past · ${f} forecast`,
    timelineTagForecast: 'Forecast',
    timelineTagPast: 'Past',
    timelineLabelForecast: 'Forecast',
    timelineLabelObserved: 'Observed',
    modelRunUnavailable: 'Model run: Unavailable',
    modelKindLabel: {
      physics: 'Physics',
      ml: 'ML',
      hybrid: 'Physics + ML correction',
    },
    modelKindChip: {
      physics: 'Phys',
      ml: 'ML',
      hybrid: 'Phys+ML',
    },
    modelKindLong: {
      physics: 'Physics-based',
      ml: 'Machine-learning',
      hybrid: 'Physics + ML correction',
    },
    forecastModel: 'Forecast Model',
    changeOverTime: 'Change Over Time',
    differenceMode: 'Difference Mode',
    contrastTitle: 'Scalar Contrast',
    contrastFixed: 'Fixed',
    contrastAuto: 'Auto (2–98%)',
    contrastHintAuto: 'Stretched to 2nd–98th percentile of current frame (smoothed)',
    contrastHintFixed: 'Fixed meteorological scale',
    statusActive: 'Active',
    statusOn: 'On',
    statusOff: 'Off',
    compareVs: 'Show change vs',
    refStart: '+00h (start)',
    refPrev: 'Prev frame',
    ref24h: '24h earlier',
    refStartShort: 'vs +00h',
    refPrevShort: 'vs prev',
    ref24hShort: 'vs −24h',
    loadingRef: 'Loading reference…',
    lowerThanRef: 'Lower than ref',
    higherThanRef: 'Higher than ref',
    modelA: 'Model A',
    modelB: 'Model B',
    variableLabel: 'Variable',
    diffVarTemp: 'Temperature (°C)',
    diffVarWind: 'Wind Speed (m/s)',
    diffVarPressure: 'Pressure (hPa)',
    opacityLabel: 'Opacity',
    hazardsSectionTitle: 'Hazards & Cyclone Tracks',
    disasterEventsLabel: 'Disaster Events',
    officialTrack: 'Official',
    weatherLayersTitle: 'Weather Layers',
    pausedChangeMode: '(Paused in Change Mode)',
    pausedDiffMode: '(Paused in Diff Mode)',
    noRunLoaded: '(No run loaded)',
    layerNames: {
      wind: 'Wind Particles',
      temp: 'Temperature',
      clouds: 'Cloud Cover',
      precip: 'Precipitation',
      pressure: 'Pressure (MSLP)',
    },
    legendsOpen: 'Legends ▾',
    legendsClosed: (n) => `Legends (${n}) ▴`,
    stripShortLabel: {
      wind: 'Wind',
      temp: 'Temp',
      clouds: 'Clouds',
      precip: 'Precip',
      pressure: 'MSLP',
    },
    gfsMlStripNote: 'SE Asia Temp & Wind only',
    playLabel: 'Play',
    pauseLabel: 'Pause',
    loadingText: 'Loading…',
    staleBadge: 'Stale (>12h)',
    probeWind: 'Wind (10m)',
    probeTemp: 'Temp (2m)',
    probeClouds: 'Cloud Cover',
    probePrecip: 'Precipitation',
    probeMslp: 'MSLP',
    probeRef: 'Ref',
    probeChange: 'Change',
    tooltipClickInspect: 'Click to inspect details',
    unknownTime: 'Unknown time',
    unknown: 'Unknown',
    relSecAgo: (n) => `${n}s ago`,
    relMinAgo: (n) => `${n}m ago`,
    relHourAgo: (h, m) => (m > 0 ? `${h}h ${m}m ago` : `${h}h ago`),
    relDayAgo: (n) => `${n}d ago`,
    timebarChangeNote: (m, v, now, ref) => `Change (${m}): ${v} · ${now} − ${ref}`,
    timebarChangeVsNote: (m, v, ref) => `Change (${m}): ${v} vs ${ref}`,
    timebarDiffNote: (a, b, v) => `Diff: ${a} − ${b} · ${v}`,
    detailErrorExtended: 'Unable to load extended description for this event.',
    apiUnreachable: 'Unable to reach API',
    nearSevShort: (lvl) => `Sev ${lvl}/3`,
    labSubtitle:
      'NOAA GFS (physics) vs ECMWF IFS (physics) vs ECMWF AIFS (ML) · 1° cosine-latitude weighted verification',
    labVariable: 'Variable',
    labRegion: 'Region',
    labTruth: 'Truth',
    labSubRegion: 'Sub-region',
    labDomain: 'Domain',
    labPersistence: 'Persistence',
    labLoading: 'Loading verification statistics…',
    labLoadError: 'Unable to load verification data.',
    labRegions: {
      global: 'Global',
      tropics: 'Tropics (30°S–30°N)',
      se_asia: 'SE Asia (5–25°N, 100–115°E)',
    },
    labVariables: {
      temp: '2m Temperature (K)',
      wind: '10m Wind Speed (m/s)',
      pressure: 'MSLP (hPa)',
    },
    labFieldTruthSource: 'Field Truth Source',
    labSampleSize: 'Sample Size (n)',
    labFieldPeriod: 'Field Period',
    labCycloneTrackTruth: 'Cyclone Track Truth',
    labNoScoredPeriod: 'No scored period yet',
    labRunsStorms: (r, s) =>
      `${r} run${r === 1 ? '' : 's'} · ${s} storm${s === 1 ? '' : 's'}`,
    labSmallSampleHeading: 'Small sample notice:',
    labSmallSampleRuns: (n) =>
      `Forecast skill sample is small (n = ${n} ${n === 1 ? 'run' : 'runs'}; < 10 runs)`,
    labSmallSampleStorms: (n) =>
      `Cyclone sample is small (n = ${n} ${n === 1 ? 'storm' : 'storms'}; < 5 storms)`,
    labSmallSampleTail: 'Scores stabilize as daily 6-hourly archive cycles accumulate (45-day rolling archive).',
    labOwnAnalysisDefault: "Note: scoring a model against its own center's analysis favors that model.",
    labPrecipExcluded: 'Precipitation is excluded (no suitable real-time truth in scope).',
    labNoLeadData: 'No verified lead times yet for this region/variable.',
    labRmseTitleEra5: (v, r) => `Closeness to ERA5 (RMSE) — ${v} (${r})`,
    labRmseTitleObs: (v, r) => `Area-Weighted RMSE — ${v} (${r})`,
    labSkillTitleEra5: 'Skill Score vs Persistence (Closeness to ERA5)',
    labSkillTitleObs: 'RMSE Skill Score vs Persistence (Higher is Better)',
    labCycloneChartTitle: 'Mean Cyclone Track Error vs Lead Time',
    labCycloneEmptyTracked: (n) =>
      `${n} active storm${n === 1 ? '' : 's'} tracked — awaiting observed best-track positions at forecast valid times.`,
    labCycloneEmptyNone:
      'No verified cyclone track errors recorded yet. Tracks score automatically as active storms move and observed positions arrive (GDACS provisional / IBTrACS final).',
    trTrainLegend: 'Train',
    trValLegend: 'Val',
    trRmseByLead: (u) => `RMSE by Lead (${u})`,
    trRefCell: 'ref',
    trSamplesWord: 'samples',
    trTopFeatures: (n) => `Top ${n}`,
    trValShort: 'Val',
    trTestShort: 'Test',
    trDaysSuffix: 'd',
    trPeakShort: 'Peak',
    trNoLearningCurve: (sub) => `No learning curve logged for ${sub}.`,
    trLgbCurveTitle: (u) => `LightGBM Residual RMSE (${u})`,
    trCnnCurveTitle: (u) => `U-Net CNN Epoch RMSE (${u})`,
    trStormExceeds1Pct: ' (> 1% overall RMSE vs ERA5)',
    trStormAllWind: (uR, gR, cost, uM, gM, uB, gB) =>
      `All wind (vs ERA5): Unguarded RMSE ${uR} → Guarded ${gR} m/s (${cost}; MAE ${uM} → ${gM} m/s; Bias ${uB} → ${gB}). Temperature unchanged.`,
    trStormTop5Wind: (th, uB, gB, uR, gR, rawR) =>
      `Top 5% wind (≥ ${th} m/s): Bias ${uB} → ${gB} m/s; RMSE ${uR} → ${gR} m/s (Raw GFS ${rawR}).`,
    trStormCase: (d, lh, lat, lon, raw, ung, grd, era) =>
      `Storm case (${d} +${lh}h @ ${lat}°N, ${lon}°E): Raw GFS peak ${raw} m/s · Unguarded CNN damped to ${ung} m/s · Guarded GFS-ML preserves ${grd} m/s (ERA5 peak ${era} m/s).`,
    trEra5ConsistencyVi: '',
    trGfsDriftVi: [],
    trGateRationalePassVi: () => '',
    trGateRationaleFailVi: '',
    trModelLabels: {
      raw_gfs: 'Raw GFS',
      clim_bias: 'Clim Bias',
      lightgbm: 'LightGBM',
      cnn: 'U-Net CNN (Raw)',
      cnn_guarded: 'GFS-ML (Guarded)',
      ifs: 'ECMWF IFS',
      aifs: 'ECMWF AIFS',
    },
    trTruthLevelProvisional: 'provisional',
    trTruthLevelFinal: 'final',
    driftMarginLabel: 'Margin',
    driftTempShort: 'Temp',
    driftWindShort: 'Wind',
    driftMarginDescVi: '',
    driftResolutionNoteVi: '',
    stStationsCardLabel: 'Stations (Domain / Total)',
    stStationsCardVal: (shown, tBox, tVn, wBox, wVn) =>
      `${shown} shown · T2m ${tBox} (VN ${tVn}) · Wind ${wBox} (VN ${wVn})`,
    stTestCardLabel: 'Test Period & Sample',
    stTestCardVal: (s, e, d, p) => `${s} → ${e} (${d}d · ${p.toLocaleString()} pairs)`,
    stDomainShortVn: 'Vietnam',
    stDomainShortBox: 'Box',
    stCoastalTag: 'Coastal/Island',
    stInlandTag: 'Inland',
    stElevMeta: (elev, grid) => `Elev ${elev} m (grid ${grid} m)`,
    stScatterEmpty: (m) => `No paired scatter points available for ${m} at this station.`,
    stPairedHeading: 'Paired Block-Bootstrap CIs: GFS-ML vs ECMWF IFS & AIFS (95% CI)',
    stPairedNote:
      'RMSE(GFS-ML) − RMSE(Reference), 2,000 day-level resamples at 00Z/12Z valid times. These CIs report paired station RMSE differences only and do not rank GFS-ML ahead of IFS or AIFS.',
    stPairedColDomain: 'Domain',
    stPairedColVsIfs: 'GFS-ML − IFS (95% CI)',
    stPairedColVsAifs: 'GFS-ML − AIFS (95% CI)',
    stPairedDomainVn: (nSt, isWind) =>
      isWind ? `Vietnam (${nSt} airports)` : `Vietnam (${nSt} stations)`,
    stPairedDomainBox: (nSt) => `SE Asia Box (${nSt} stations)`,
    stOpRunsLine: (runs, cyc, s, e) => `${runs} archived runs (${cyc}; valid ${s} → ${e})`,
    stOpPolicyNote:
      'Around 06Z/18Z (13:00/01:00 ICT), the GFS-ML correction is switched off by design (smooth cos²(π·hour/12) diurnal weight = 0, returning unmodified raw GFS); full correction applies only at validated 00Z/12Z hours (07:00/19:00 ICT).',
    stOpBucketCol: (dom) => `Bucket (${dom})`,
    stOpBeforeCol: 'GFS-ML Before',
    stOpAfterCol: 'GFS-ML After',
    stOpDeltaCol: 'Δ vs GFS (95% CI)',
    stOpBuckets: {
      trained_exact_00z: 'Trained 00Z leads (00Z/12Z valid)',
      unseen_cycle_or_lead_00z12z: 'Unseen 12Z cycle / 36h lead (00Z/12Z valid)',
      unseen_valid_06z: 'Unseen 06Z valid (13:00 ICT · switched off by design)',
      unseen_valid_18z: 'Unseen 18Z valid (01:00 ICT · switched off by design)',
    },
    stExpNote:
      'Experimental station-trained LightGBM trained on 80% of stations (2022–2024) with 20% spatial holdout to test unseen-station generalization. Not integrated into the live pipeline.',
    stExpSplitCol: 'Split',
    stExpSplits: {
      seen_stations_box: 'Seen stations (Box, 80%)',
      unseen_holdout_box: 'Unseen holdout stations (Box, 20%)',
      unseen_holdout_vietnam: 'Unseen holdout stations (Vietnam)',
    },
    stNoteStationBiasLabel: 'Per-station bias baseline beat GFS-ML:',
    stNoteStationBiasBody:
      'A simple per-station bias subtraction (Station-Cal GFS, 2022–24 mean error) beat GFS-ML at stations on both T2m and wind because GFS-ML is trained against 0.5° ERA5 targets and inherits systematic ERA5-vs-station target offsets.',
    stNoteIfsAifsLabel: 'IFS & AIFS comparisons:',
    stNoteIfsAifsBody:
      'GFS-ML is described as "closer to station observations than raw GFS" only where the pre-registered decision rule passed. GFS-ML is not claimed to outperform ECMWF IFS or AIFS: across the full SE Asia box its paired CIs vs IFS include zero on both T2m and wind, it trails IFS on Vietnam\'s 7 wind airports, and it trails AIFS on both variables.',
    stNoteLocalTimeLabel: 'Local time & 06Z/18Z switch-off:',
    stNoteLocalTimeBody:
      'Test valid times are 00Z and 12Z (07:00 and 19:00 ICT in Vietnam), so daily maximum and minimum temperatures are not covered. Around 06Z/18Z (13:00/01:00 ICT), the GFS-ML correction is switched off by design (returning unmodified raw GFS).',
    stNoteRepLabel: 'Representativeness & elevation:',
    stNoteRepBody:
      'Point station observations are compared against bilinearly interpolated 0.5° grids with a 6.5 K/km elevation lapse-rate adjustment from ERA5 model terrain to station elevation.',
    stNoteVnSampleLabel: 'Vietnam wind rests on 7 airports:',
    stNoteVnSampleBody: (tVn, wVn) =>
      `Vietnam has ${tVn} usable stations for 2m temperature (≥15), while Vietnam 10m wind rests on only ${wVn} ICAO airport stations (<15, because Vietnam WMO SYNOP wind stopped populating in GHCNh after March 2026); the whole SE Asia box is the main sample for wind.`,
    stNoteWindHazardLabel: 'Do not use GFS-ML wind for storm hazard communication:',
    stNoteWindHazardBody:
      'Station-like wind (sheltered surface anemometers) is systematically lower than open-exposure wind, and GFS-ML targets smoothed 0.5° ERA5 wind; accordingly, GFS-ML wind must not be used for storm hazard communication.',
    stNoteEra5Label: 'ERA5 is not independent of observations:',
    stNoteSourceLabel: 'Source:',
    stNoteSourceBody:
      'NOAA NCEI Global Historical Climatology Network hourly (GHCNh) via AWS Open Data (WMO Resolution 40 applies to select international records; only aggregated metrics are served).',
  },

  vi: {
    langToggleShort: 'VI',
    langToggleTitle: 'Đổi ngôn ngữ (Tiếng Việt / English)',
    langToggleAria: 'Ngôn ngữ: Tiếng Việt. Nhấn để chuyển sang tiếng Anh',
    navEvents: 'Sự kiện',
    navNear: 'Gần tôi',
    navLayers: 'Lớp',
    navLabFull: 'Phòng ML',
    navLabShort: 'ML',
    tabLayers: 'Lớp',
    tabDetails: 'Chi tiết',
    tabLab: 'ML',
    tabNear: 'Gần tôi',
    sheetEvents: 'Sự kiện',
    sheetInspector: 'Bảng điều khiển',
    snapPeek: 'Hé mở',
    snapHalf: 'Nửa',
    snapFull: 'Đầy',
    creditsTitle: 'Nguồn dữ liệu & Bản quyền',
    creditsGroupWeather: 'Dự báo Thời tiết & Tái phân tích tham khảo:',
    creditsGroupHazards: 'Thiên tai Toàn cầu & Quỹ đạo Bão chuẩn:',
    creditsGroupGeo: 'Tìm thành phố ngoại tuyến & Bản đồ nền:',
    rotateOn: 'Xoay: Bật',
    rotateOff: 'Xoay: Tắt',
    loadingFeeds: 'Đang tải nguồn dữ liệu thiên tai toàn cầu…',
    syncing: 'Đang đồng bộ…',
    refreshInterval: 'Làm mới 5p',
    searchPlaceholder: 'Tìm tiêu đề, quốc gia hoặc loại…',
    rangeActive: 'Hiện tại',
    range24h: '24g',
    range7d: '7ng',
    range30d: '30ng',
    filterAll: 'Tất cả',
    noMatchingEvents: 'Không có sự kiện nào khớp với bộ lọc hiện tại.',
    activeGlobalEvents: (n) => `${n.toLocaleString()} sự kiện toàn cầu đang hoạt động`,
    showingFilteredEvents: (shown, total) =>
      `Đang hiện ${shown.toLocaleString()} / ${total.toLocaleString()} sự kiện`,
    updatedAt: (t) => `Cập nhật ${t}`,
    apiErrorPrefix: 'Lỗi API',
    groupOverflow: (shown, extra) =>
      `Hiện ${shown} sự kiện nghiêm trọng nhất (+${extra.toLocaleString()} nữa — hãy tìm kiếm để thu hẹp)`,
    typeSingular: {
      earthquake: 'Động đất',
      wildfire: 'Cháy rừng',
      volcano: 'Núi lửa',
      cyclone: 'Bão nhiệt đới',
      flood: 'Lũ lụt',
      severe_storm: 'Giông bão mạnh',
      drought: 'Hạn hán',
      dust_haze: 'Bụi & Mù',
      landslide: 'Sạt lở đất',
      sea_lake_ice: 'Băng biển & Hồ',
      tsunami: 'Sóng thần',
      other: 'Thiên tai khác',
    },
    typePlural: {
      earthquake: 'Động đất',
      wildfire: 'Cháy rừng',
      volcano: 'Núi lửa',
      cyclone: 'Bão nhiệt đới',
      flood: 'Lũ lụt',
      severe_storm: 'Giông bão mạnh',
      drought: 'Hạn hán',
      dust_haze: 'Bụi & Mù',
      landslide: 'Sạt lở đất',
      sea_lake_ice: 'Băng biển & Hồ',
      tsunami: 'Sóng thần',
      other: 'Thiên tai khác',
    },
    severityLabel: {
      0: 'Nhẹ',
      1: 'Trung bình',
      2: 'Mạnh',
      3: 'Rất mạnh',
    },
    detailEmpty:
      'Chọn bất kỳ điểm thiên tai nào trên địa cầu hoặc trong danh sách Sự kiện để xem chi tiết, chỉ số và quỹ đạo dự báo bão.',
    detailOpenOcean: 'Ngoài khơi / Chưa rõ vị trí',
    detailLoading: 'Đang tải báo cáo chi tiết…',
    detailNoNarrative: 'Chưa có mô tả chi tiết bổ sung cho sự kiện này.',
    detailTime: 'Thời điểm',
    detailUpdated: 'Cập nhật',
    detailLocation: 'Vị trí',
    detailKeyMetrics: 'Chỉ số chính',
    detailSummary: 'Tóm tắt',
    detailReportedBy: (s) => `Nguồn báo cáo: ${s}`,
    detailSevTag: (lbl, lvl) => `${lbl} · Mức ${lvl}`,
    metricMagnitude: 'Độ lớn',
    metricDepth: 'Độ sâu',
    metricMaxWind: 'Gió cực đại',
    metricCategory: 'Cấp bão',
    metricCentralPressure: 'Áp suất tâm bão',
    metricBurnedArea: 'Diện tích cháy',
    metricIceArea: 'Diện tích băng',
    metricAffectedArea: 'Vùng ảnh hưởng',
    metricAlertLevel: 'Mức cảnh báo',
    metricPopExposed: 'Dân số ảnh hưởng',
    metricPopEst: (v) => `ước tính ${v}`,
    metricStatus: 'Trạng thái',
    metricSeverity: 'Mức độ',
    metricReportingAgency: 'Cơ quan báo cáo',
    modelTracksTitle: 'Quỹ đạo dự báo theo mô hình',
    modelTracksLead: 'Hạn',
    modelTracksVortexNote: 'Theo dõi tâm áp suất MSLP 0,25°',
    modelTracksErrorsVs: (isFinal) =>
      `Sai số so với ${isFinal ? 'IBTrACS (chính thức)' : 'GDACS (tạm tính)'}`,
    modelTracksLostAt: (lh) => ` · mất dấu +${lh}h`,
    timelineTitle: 'Tiến trình quỹ đạo',
    timelineNoPositions: 'Chưa có dữ liệu vị trí quá khứ hoặc dự báo cho cơn bão này.',
    timelinePastForecastTitle: 'Quá khứ & Dự báo chính thức',
    timelineSummaryCounts: (p, f) => `${p} đã qua · ${f} dự báo`,
    timelineTagForecast: 'Dự báo',
    timelineTagPast: 'Đã qua',
    timelineLabelForecast: 'Dự báo',
    timelineLabelObserved: 'Quan trắc',
    modelRunUnavailable: 'Phiên mô hình: Chưa có',
    modelKindLabel: {
      physics: 'Vật lý',
      ml: 'ML',
      hybrid: 'Vật lý + Hiệu chỉnh ML',
    },
    modelKindChip: {
      physics: 'Vật lý',
      ml: 'ML',
      hybrid: 'VL+ML',
    },
    modelKindLong: {
      physics: 'Mô hình vật lý',
      ml: 'Mô hình học máy',
      hybrid: 'Vật lý + Hiệu chỉnh ML',
    },
    forecastModel: 'Mô hình dự báo',
    changeOverTime: 'Biến đổi theo thời gian',
    differenceMode: 'Chế độ so sánh 2 mô hình',
    contrastTitle: 'Tương phản màu lớp vô hướng',
    contrastFixed: 'Cố định',
    contrastAuto: 'Tự động (2–98%)',
    contrastHintAuto: 'Co giãn theo phân vị 2–98% của khung hiện tại (làm mượt)',
    contrastHintFixed: 'Thang màu khí tượng cố định',
    statusActive: 'Đang bật',
    statusOn: 'Bật',
    statusOff: 'Tắt',
    compareVs: 'So sánh thay đổi với',
    refStart: '+00h (khởi đầu)',
    refPrev: 'Khung trước',
    ref24h: '24 giờ trước',
    refStartShort: 'so +00h',
    refPrevShort: 'so trước',
    ref24hShort: 'so −24h',
    loadingRef: 'Đang tải mốc so sánh…',
    lowerThanRef: 'Thấp hơn mốc',
    higherThanRef: 'Cao hơn mốc',
    modelA: 'Mô hình A',
    modelB: 'Mô hình B',
    variableLabel: 'Biến số',
    diffVarTemp: 'Nhiệt độ (°C)',
    diffVarWind: 'Tốc độ gió (m/s)',
    diffVarPressure: 'Áp suất (hPa)',
    opacityLabel: 'Độ mờ',
    hazardsSectionTitle: 'Thiên tai & Quỹ đạo bão',
    disasterEventsLabel: 'Điểm thiên tai',
    officialTrack: 'Chính thức',
    weatherLayersTitle: 'Các lớp thời tiết',
    pausedChangeMode: '(Tạm dừng ở chế độ Biến đổi)',
    pausedDiffMode: '(Tạm dừng ở chế độ So sánh)',
    noRunLoaded: '(Chưa có dữ liệu chạy)',
    layerNames: {
      wind: 'Hạt dòng gió',
      temp: 'Nhiệt độ 2m',
      clouds: 'Độ che phủ mây',
      precip: 'Lượng mưa',
      pressure: 'Áp suất (MSLP)',
    },
    legendsOpen: 'Chú giải ▾',
    legendsClosed: (n) => `Chú giải (${n}) ▴`,
    stripShortLabel: {
      wind: 'Gió',
      temp: 'Nhiệt độ',
      clouds: 'Mây',
      precip: 'Mưa',
      pressure: 'Áp suất',
    },
    gfsMlStripNote: 'Chỉ Nhiệt & Gió ĐNA',
    playLabel: 'Phát',
    pauseLabel: 'Dừng',
    loadingText: 'Đang tải…',
    staleBadge: 'Cũ (>12g)',
    probeWind: 'Gió (10m)',
    probeTemp: 'Nhiệt độ (2m)',
    probeClouds: 'Mây',
    probePrecip: 'Lượng mưa',
    probeMslp: 'Áp suất MSLP',
    probeRef: 'Mốc',
    probeChange: 'Thay đổi',
    tooltipClickInspect: 'Nhấn để xem chi tiết',
    unknownTime: 'Chưa rõ thời điểm',
    unknown: 'Chưa rõ',
    relSecAgo: (n) => `${n} giây trước`,
    relMinAgo: (n) => `${n} phút trước`,
    relHourAgo: (h, m) => (m > 0 ? `${h}g ${m}p trước` : `${h} giờ trước`),
    relDayAgo: (n) => `${n} ngày trước`,
    timebarChangeNote: (m, v, now, ref) => `Biến đổi (${m}): ${v} · ${now} − ${ref}`,
    timebarChangeVsNote: (m, v, ref) => `Biến đổi (${m}): ${v} (${ref})`,
    timebarDiffNote: (a, b, v) => `So sánh: ${a} − ${b} · ${v}`,
    detailErrorExtended: 'Không thể tải mô tả mở rộng cho sự kiện này.',
    apiUnreachable: 'Không thể kết nối máy chủ API',
    nearSevShort: (lvl) => `Mức ${lvl}/3`,
    labSubtitle:
      'NOAA GFS (vật lý) vs ECMWF IFS (vật lý) vs ECMWF AIFS (ML) · Kiểm chứng lưới 1° có trọng số cos vĩ độ',
    labVariable: 'Biến số',
    labRegion: 'Khu vực',
    labTruth: 'Mốc đối chiếu',
    labSubRegion: 'Tiểu vùng',
    labDomain: 'Phạm vi',
    labPersistence: 'Dự báo duy trì',
    labLoading: 'Đang tải thống kê kiểm chứng…',
    labLoadError: 'Không thể tải dữ liệu kiểm chứng.',
    labRegions: {
      global: 'Toàn cầu',
      tropics: 'Nhiệt đới (30°N–30°B)',
      se_asia: 'Đông Nam Á (5–25°B, 100–115°Đ)',
    },
    labVariables: {
      temp: 'Nhiệt độ 2m (K)',
      wind: 'Tốc độ gió 10m (m/s)',
      pressure: 'Áp suất MSLP (hPa)',
    },
    labFieldTruthSource: 'Nguồn mốc trường lưới',
    labSampleSize: 'Cỡ mẫu (n)',
    labFieldPeriod: 'Giai đoạn đánh giá',
    labCycloneTrackTruth: 'Mốc quỹ đạo bão',
    labNoScoredPeriod: 'Chưa có giai đoạn chấm điểm',
    labRunsStorms: (r, s) => `${r} phiên · ${s} cơn bão`,
    labSmallSampleHeading: 'Lưu ý cỡ mẫu nhỏ:',
    labSmallSampleRuns: (n) => `Mẫu đánh giá dự báo còn ít (n = ${n} phiên; < 10 phiên)`,
    labSmallSampleStorms: (n) => `Mẫu bão còn ít (n = ${n} cơn bão; < 5 cơn bão)`,
    labSmallSampleTail: 'Điểm số sẽ ổn định hơn khi dữ liệu lưu trữ 6 giờ tích lũy dần (lưu 45 ngày).',
    labOwnAnalysisDefault:
      'Lưu ý: chấm điểm mô hình so với trường phân tích của chính trung tâm đó sẽ có lợi cho mô hình đó.',
    labPrecipExcluded: 'Lượng mưa không chấm ở đây (chưa có dữ liệu chuẩn thời gian thực phù hợp).',
    labNoLeadData: 'Chưa có dữ liệu hạn dự báo cho khu vực/biến này.',
    labRmseTitleEra5: (v, r) => `Độ sát với ERA5 (RMSE) — ${v} (${r})`,
    labRmseTitleObs: (v, r) => `RMSE có trọng số diện tích — ${v} (${r})`,
    labSkillTitleEra5: 'Điểm kỹ năng so với Dự báo duy trì (Độ sát ERA5)',
    labSkillTitleObs: 'Điểm kỹ năng RMSE so với Dự báo duy trì (Cao hơn tốt hơn)',
    labCycloneChartTitle: 'Sai số quỹ đạo bão trung bình theo hạn dự báo',
    labCycloneEmptyTracked: (n) =>
      `Đang theo dõi ${n} cơn bão hoạt động — chờ vị trí quan trắc chuẩn ở các khung giờ dự báo.`,
    labCycloneEmptyNone:
      'Chưa ghi nhận sai số quỹ đạo bão đã kiểm chứng. Hệ thống tự động chấm khi có bão và vị trí chuẩn (GDACS tạm tính / IBTrACS chính thức).',
    trTrainLegend: 'Huấn luyện',
    trValLegend: 'Kiểm định',
    trRmseByLead: (u) => `RMSE theo hạn dự báo (${u})`,
    trRefCell: 'mốc',
    trSamplesWord: 'mẫu',
    trTopFeatures: (n) => `Top ${n}`,
    trValShort: 'Kiểm định',
    trTestShort: 'Kiểm tra',
    trDaysSuffix: ' ngày',
    trPeakShort: 'Đỉnh',
    trNoLearningCurve: (sub) => `Chưa ghi nhận đường học cho ${sub}.`,
    trLgbCurveTitle: (u) => `RMSE phần dư LightGBM (${u})`,
    trCnnCurveTitle: (u) => `RMSE theo epoch U-Net CNN (${u})`,
    trStormExceeds1Pct: ' (> 1% RMSE tổng thể so với ERA5)',
    trStormAllWind: (uR, gR, cost, uM, gM, uB, gB) =>
      `Toàn bộ gió (vs ERA5): Chưa bảo vệ RMSE ${uR} → Có bảo vệ ${gR} m/s (${cost}; MAE ${uM} → ${gM} m/s; Độ lệch ${uB} → ${gB}). Nhiệt độ giữ nguyên.`,
    trStormTop5Wind: (th, uB, gB, uR, gR, rawR) =>
      `Top 5% gió mạnh nhất (≥ ${th} m/s): Độ lệch ${uB} → ${gB} m/s; RMSE ${uR} → ${gR} m/s (GFS thô ${rawR}).`,
    trStormCase: (d, lh, lat, lon, raw, ung, grd, era) =>
      `Ca bão (${d} +${lh}h tại ${lat}°B, ${lon}°Đ): Đỉnh GFS thô ${raw} m/s · CNN chưa bảo vệ giảm còn ${ung} m/s · GFS-ML có bảo vệ giữ ${grd} m/s (đỉnh ERA5 ${era} m/s).`,
    trEra5ConsistencyVi:
      'Dữ liệu ERA5 từ Earthmover AWS (huấn luyện 2022–2024) và Google ARCO-ERA5 (kiểm định/kiểm tra 2025–2026) cùng dùng phép lọc nhị thức 3×3 từ 0,25° sang 0,5° (sai khác tối đa ≤ 0,016 °C / 0,007 m/s trên các ngày trùng). Các tháng gần nhất dùng ERA5T (bản sơ bộ 2–3 tháng trước khi chốt ERA5).',
    trGfsDriftVi: [
      '29/11/2022 (NWS SCN 22-104): NOAA nâng cấp GFS v16.2.2 lên v16.3.0 (bắt đầu từ phiên 1200 UTC).',
      '02/07/2024 (NWS SCN 24-65): Bản cập nhật nhỏ GFS v16.3.16.',
      'GFS v17 (khí quyển-đại dương-sóng): dự kiến cuối năm 2027 (NWS PNS 26-29, chưa có thông báo chính thức).',
    ],
    trGateRationalePassVi: (m) =>
      `Mô hình ${m} vượt qua cổng kiểm định trên tập kiểm tra độc lập (giảm có ý nghĩa thống kê RMSE so với GFS thô và lệch khí hậu với khoảng tin cậy 95%).`,
    trGateRationaleFailVi:
      'Chưa có mô hình học máy nào vượt qua đồng thời cả hai tiêu chí kiểm định trên tập kiểm tra.',
    trModelLabels: {
      raw_gfs: 'GFS thô',
      clim_bias: 'Lệch khí hậu',
      lightgbm: 'LightGBM',
      cnn: 'U-Net CNN (Chưa bảo vệ)',
      cnn_guarded: 'GFS-ML (Có bảo vệ)',
      ifs: 'ECMWF IFS',
      aifs: 'ECMWF AIFS',
    },
    trTruthLevelProvisional: 'tạm tính',
    trTruthLevelFinal: 'chính thức',
    driftMarginLabel: 'Ngưỡng lệch',
    driftTempShort: 'Nhiệt',
    driftWindShort: 'Gió',
    driftMarginDescVi:
      'Cảnh báo khi tỷ lệ RMSE giữa GFS-ML và GFS thô kém hơn tỷ lệ trên tập kiểm tra quá ngưỡng cho phép (+0,05) tại bất kỳ hạn dự báo nào.',
    driftResolutionNoteVi:
      'Cửa sổ trượt sử dụng dữ liệu đối chiếu ERA5 lưới 1° trên khu vực Đông Nam Á.',
    stStationsCardLabel: 'Số trạm (Phạm vi / Tổng)',
    stStationsCardVal: (shown, tBox, tVn, wBox, wVn) =>
      `Đang hiện ${shown} · Nhiệt độ ${tBox} (VN ${tVn}) · Gió ${wBox} (VN ${wVn})`,
    stTestCardLabel: 'Giai đoạn kiểm tra & Cỡ mẫu',
    stTestCardVal: (s, e, d, p) => `${s} → ${e} (${d} ngày · ${p.toLocaleString()} cặp)`,
    stDomainShortVn: 'Việt Nam',
    stDomainShortBox: 'Toàn vùng',
    stCoastalTag: 'Ven biển / Đảo',
    stInlandTag: 'Nội địa',
    stElevMeta: (elev, grid) => `Độ cao ${elev} m (lưới ${grid} m)`,
    stScatterEmpty: (m) => `Chưa có điểm phân tán cho mô hình ${m} tại trạm này.`,
    stPairedHeading: 'Khoảng tin cậy Block-Bootstrap ghép cặp: GFS-ML vs ECMWF IFS & AIFS (CI 95%)',
    stPairedNote:
      'RMSE(GFS-ML) − RMSE(Mốc tham chiếu), 2.000 lần lấy mẫu theo ngày tại khung 00Z/12Z. Bảng này chỉ trình bày chênh lệch RMSE tại trạm và không xếp hạng GFS-ML vượt IFS hay AIFS.',
    stPairedColDomain: 'Phạm vi',
    stPairedColVsIfs: 'GFS-ML − IFS (CI 95%)',
    stPairedColVsAifs: 'GFS-ML − AIFS (CI 95%)',
    stPairedDomainVn: (nSt, isWind) =>
      isWind ? `Việt Nam (${nSt} sân bay)` : `Việt Nam (${nSt} trạm)`,
    stPairedDomainBox: (nSt) => `Toàn vùng ĐNA (${nSt} trạm)`,
    stOpRunsLine: (runs, cyc, s, e) => `${runs} phiên lưu trữ (${cyc}; hiệu lực ${s} → ${e})`,
    stOpPolicyNote:
      'Quanh 06Z/18Z (13:00/01:00 giờ VN), hiệu chỉnh GFS-ML được cố ý tắt theo thiết kế (trọng số cos²(π·giờ/12) = 0, trả về GFS thô nguyên bản); hiệu chỉnh đầy đủ chỉ áp dụng tại khung 00Z/12Z đã kiểm chứng (07:00/19:00).',
    stOpBucketCol: (dom) => `Nhóm (${dom})`,
    stOpBeforeCol: 'GFS-ML Trước sửa',
    stOpAfterCol: 'GFS-ML Sau sửa',
    stOpDeltaCol: 'Δ vs GFS (CI 95%)',
    stOpBuckets: {
      trained_exact_00z: 'Hạn 00Z đã học (hiệu lực 00Z/12Z)',
      unseen_cycle_or_lead_00z12z: 'Chu kỳ 12Z / hạn 36h mới (hiệu lực 00Z/12Z)',
      unseen_valid_06z: 'Giờ 06Z chưa học (13:00 · cố ý tắt theo thiết kế)',
      unseen_valid_18z: 'Giờ 18Z chưa học (01:00 · cố ý tắt theo thiết kế)',
    },
    stExpNote:
      'Thử nghiệm LightGBM huấn luyện trực tiếp trên 80% trạm đo (2022–2024) và giữ lại 20% trạm hoàn toàn chưa thấy để đo khả năng tổng quát hóa không gian. Không tích hợp vào hệ thống chạy thực.',
    stExpSplitCol: 'Tập trạm',
    stExpSplits: {
      seen_stations_box: 'Trạm đã thấy (Toàn vùng, 80%)',
      unseen_holdout_box: 'Trạm giữ lại chưa thấy (Toàn vùng, 20%)',
      unseen_holdout_vietnam: 'Trạm giữ lại chưa thấy (Việt Nam)',
    },
    stNoteStationBiasLabel: 'Trừ độ lệch đơn giản theo trạm vượt GFS-ML:',
    stNoteStationBiasBody:
      'Phép trừ độ lệch trung bình theo từng trạm (GFS hiệu chỉnh trạm, 2022–24) đạt RMSE thấp hơn GFS-ML ở cả nhiệt độ 2m và gió 10m vì GFS-ML học theo lưới ERA5 0,5° nên thừa hưởng độ lệch hệ thống giữa ERA5 và từng trạm đo.',
    stNoteIfsAifsLabel: 'So sánh với IFS & AIFS:',
    stNoteIfsAifsBody:
      'Chỉ mô tả GFS-ML là "sát quan trắc trạm đo hơn GFS thô" tại các tiêu chí đã vượt quy tắc định trước. Không khẳng định GFS-ML vượt ECMWF IFS hay AIFS: trên toàn vùng ĐNA khoảng tin cậy so với IFS chứa 0 ở cả nhiệt độ và gió, trên 7 sân bay gió Việt Nam GFS-ML kém hơn IFS, và kém hơn AIFS ở cả hai biến.',
    stNoteLocalTimeLabel: 'Khung giờ địa phương & tắt quanh 06Z/18Z:',
    stNoteLocalTimeBody:
      'Các khung giờ kiểm tra rơi vào 00Z và 12Z (07:00 và 19:00 giờ Việt Nam), nên không bao phủ nhiệt độ cực đại buổi chiều và cực tiểu ban đêm. Quanh 06Z/18Z (13:00/01:00), hiệu chỉnh GFS-ML được cố ý tắt theo thiết kế (giữ nguyên GFS thô).',
    stNoteRepLabel: 'Tính đại diện & độ cao:',
    stNoteRepBody:
      'Quan trắc điểm trạm đo được đối chiếu với lưới 0,5° nội suy song tuyến tính, kèm hiệu chỉnh độ cao chuẩn 6,5 K/km từ địa hình lưới ERA5 sang độ cao thực của trạm.',
    stNoteVnSampleLabel: 'Gió Việt Nam chỉ dựa trên 7 sân bay:',
    stNoteVnSampleBody: (tVn, wVn) =>
      `Việt Nam có ${tVn} trạm đủ chuẩn cho nhiệt độ 2m (≥15), còn gió 10m tại Việt Nam chỉ dựa trên ${wVn} trạm sân bay ICAO (<15 vì trạm SYNOP Việt Nam ngừng cập nhật gió trên GHCNh sau tháng 3/2026); toàn vùng Đông Nam Á là mẫu chính cho biến gió.`,
    stNoteWindHazardLabel: 'Không dùng gió GFS-ML cho truyền thông cảnh báo bão:',
    stNoteWindHazardBody:
      'Gió đo kiểu trạm mặt đất (có vật cản địa hình) thấp hơn một cách có hệ thống so với gió nơi trống trải/ngoài khơi, và GFS-ML học theo gió ERA5 0,5° đã làm mượt; do đó tuyệt đối không dùng gió GFS-ML cho truyền thông cảnh báo bão.',
    stNoteEra5Label: 'ERA5 không độc lập với quan trắc bề mặt:',
    stNoteSourceLabel: 'Nguồn:',
    stNoteSourceBody:
      'NOAA NCEI GHCNh (Global Historical Climatology Network hourly) qua AWS Open Data (Nghị quyết WMO 40 áp dụng cho một số trạm quốc tế; chỉ hiển thị chỉ số tổng hợp, không phát tán dữ liệu thô).',
  },
};

export function localizeServerTruthLabel(label: string, locale: AppLocale): string {
  if (locale === 'en') return label;
  const map: Record<string, string> = {
    'GFS + IFS Analysis Mean': 'Trung bình phân tích GFS + IFS',
    'GFS + IFS Analysis Mean (00h)': 'Trung bình phân tích GFS + IFS (00h)',
    'GFS Analysis': 'Trường phân tích GFS',
    'GFS Analysis (00h)': 'Trường phân tích GFS (00h)',
    'IFS Analysis': 'Trường phân tích IFS',
    'IFS Analysis (00h)': 'Trường phân tích IFS (00h)',
    'ERA5 Reanalysis': 'Tái phân tích ERA5',
    'ERA5 Hourly Reanalysis': 'Tái phân tích giờ ERA5',
    'GDACS provisional / IBTrACS final': 'GDACS tạm tính / IBTrACS chính thức',
  };
  return map[label] ?? label;
}
