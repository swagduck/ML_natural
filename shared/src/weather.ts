export const WEATHER_VARIABLES = ['wind', 'temp', 'clouds', 'precip', 'pressure'] as const;

export type WeatherVariable = (typeof WEATHER_VARIABLES)[number];

export const WEATHER_MODELS = ['gfs', 'ifs', 'aifs', 'gfs_ml', 'gfs_ml2'] as const;

export type WeatherModelId = (typeof WEATHER_MODELS)[number];

export type WeatherModelKind = 'physics' | 'ml' | 'hybrid';

export interface WeatherModelDescriptor {
  id: WeatherModelId;
  label: string;
  shortLabel: string;
  kind: WeatherModelKind;
  provider: string;
  defaultStepHours: number;
  /** Shared accent color across globe tracks, legends, and Model Lab charts */
  color: string;
}

export const WEATHER_MODEL_CATALOG: Record<WeatherModelId, WeatherModelDescriptor> = {
  gfs: {
    id: 'gfs',
    label: 'NOAA GFS',
    shortLabel: 'GFS',
    kind: 'physics',
    provider: 'NOAA',
    defaultStepHours: 3,
    color: '#38bdf8',
  },
  ifs: {
    id: 'ifs',
    label: 'ECMWF IFS',
    shortLabel: 'IFS',
    kind: 'physics',
    provider: 'ECMWF',
    defaultStepHours: 6,
    color: '#c084fc',
  },
  aifs: {
    id: 'aifs',
    label: 'ECMWF AIFS',
    shortLabel: 'AIFS',
    kind: 'ml',
    provider: 'ECMWF',
    defaultStepHours: 6,
    color: '#fbbf24',
  },
  gfs_ml: {
    id: 'gfs_ml',
    label: 'GFS-ML (SE Asia)',
    shortLabel: 'GFS-ML',
    kind: 'hybrid',
    provider: 'NOAA GFS + SE Asia ML',
    defaultStepHours: 3,
    color: '#34d399',
  },
  gfs_ml2: {
    id: 'gfs_ml2',
    label: 'GFS-ML v2 (Station)',
    shortLabel: 'GFS-ML v2',
    kind: 'hybrid',
    provider: 'NOAA GFS + Station-Trained ML (T2m)',
    defaultStepHours: 3,
    color: '#fb7185',
  },
};

export interface WeatherFrameFile {
  texture: string;
  meta: string;
  unit: string;
  min?: number;
  max?: number;
  uMin?: number;
  uMax?: number;
  vMin?: number;
  vMax?: number;
  speedMax?: number;
}

export interface WeatherFrame<TTime = Date> {
  forecastHour: number;
  validTime: TTime;
  files: Record<WeatherVariable, WeatherFrameFile>;
}

export interface WeatherGridInfo {
  width: number;
  height: number;
  resolutionDeg: number;
  lonMin: number;
  lonMax: number;
  latMin: number;
  latMax: number;
}

export interface WeatherRunManifest<TTime = Date> {
  runId: string;
  runTime: TTime;
  model: string;
  modelLabel?: string;
  modelKind?: WeatherModelKind;
  provider?: string;
  cycle: string;
  status: 'complete' | 'running' | 'failed';
  resolutionDeg: number;
  grid: WeatherGridInfo;
  variables: WeatherVariable[];
  stepHours: number;
  frames: WeatherFrame<TTime>[];
  createdAt?: TTime;
}

export type SerializedWeatherRunManifest = WeatherRunManifest<string>;

export interface WeatherModelSummary {
  id: WeatherModelId;
  label: string;
  shortLabel: string;
  kind: WeatherModelKind;
  provider: string;
  color: string;
  available: boolean;
  latestRunId: string | null;
  latestRunTime: string | null;
  cycle: string | null;
  stepHours: number;
  frameCount: number;
  validTimes: string[];
  ageHours: number | null;
  isStale: boolean;
}

export interface WeatherModelsResponse {
  models: WeatherModelSummary[];
  generatedAt: string;
}

// --- Verification & Cyclone Track Forecasting ---

export const VERIFICATION_VARIABLES = ['temp', 'wind', 'pressure'] as const;
export type VerificationVariable = (typeof VERIFICATION_VARIABLES)[number];

export const VERIFICATION_REGIONS = ['global', 'tropics', 'se_asia'] as const;
export type VerificationRegion = (typeof VERIFICATION_REGIONS)[number];

export interface VerificationRecord<TTime = Date> {
  model: WeatherModelId;
  truthSource: string;
  truthLabel: string;
  region: VerificationRegion;
  variable: VerificationVariable;
  unit: string;
  leadHour: number;
  rmse: number;
  persistenceRmse: number;
  bias: number;
  skillScore: number;
  n: number;
  periodStart: TTime | null;
  periodEnd: TTime | null;
  ownAnalysisBiasNote?: string;
  updatedAt: TTime;
}

export interface VerificationLeadPoint {
  leadHour: number;
  rmse: number;
  persistenceRmse: number;
  bias: number;
  skillScore: number;
  n: number;
}

export interface VerificationModelSeries {
  model: WeatherModelId;
  label: string;
  shortLabel: string;
  kind: WeatherModelKind;
  color: string;
  points: VerificationLeadPoint[];
}

export interface VerificationSummaryResponse {
  region: VerificationRegion;
  variable: VerificationVariable;
  unit: string;
  truthSource: string | null;
  truthLabel: string;
  availableTruthSources: Array<{ id: string; label: string }>;
  ownAnalysisBiasNote: string;
  periodStart: string | null;
  periodEnd: string | null;
  maxSampleRuns: number;
  smallSampleWarning: boolean;
  series: VerificationModelSeries[];
}

export interface CycloneModelTrackPoint {
  leadH: number;
  lat: number;
  lon: number;
  mslpHpa: number;
  errorKm?: number;
  errorTruthLevel?: 'provisional' | 'final';
}

export interface CycloneModelTrack {
  model: WeatherModelId;
  initTime: string;
  runId?: string;
  lostAtLeadH?: number | null;
  points: CycloneModelTrackPoint[];
}

export interface CycloneForecastRecord<TTime = Date> {
  eventId: string;
  stormName: string;
  model: WeatherModelId;
  initTime: TTime;
  runId: string;
  seedLat: number;
  seedLon: number;
  points: CycloneModelTrackPoint[];
  lostAtLeadH: number | null;
  updatedAt: TTime;
}

export interface CycloneVerificationRecord<TTime = Date> {
  model: WeatherModelId;
  leadHour: number;
  truthLevel: 'provisional' | 'final';
  truthSource: string;
  meanErrorKm: number;
  medianErrorKm: number;
  n: number;
  nStorms: number;
  stormIds: string[];
  periodStart: TTime | null;
  periodEnd: TTime | null;
  updatedAt: TTime;
}

export interface CycloneVerificationLeadPoint {
  leadHour: number;
  meanErrorKm: number;
  medianErrorKm: number;
  n: number;
  nStorms: number;
}

export interface CycloneVerificationModelSeries {
  model: WeatherModelId;
  label: string;
  shortLabel: string;
  kind: WeatherModelKind;
  color: string;
  points: CycloneVerificationLeadPoint[];
}

export interface CycloneVerificationResponse {
  truthLevel: 'provisional' | 'final' | null;
  truthSource: string;
  availableTruthLevels: Array<'provisional' | 'final'>;
  periodStart: string | null;
  periodEnd: string | null;
  totalStorms: number;
  maxSamples: number;
  smallSampleWarning: boolean;
  series: CycloneVerificationModelSeries[];
  trackedStorms: Array<{
    eventId: string;
    stormName: string;
    models: CycloneModelTrack[];
  }>;
}

// --- Milestone 5 SE Asia ML Bias-Correction Training & Evaluation Report ---

export type TrainingTargetVariable = 't2m' | 'wind';
export type TrainingEvalRegion = 'box' | 'se_asia' | 'vietnam_land' | 'land' | 'sea';

export interface TrainingMetricStats {
  rmse: number | null;
  mae: number | null;
  bias: number | null;
  n: number;
}

export interface BootstrapDiffStats {
  nDays: number;
  rmseModel: number | null;
  rmseRef: number | null;
  diff: number | null;
  ciLow: number | null;
  ciHigh: number | null;
  significant: boolean;
  significantlyBetter: boolean;
}

export interface TrainingVariableEval {
  overallByRegion: Record<string, Record<string, TrainingMetricStats>>;
  byLead: Record<string, Record<string, TrainingMetricStats>>;
  bySeason: Record<string, Record<string, TrainingMetricStats>>;
  extremesTop5: Record<string, TrainingMetricStats>;
  bootstrapVsRawGfs: Record<string, Record<string, BootstrapDiffStats>>;
  bootstrapVsClimBias: Record<string, Record<string, BootstrapDiffStats>>;
}

export interface TrainingSplitSummary {
  split: string;
  dateRange: [string, string];
  nDays: number;
  ecmwfAvailableDays: { ifs: number; aifs: number } | null;
  extremeThresholds95: { t2mC: number; windMs: number };
  byVariable: Record<TrainingTargetVariable, TrainingVariableEval>;
  rawGfsMeanErrorMap: {
    lats: number[];
    lons: number[];
    t2mBiasC: number[][];
    windBiasMs: number[][];
  };
}

export interface TrainingReportResponse {
  generatedAt: string;
  evalElapsedSec: number;
  region: {
    name: string;
    bounds: string;
    seAsiaBox: string;
    vietnamLand: string;
  };
  splits: {
    train: { range: [string, string]; nDays: number };
    val: { range: [string, string]; nDays: number };
    test: { range: [string, string]; nDays: number };
    gapDays: number;
    leadHours: number[];
  };
  dataset: {
    diskMB: { totalMlDataMB: number; gfsEra5DatasetMB: number; ecmwfTestMB: number } | null;
    totalGridLeadSamples: number | null;
    strideDays: number | null;
    missingDatesCount: number;
  };
  gfsDriftNotes: string[];
  gfsV16UpgradeNote?: string;
  era5Attribution: string;
  era5ConsistencyNote?: string;
  era5ReanalysisNote?: string;
  stormGuard?: {
    lowMs: number;
    highMs: number;
    tunedOn: string;
    testAllWind: {
      rawGfs: TrainingMetricStats | null;
      unguarded: TrainingMetricStats | null;
      guarded: TrainingMetricStats | null;
      rmseCostPct: number | null;
      exceedsOnePctCost: boolean;
      bootstrapGuardedVsUnguarded?: {
        rmse: BootstrapDiffStats;
        bias: {
          nDays: number;
          valModel: number | null;
          valRef: number | null;
          diff: number | null;
          ciLow: number | null;
          ciHigh: number | null;
          significant: boolean;
        };
      };
      bootstrapGuardedVsRawGfs?: BootstrapDiffStats;
      bootstrapGuardedVsClimBias?: BootstrapDiffStats;
    };
    testTop5Wind: {
      thresholdMs: number;
      rawGfs: TrainingMetricStats | null;
      unguarded: TrainingMetricStats | null;
      guarded: TrainingMetricStats | null;
      bootstrapGuardedVsUnguarded?: {
        rmse: BootstrapDiffStats;
        bias: {
          nDays: number;
          valModel: number | null;
          valRef: number | null;
          diff: number | null;
          ciLow: number | null;
          ciHigh: number | null;
          significant: boolean;
        };
      };
      bootstrapGuardedVsRawGfs?: BootstrapDiffStats | null;
      bootstrapGuardedVsClimBias?: BootstrapDiffStats | null;
    };
    stormCaseStudy: {
      initDate: string;
      leadHour: number;
      validTimeUtc: string;
      peakLat: number;
      peakLon: number;
      boxMaxWindMs: {
        rawGfs: number;
        cnnUnguarded: number;
        cnnGuarded: number;
        era5: number;
      };
      atGfsCorePointMs: {
        rawGfs: number;
        cnnUnguarded: number;
        cnnGuarded: number;
        era5: number;
      };
    } | null;
  };
  driftBaseline?: {
    region: string;
    margin: number;
    marginDescription: string;
    ratios: Record<
      string,
      Record<string, { testGfsRmse: number; testGfsMlRmse: number; testRatio: number }>
    >;
  };
  gate: {
    passed: boolean;
    selectedProductionModel: string | null;
    correctedVariables: string[];
    rationale: string;
    perModel: Record<string, { passed: boolean; passedVariables: string[] }>;
  };
  validation: TrainingSplitSummary;
  test: TrainingSplitSummary;
  modelsMeta: {
    lightgbm: {
      trainTimeSec: number | null;
      trainRows: number | null;
      featureImportance: Record<
        TrainingTargetVariable,
        Array<{ feature: string; gainPct: number; splits: number }>
      >;
      learningCurve: Record<
        TrainingTargetVariable,
        {
          train: Array<{ step: number; rmse: number }>;
          val: Array<{ step: number; rmse: number }>;
        }
      >;
    };
    cnn: {
      device: string | null;
      paramCount: number | null;
      peakVramMB: number | null;
      trainTimeSec: number | null;
      bestEpoch: number | null;
      learningCurve: Array<{
        epoch: number;
        trainT2mRmse: number;
        valT2mRmse: number;
        trainWindRmse: number;
        valWindRmse: number;
      }>;
    };
  };
}

export interface DriftMetricRow {
  variable: 'temp' | 'wind';
  unit: string;
  leadHour: number;
  nRuns: number;
  gfsRmse: number | null;
  gfsMlRmse: number | null;
  rmseRatio: number | null;
  testRatio: number | null;
  ratioDelta: number | null;
  warnThreshold: number;
  status: 'ok' | 'warn' | 'insufficient';
}

export interface DriftWindowReport {
  windowDays: number;
  periodStart: string | null;
  periodEnd: string | null;
  hasWarning: boolean;
  metrics: DriftMetricRow[];
}

export interface DriftMonitorResponse {
  generatedAt: string;
  region: string;
  regionLabel: string;
  truthSource: string;
  truthLabel: string;
  anchorValidTime: string | null;
  margin: number;
  minRunsForAlert: number;
  marginDescription: string;
  autoDisablePolicy: string;
  gfsV16UpgradeNote: string;
  resolutionNote: string;
  overallStatus: 'ok' | 'warn' | 'insufficient';
  windows: Record<string, DriftWindowReport>;
}

// --- Milestone 6 NOAA GHCNh Weather-Station Verification Report ---

export type StationEvalVariable = 't2m' | 't2m_raw' | 'wind';

export const STATION_EVAL_DOMAINS = [
  'box',
  'vietnam',
  'vietnam_north',
  'vietnam_central',
  'vietnam_south',
  'rest_of_box',
  'inland_only',
  'coastal_island_only',
  'vietnam_inland_only',
] as const;

export type StationEvalDomain = (typeof STATION_EVAL_DOMAINS)[number];

export interface StationBasicMetrics {
  n: number;
  rmse: number | null;
  mae: number | null;
  bias: number | null;
  corr: number | null;
}

export interface StationBootstrapDiff {
  nDays: number;
  nSamples: number;
  rmseModel: number | null;
  rmseRef: number | null;
  diff: number | null;
  ciLow: number | null;
  ciHigh: number | null;
  significant: boolean;
  significantlyBetter: boolean;
}

export interface StationDecisionOutcome {
  passed: boolean;
  boxSignificantlyBetter: boolean;
  vietnamSignificantlyBetter: boolean;
  boxDiff: number | null;
  boxCi: [number | null, number | null];
  vietnamDiff: number | null;
  vietnamCi: [number | null, number | null];
}

export interface StationDomainMetrics {
  nStations: number;
  nDays: number;
  nPairedRawGfs?: number;
  models: Record<string, StationBasicMetrics>;
}

export interface StationDomainBootstraps {
  vsRawGfs?: Record<string, StationBootstrapDiff>;
  vsStationCalGfs?: Record<string, StationBootstrapDiff>;
  vsStationClim?: Record<string, StationBootstrapDiff>;
  vsIfs?: Record<string, StationBootstrapDiff>;
  vsAifs?: Record<string, StationBootstrapDiff>;
}

export interface StationPointSummary {
  id: string;
  name: string;
  country: string;
  countryCode: string;
  wmoId: string;
  icaoId: string;
  region: string;
  isVietnam: boolean;
  lat: number;
  lon: number;
  elevationM: number;
  modelElevM: number;
  landFraction: number;
  isCoastalOrIsland: boolean;
  n: number;
  rmseRawGfs: number | null;
  rmseGfsMl: number | null;
  rmseDelta: number | null;
  rmseStationCal: number | null;
  rmseIfs: number | null;
  rmseAifs: number | null;
  rmseEra5Ref: number | null;
  biasRawGfs: number | null;
  biasGfsMl: number | null;
  corrRawGfs: number | null;
  corrGfsMl: number | null;
}

export interface StationScatterSeries {
  obs: Array<number | null>;
  raw_gfs?: Array<number | null>;
  gfs_ml?: Array<number | null>;
  station_cal_gfs?: Array<number | null>;
  ifs?: Array<number | null>;
  aifs?: Array<number | null>;
  era5_ref?: Array<number | null>;
}

export interface StationVariableSuite {
  overallByDomain: Record<string, StationDomainMetrics>;
  bootstrapByDomain: Record<string, StationDomainBootstraps>;
  byLead?: Record<string, Record<string, Record<string, StationBasicMetrics>>>;
  bySeason?: Record<string, Record<string, Record<string, StationBasicMetrics>>>;
  extremesTop5?: Record<
    string,
    {
      threshold: number | null;
      nSamples?: number;
      models: Record<string, StationBasicMetrics>;
      bootstrapVsRawGfs: Record<string, StationBootstrapDiff>;
    }
  >;
  decisionRule: {
    closerThanRawGfs: StationDecisionOutcome;
    closerThanStationCalGfs: StationDecisionOutcome;
    closerThanStationClim: StationDecisionOutcome;
  };
  perStation?: StationPointSummary[];
  scatterByStation?: Record<string, StationScatterSeries>;
}

export interface StationOperationalBucketDomain {
  models: Record<string, StationBasicMetrics>;
  bootstrapGfsMlVsGfs: StationBootstrapDiff | null;
  gfsMlWorseThanRawGfs?: boolean;
  gfsMlSignificantlyWorse?: boolean;
}

export interface StationOperationalVarReport {
  matchedRuns: number;
  cycles: string[];
  validHoursUtc: number[];
  validPeriod: [string | null, string | null];
  buckets: Record<string, { box: StationOperationalBucketDomain; vietnam: StationOperationalBucketDomain }>;
}

export interface StationOperationalCheck {
  available: boolean;
  reason?: string;
  archiveRunsTotal?: number;
  archiveRange?: [string, string];
  t2m?: StationOperationalVarReport;
  wind?: StationOperationalVarReport;
  fixApplied?: boolean;
  validatedCoveragePolicy?: string;
  beforeFix?: {
    t2m?: StationOperationalVarReport;
    wind?: StationOperationalVarReport;
  };
}

export interface StationTrainedExperimentSubset {
  nStations: number;
  metrics?: Record<string, StationBasicMetrics>;
  bootstrapStationLgbmVsRawGfs?: StationBootstrapDiff;
  bootstrapStationLgbmVsCnn?: StationBootstrapDiff;
  bootstrapStationLgbmVsStationCal?: StationBootstrapDiff;
}

export interface StationTrainedExperimentReport {
  integratedIntoLivePipeline: boolean;
  note: string;
  features: string[];
  elapsedSec: number;
  variables: Record<
    't2m' | 'wind',
    {
      bestIteration: number;
      trainSamples: number;
      valSamples: number;
      seenStationCount: number;
      unseenHoldoutStationCount: number;
      unseenHoldoutVietnamCount: number;
      subsets: Record<string, StationTrainedExperimentSubset>;
      decisionRuleAllTest: {
        closerThanRawGfs: StationDecisionOutcome;
        closerThanCnn: StationDecisionOutcome;
        closerThanStationCalGfs: StationDecisionOutcome;
      };
    }
  >;
}

export interface StationEvaluationResponse {
  generatedAt: string;
  evalElapsedSec: number;
  source: {
    dataset: string;
    bucket: string;
    format: string;
    years: number[];
    box: string;
  };
  attribution: string;
  preRegisteredDecisionRule: string;
  localTimeLimitationNote: string;
  representativenessNote: string;
  stationBiasNote?: string;
  windHazardNote?: string;
  elevationLapseRateKPerKm: number;
  bootstrapReplicates: number;
  testPeriod: {
    startDate: string;
    endDate: string;
    nDays: number;
    initCycleUtc: string;
    leadHours: number[];
    validHoursUtc: number[];
    vietnamLocalHours: string[];
  };
  trainBaselinePeriod: {
    startDate: string;
    endDate: string;
    nTrainInitDates: number;
    note: string;
  };
  stationCounts: {
    candidatesChecked: number;
    includedT2mBox: number;
    includedT2mVietnam: number;
    includedWindBox: number;
    includedWindVietnam: number;
    byCountryT2m: Record<string, number>;
    byCountryWind: Record<string, number>;
    vietnamRegionsT2m: Record<string, number>;
    vietnamRegionsWind: Record<string, number>;
  };
  inclusionRule: {
    minTestValidFrac: number;
    minTrainValidFrac: number;
    matchWindowMinutes: number;
    tempPlausibilityC: [number, number];
    windPlausibilityMs: [number, number];
    rejectedQualityCodes: string[];
  };
  vietnamSampleNote: string;
  variables: {
    t2m: StationVariableSuite;
    t2m_raw: StationVariableSuite;
    wind: StationVariableSuite;
  };
  operationalArchiveCheck: StationOperationalCheck;
  stationTrainedExperiment?: StationTrainedExperimentReport;
}

export interface StationM7DualCi {
  point: number | null;
  ci95Low: number | null;
  ci95High: number | null;
  nDays?: number;
  nSpatialBlocks?: number;
  nPairs?: number;
  excludesZeroBelow: boolean;
  excludesZeroAbove: boolean;
  widerSource: string | null;
}

export interface StationM7Metrics {
  rmse: number | null;
  mae: number | null;
  bias: number | null;
  n: number;
}

export interface StationM7Common00ZRef {
  refMetrics: StationM7Metrics;
  rawGfsOnCommon: StationM7Metrics;
  gfsMlV1OnCommon: StationM7Metrics;
  m7OnCommon: StationM7Metrics;
  m7MinusRefCi: StationM7DualCi;
}

export interface StationM7DomainEval {
  scenario: 'S1' | 'S2';
  nStations: number;
  nDays: number;
  nPairs: number;
  models: Record<string, StationM7Metrics>;
  pairedBootstrapCIs: Record<string, StationM7DualCi>;
  commonSample00Z: Partial<Record<'ifs' | 'aifs' | 'era5_ref', StationM7Common00ZRef>>;
}

export interface StationM7LstBin {
  label: string;
  hourMid: number;
  box: Record<'raw_gfs' | 'gfs_ml_v1' | 'idw_spatial' | 'm7_lgbm', StationM7Metrics>;
  vietnam: Record<'raw_gfs' | 'gfs_ml_v1' | 'idw_spatial' | 'm7_lgbm', StationM7Metrics>;
}

export interface StationM7DistanceBin {
  label: string;
  minKm: number;
  maxKm: number | null;
  nStations: number;
  nPairs: number;
  raw_gfs: StationM7Metrics;
  gfs_ml_v1: StationM7Metrics;
  idw_spatial: StationM7Metrics;
  m7_lgbm: StationM7Metrics;
  m7MinusRawRmse: number | null;
}

export interface StationM7PerStationRow {
  id: string;
  name: string;
  country: string;
  isVietnam: boolean;
  region: string;
  lat: number;
  lon: number;
  blockId: number;
  distNearestTrainKm: number;
  nPairs: number;
  rawRmse: number | null;
  v1Rmse: number | null;
  idwRmse: number | null;
  m7Rmse: number | null;
  deltaVsRaw: number | null;
  deltaVsV1: number | null;
}

export interface StationM7Op30dCheck {
  available: boolean;
  window?: string;
  box?: {
    nStations: number;
    nDays: number;
    nPairs: number;
    raw_gfs: StationM7Metrics;
    gfs_ml_v1: StationM7Metrics;
    m7_lgbm: StationM7Metrics;
    m7MinusRawCi: StationM7DualCi;
    m7MinusV1Ci: StationM7DualCi;
  };
  vietnam?: {
    nStations: number;
    nDays: number;
    nPairs: number;
    raw_gfs: StationM7Metrics;
    gfs_ml_v1: StationM7Metrics;
    m7_lgbm: StationM7Metrics;
    m7MinusRawCi: StationM7DualCi;
    m7MinusV1Ci: StationM7DualCi;
  };
  threeHourlyFramesOnly?: {
    nPairs: number;
    raw_gfs: StationM7Metrics;
    gfs_ml_v1: StationM7Metrics;
    m7_lgbm: StationM7Metrics;
    m7MinusRawCi: StationM7DualCi;
  };
  degradationsDetected?: string[];
}

export interface StationM7VariableReport {
  featureNames: string[];
  useCycleFeature: boolean;
  s1: { box: StationM7DomainEval; vietnam: StationM7DomainEval };
  s2: { box: StationM7DomainEval; vietnam: StationM7DomainEval };
  gate: {
    passed: boolean;
    decision: 'INTEGRATE' | 'DO_NOT_INTEGRATE';
    checks: Record<string, boolean>;
    vetoFailures: string[];
  };
  supportRadiusKm: { innerKm: number; outerKm: number };
  diagnostics: {
    byLocalSolarHour3h: StationM7LstBin[];
    byDistanceToNearestTrainKm: StationM7DistanceBin[];
    featureImportance: Array<{ feature: string; gainPct: number }>;
    perStationS2: StationM7PerStationRow[];
  };
  operational30dCheck: StationM7Op30dCheck;
}

export interface StationM7UnetComparison {
  device: string;
  mixedPrecisionAmp: boolean;
  peakVramMB: number;
  totalSec: number;
  variables: Record<
    't2m' | 'wind',
    {
      s2BoxRawRmse: number;
      s2BoxUnetRmse: number;
      s2BoxLgbmRmse: number | null;
      s2VietnamRawRmse: number;
      s2VietnamUnetRmse: number;
      s2VietnamLgbmRmse: number | null;
      betterThanLgbmBoxAndVn: boolean;
    }
  >;
}

export interface StationM7StratifiedDomainSlice {
  nPairs: number;
  nStations: number;
  nDays: number;
  nSpatialBlocks?: number;
  models: Record<string, StationM7Metrics>;
  pairedBootstrapCIs: Record<string, StationM7DualCi>;
  commonSampleIfsAifs?: {
    nPairs: number;
    nStations?: number;
    nDays?: number;
    note?: string;
    models?: Record<string, StationM7Metrics>;
    pairedBootstrapCIs?: Record<string, StationM7DualCi>;
  };
}

export interface StationM7StratifiedEntry {
  label?: string;
  cycleUtc?: number;
  v1FullyActiveFraction?: number;
  validHourUtc?: number;
  v1WeightNote?: string;
  box: StationM7StratifiedDomainSlice;
  vietnam: StationM7StratifiedDomainSlice;
}

export interface StationM7StratifiedT2m {
  exploratory: boolean;
  statusNote: string;
  generatedAt: string;
  variable: 't2m';
  scenario: string;
  bootstrapMethod: string;
  v1DomainVerdict: {
    boxInsideV1Domain: string;
    vietnamInsideV1Domain: string;
    v2BeatsV1InsideV1Domain: boolean;
    boxDeltaM7MinusV1: {
      point: number | null;
      ci95Low: number | null;
      ci95High: number | null;
      dayCi95Low: number | null;
      dayCi95High: number | null;
      spatialCi95Low: number | null;
      spatialCi95High: number | null;
      widerSource: string;
    };
    vietnamDeltaM7MinusV1: {
      point: number | null;
      ci95Low: number | null;
      ci95High: number | null;
      dayCi95Low: number | null;
      dayCi95High: number | null;
      spatialCi95Low: number | null;
      spatialCi95High: number | null;
      widerSource: string;
    };
    v1CloserWithWiderCiExcludingZeroSlices: Array<{
      slice: string;
      point: number | null;
      ci95Low: number | null;
      ci95High: number | null;
      widerSource: string;
    }>;
    plainSummary: string;
    futureOptionsIfV1StrongerInDomain: string[];
  };
  byV1Activity: Record<string, StationM7StratifiedEntry>;
  byV1Substratum: Record<string, StationM7StratifiedEntry>;
  byCycleUtc: Record<string, StationM7StratifiedEntry>;
  byValidHourUtc: Record<string, StationM7StratifiedEntry>;
}

export interface StationM7EvaluationResponse {
  generatedAt: string;
  milestone: string;
  modelId: string;
  modelLabel: string;
  source: string;
  attribution: string;
  splits: {
    train: string;
    val: string;
    test: string;
    leakageGapDays: number;
    spatialBlocks: number;
    spatialBufferKm: number;
    bootstrapReplicates: number;
  };
  stationCounts: Record<string, unknown>;
  gateSummary: {
    passedVariables: string[];
    integrateGfsMl2: boolean;
    t2mDecision: 'INTEGRATE' | 'DO_NOT_INTEGRATE';
    windDecision: 'INTEGRATE' | 'DO_NOT_INTEGRATE';
  };
  supportRadiusByVariable: Record<string, { innerKm: number; outerKm: number }>;
  variables: Partial<Record<'t2m' | 'wind', StationM7VariableReport>>;
  sparseUnetComparison?: StationM7UnetComparison | null;
  exploratoryStratifiedT2m?: StationM7StratifiedT2m | null;
  caveats: Record<string, string>;
}
