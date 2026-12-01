export const WEATHER_VARIABLES = ['wind', 'temp', 'clouds', 'precip', 'pressure'] as const;

export type WeatherVariable = (typeof WEATHER_VARIABLES)[number];

export const WEATHER_MODELS = ['gfs', 'ifs', 'aifs', 'gfs_ml'] as const;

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
