import { describe, expect, it } from 'vitest';
import type {
  StationEvaluationResponse,
  StationM7EvaluationResponse,
} from '@disaster-globe/shared';
import { STATION_I18N } from '../../near/i18n';
import { M7_I18N, renderM7StationCheckSection } from '../m7StationSection';
import {
  computeScatterBounds,
  projectStationLonLat,
  renderStationCheckSection,
  stationDeltaColor,
} from '../stationCheckView';

function makeMockStationReport(): StationEvaluationResponse {
  return {
    generatedAt: '2026-12-01T14:00:00Z',
    evalElapsedSec: 12.4,
    source: {
      dataset: 'NOAA NCEI Global Historical Climatology Network hourly (GHCNh)',
      bucket: 'https://noaa-ghcnh-pds.s3.amazonaws.com',
      format: 'PSV (by-year)',
      years: [2022, 2023, 2024, 2025, 2026],
      box: '0-30N, 90-130E',
    },
    attribution:
      'Station observations: NOAA NCEI Global Historical Climatology Network hourly (GHCNh) via AWS Open Data (WMO Resolution 40 applies to select international records).',
    preRegisteredDecisionRule: '95% CI excludes 0 in both Vietnam and whole box.',
    localTimeLimitationNote:
      'Test valid times are 00Z and 12Z (07:00 and 19:00 local time ICT in Vietnam), so daily maximum and minimum temperatures are not covered.',
    representativenessNote:
      'Point station observations vs 0.5° grid bilinear interpolation with 6.5 K/km elevation lapse-rate adjustment.',
    elevationLapseRateKPerKm: 6.5,
    bootstrapReplicates: 2000,
    testPeriod: {
      startDate: '2025-07-01',
      endDate: '2026-11-09',
      nDays: 125,
      initCycleUtc: '00Z',
      leadHours: [12, 24, 48, 72, 96, 120],
      validHoursUtc: [0, 12],
      vietnamLocalHours: ['07:00 ICT', '19:00 ICT'],
    },
    trainBaselinePeriod: {
      startDate: '2022-01-01',
      endDate: '2024-12-31',
      nTrainInitDates: 274,
      note: 'Fitted strictly on 2022-2024.',
    },
    stationCounts: {
      candidatesChecked: 443,
      includedT2mBox: 280,
      includedT2mVietnam: 31,
      includedWindBox: 210,
      includedWindVietnam: 7,
      byCountryT2m: { Vietnam: 31 },
      byCountryWind: { Vietnam: 7 },
      vietnamRegionsT2m: { vietnam_north: 15, vietnam_central: 8, vietnam_south: 8 },
      vietnamRegionsWind: { vietnam_north: 2, vietnam_central: 3, vietnam_south: 2 },
    },
    inclusionRule: {
      minTestValidFrac: 0.7,
      minTrainValidFrac: 0.5,
      matchWindowMinutes: 30,
      tempPlausibilityC: [-10, 50],
      windPlausibilityMs: [0, 60],
      rejectedQualityCodes: ['2', '3', '6', '7'],
    },
    vietnamSampleNote: 'Vietnam has 31 temp stations and 7 wind airport stations.',
    variables: {
      t2m: {
        overallByDomain: {
          vietnam: {
            nStations: 31,
            nDays: 125,
            nPairedRawGfs: 19000,
            models: {
              raw_gfs: { n: 19000, rmse: 2.35, mae: 1.8, bias: -0.45, corr: 0.89 },
              station_cal_gfs: { n: 19000, rmse: 1.92, mae: 1.48, bias: 0.04, corr: 0.91 },
              gfs_ml: { n: 19000, rmse: 1.85, mae: 1.42, bias: -0.05, corr: 0.92 },
              ifs: { n: 19000, rmse: 1.72, mae: 1.31, bias: -0.1, corr: 0.93 },
              aifs: { n: 19000, rmse: 1.65, mae: 1.24, bias: -0.08, corr: 0.94 },
              era5_ref: { n: 19000, rmse: 1.41, mae: 1.09, bias: -0.02, corr: 0.95 },
            },
          },
          box: {
            nStations: 280,
            nDays: 125,
            nPairedRawGfs: 170000,
            models: {
              raw_gfs: { n: 170000, rmse: 2.45, mae: 1.9, bias: -0.35, corr: 0.88 },
              station_cal_gfs: { n: 170000, rmse: 2.01, mae: 1.55, bias: 0.02, corr: 0.9 },
              gfs_ml: { n: 170000, rmse: 1.95, mae: 1.5, bias: -0.06, corr: 0.91 },
              era5_ref: { n: 170000, rmse: 1.48, mae: 1.12, bias: -0.01, corr: 0.95 },
            },
          },
        },
        bootstrapByDomain: {
          vietnam: {
            vsRawGfs: {
              gfs_ml: {
                nDays: 125,
                nSamples: 19000,
                rmseModel: 1.85,
                rmseRef: 2.35,
                diff: -0.5,
                ciLow: -0.58,
                ciHigh: -0.42,
                significant: true,
                significantlyBetter: true,
              },
            },
            vsStationCalGfs: {
              gfs_ml: {
                nDays: 125,
                nSamples: 19000,
                rmseModel: 1.85,
                rmseRef: 1.92,
                diff: -0.07,
                ciLow: -0.12,
                ciHigh: -0.02,
                significant: true,
                significantlyBetter: true,
              },
            },
            vsIfs: {
              gfs_ml: {
                nDays: 125,
                nSamples: 19000,
                rmseModel: 1.85,
                rmseRef: 1.72,
                diff: 0.13,
                ciLow: 0.09,
                ciHigh: 0.17,
                significant: true,
                significantlyBetter: false,
              },
            },
            vsAifs: {
              gfs_ml: {
                nDays: 125,
                nSamples: 19000,
                rmseModel: 1.85,
                rmseRef: 1.65,
                diff: 0.2,
                ciLow: 0.16,
                ciHigh: 0.24,
                significant: true,
                significantlyBetter: false,
              },
            },
          },
          box: {
            vsRawGfs: {
              gfs_ml: {
                nDays: 125,
                nSamples: 170000,
                rmseModel: 1.95,
                rmseRef: 2.45,
                diff: -0.5,
                ciLow: -0.56,
                ciHigh: -0.44,
                significant: true,
                significantlyBetter: true,
              },
            },
            vsIfs: {
              gfs_ml: {
                nDays: 125,
                nSamples: 170000,
                rmseModel: 1.95,
                rmseRef: 1.95,
                diff: 0.0,
                ciLow: -0.015,
                ciHigh: 0.015,
                significant: false,
                significantlyBetter: false,
              },
            },
            vsAifs: {
              gfs_ml: {
                nDays: 125,
                nSamples: 170000,
                rmseModel: 1.95,
                rmseRef: 1.84,
                diff: 0.11,
                ciLow: 0.098,
                ciHigh: 0.122,
                significant: true,
                significantlyBetter: false,
              },
            },
          },
        },
        byLead: {
          vietnam: {
            '12': {
              raw_gfs: { n: 3000, rmse: 2.1, mae: 1.6, bias: -0.4, corr: 0.9 },
              gfs_ml: { n: 3000, rmse: 1.6, mae: 1.2, bias: -0.04, corr: 0.93 },
            },
            '72': {
              raw_gfs: { n: 3000, rmse: 2.5, mae: 1.9, bias: -0.5, corr: 0.87 },
              gfs_ml: { n: 3000, rmse: 2.0, mae: 1.5, bias: -0.08, corr: 0.91 },
            },
          },
          box: {},
        },
        decisionRule: {
          closerThanRawGfs: {
            passed: true,
            boxSignificantlyBetter: true,
            vietnamSignificantlyBetter: true,
            boxDiff: -0.5,
            boxCi: [-0.56, -0.44],
            vietnamDiff: -0.5,
            vietnamCi: [-0.58, -0.42],
          },
          closerThanStationCalGfs: {
            passed: false,
            boxSignificantlyBetter: false,
            vietnamSignificantlyBetter: true,
            boxDiff: 0.02,
            boxCi: [-0.01, 0.04],
            vietnamDiff: -0.07,
            vietnamCi: [-0.12, -0.02],
          },
          closerThanStationClim: {
            passed: true,
            boxSignificantlyBetter: true,
            vietnamSignificantlyBetter: true,
            boxDiff: -0.9,
            boxCi: [-1.0, -0.8],
            vietnamDiff: -0.8,
            vietnamCi: [-0.9, -0.7],
          },
        },
        perStation: [
          {
            id: 'VMM00048820',
            name: 'NOIBAI INTL',
            country: 'Vietnam',
            countryCode: 'VM',
            wmoId: '48820',
            icaoId: 'VVNB',
            region: 'vietnam_north',
            isVietnam: true,
            lat: 21.22,
            lon: 105.81,
            elevationM: 12,
            modelElevM: 38,
            landFraction: 1,
            isCoastalOrIsland: false,
            n: 720,
            rmseRawGfs: 2.4,
            rmseGfsMl: 1.8,
            rmseDelta: -0.6,
            rmseStationCal: 1.9,
            rmseIfs: 1.7,
            rmseAifs: 1.6,
            rmseEra5Ref: 1.4,
            biasRawGfs: -0.5,
            biasGfsMl: -0.05,
            corrRawGfs: 0.91,
            corrGfsMl: 0.94,
          },
        ],
        scatterByStation: {
          VMM00048820: {
            obs: [18.5, 22.0, 26.5, 30.2],
            raw_gfs: [17.8, 21.2, 26.0, 29.8],
            gfs_ml: [18.4, 22.1, 26.4, 30.0],
          },
        },
      },
      t2m_raw: {
        overallByDomain: { box: { nStations: 0, nDays: 0, models: {} } },
        bootstrapByDomain: {},
        decisionRule: {
          closerThanRawGfs: {
            passed: false,
            boxSignificantlyBetter: false,
            vietnamSignificantlyBetter: false,
            boxDiff: null,
            boxCi: [null, null],
            vietnamDiff: null,
            vietnamCi: [null, null],
          },
          closerThanStationCalGfs: {
            passed: false,
            boxSignificantlyBetter: false,
            vietnamSignificantlyBetter: false,
            boxDiff: null,
            boxCi: [null, null],
            vietnamDiff: null,
            vietnamCi: [null, null],
          },
          closerThanStationClim: {
            passed: false,
            boxSignificantlyBetter: false,
            vietnamSignificantlyBetter: false,
            boxDiff: null,
            boxCi: [null, null],
            vietnamDiff: null,
            vietnamCi: [null, null],
          },
        },
      },
      wind: {
        overallByDomain: { box: { nStations: 0, nDays: 0, models: {} } },
        bootstrapByDomain: {},
        decisionRule: {
          closerThanRawGfs: {
            passed: false,
            boxSignificantlyBetter: false,
            vietnamSignificantlyBetter: false,
            boxDiff: null,
            boxCi: [null, null],
            vietnamDiff: null,
            vietnamCi: [null, null],
          },
          closerThanStationCalGfs: {
            passed: false,
            boxSignificantlyBetter: false,
            vietnamSignificantlyBetter: false,
            boxDiff: null,
            boxCi: [null, null],
            vietnamDiff: null,
            vietnamCi: [null, null],
          },
          closerThanStationClim: {
            passed: false,
            boxSignificantlyBetter: false,
            vietnamSignificantlyBetter: false,
            boxDiff: null,
            boxCi: [null, null],
            vietnamDiff: null,
            vietnamCi: [null, null],
          },
        },
      },
    },
    operationalArchiveCheck: {
      available: true,
      fixApplied: true,
      validatedCoveragePolicy: 'Applied only at validated 00Z/12Z hours',
      t2m: {
        matchedRuns: 50,
        cycles: ['00Z', '12Z'],
        validHoursUtc: [0, 6, 12, 18],
        validPeriod: ['2026-11-01T00:00Z', '2026-11-28T12:00Z'],
        buckets: {
          trained_exact_00z: {
            box: {
              models: {
                gfs: { n: 1000, rmse: 2.2, mae: 1.7, bias: -0.3, corr: 0.9 },
                gfs_ml: { n: 1000, rmse: 1.85, mae: 1.4, bias: -0.05, corr: 0.92 },
              },
              bootstrapGfsMlVsGfs: {
                nDays: 25,
                nSamples: 1000,
                rmseModel: 1.85,
                rmseRef: 2.2,
                diff: -0.35,
                ciLow: -0.45,
                ciHigh: -0.25,
                significant: true,
                significantlyBetter: true,
              },
            },
            vietnam: { models: {}, bootstrapGfsMlVsGfs: null },
          },
        },
      },
    },
  };
}

describe('Station Check View (Milestone 6)', () => {
  it('projects station coordinates cleanly inside 0-30N, 90-130E', () => {
    const nw = projectStationLonLat(90, 30, 34, 12, 400, 240);
    const se = projectStationLonLat(130, 0, 34, 12, 400, 240);
    const mid = projectStationLonLat(110, 15, 34, 12, 400, 240);
    expect(nw).toEqual({ x: 34, y: 12 });
    expect(se).toEqual({ x: 434, y: 252 });
    expect(mid).toEqual({ x: 234, y: 132 });
  });

  it('colors negative delta green/teal, near-zero slate, and positive delta amber/red', () => {
    expect(stationDeltaColor(null, 1.0)).toBe('#64748b');
    expect(stationDeltaColor(0.01, 1.0)).toBe('#94a3b8');
    const neg = stationDeltaColor(-0.8, 1.0);
    const pos = stationDeltaColor(0.8, 1.0);
    expect(neg).not.toBe(pos);
    expect(neg.startsWith('rgb(')).toBe(true);
    expect(pos.startsWith('rgb(')).toBe(true);
  });

  it('filters nulls and pads scatter bounds cleanly', () => {
    const res = computeScatterBounds([20, null, 30], [21, 25, 29]);
    expect(res.pairs).toEqual([
      { obs: 20, fcst: 21 },
      { obs: 30, fcst: 29 },
    ]);
    expect(res.min).toBeLessThan(20);
    expect(res.max).toBeGreaterThan(30);
  });

  it('enforces honest "closer to station observations" wording and never says "more accurate"', () => {
    for (const loc of ['en', 'vi'] as const) {
      const serialized = JSON.stringify(STATION_I18N[loc]).toLowerCase();
      expect(serialized).not.toContain('more accurate');
      expect(serialized).not.toContain('chính xác hơn');
    }
    expect(STATION_I18N.en.decisionVsRawPass.toLowerCase()).toContain('closer to station observations');
  });

  it('renders accessible SVG map, scatter, caveats, and zero external links in EN and VI', () => {
    const report = makeMockStationReport();
    for (const locale of ['en', 'vi'] as const) {
      const html = renderStationCheckSection(report, locale, {
        variable: 't2m',
        domain: 'vietnam',
        selectedStationId: 'VMM00048820',
        scatterModel: 'gfs_ml',
      });
      expect(html).toContain('data-station-id="VMM00048820"');
      expect(html).toContain('tabindex="0"');
      expect(html).toContain('role="button"');
      expect(html).toContain(locale === 'en' ? '07:00 and 19:00' : '07:00 và 19:00');
      expect(html).toContain('NOIBAI INTL');
      expect(html).toContain('st-paired-nwp-box');
      expect(html).toContain('GFS-ML − IFS');
      expect(html).toContain('GFS-ML − AIFS');
      expect(html).toContain(
        locale === 'en'
          ? 'not independent of surface observations'
          : 'không độc lập với quan trắc bề mặt',
      );
      expect(html).toContain(
        locale === 'en'
          ? 'must not be used for storm hazard communication'
          : 'không dùng gió GFS-ML cho truyền thông cảnh báo bão',
      );
      expect(html).toContain(
        locale === 'en' ? 'switched off by design' : 'cố ý tắt theo thiết kế',
      );
      expect(html).toContain(STATION_I18N[locale].validatedOnlyBadge);
      expect(html.toLowerCase()).not.toContain('<a ');
      expect(html.toLowerCase()).not.toContain('target="_blank"');
      expect(html.toLowerCase()).not.toContain('window.open');
      expect(html.toLowerCase()).not.toContain('more accurate');
      expect(html.toLowerCase()).not.toContain('chính xác hơn');
    }
  });

  it('renders Milestone 7 station-trained S1/S2 section, charts, gate badges, and caveats in EN and VI with zero external links', () => {
    expect(Object.keys(M7_I18N.vi).sort()).toEqual(Object.keys(M7_I18N.en).sort());
    const ci = {
      point: -0.35,
      ci95Low: -0.39,
      ci95High: -0.28,
      nDays: 125,
      nSpatialBlocks: 5,
      nPairs: 1400000,
      excludesZeroBelow: true,
      excludesZeroAbove: false,
      widerSource: 'spatial_blocks',
    };
    const metric = { rmse: 1.82, mae: 1.36, bias: -0.1, n: 1000 };
    const domEval = {
      scenario: 'S2' as const,
      nStations: 406,
      nDays: 125,
      nPairs: 1400060,
      models: {
        raw_gfs: { rmse: 2.17, mae: 1.67, bias: -0.66, n: 1400060 },
        gfs_ml_v1: { rmse: 2.01, mae: 1.52, bias: -0.28, n: 1400060 },
        station_cal_gfs: { rmse: 1.66, mae: 1.21, bias: -0.01, n: 1400060 },
        idw_spatial: { rmse: 2.01, mae: 1.52, bias: -0.06, n: 1400060 },
        m7_lgbm: metric,
      },
      pairedBootstrapCIs: {
        m7_minus_raw_gfs: ci,
        m7_minus_gfs_ml_v1: ci,
        m7_minus_idw_spatial: ci,
        m7_minus_station_cal_gfs: ci,
      },
      commonSample00Z: {
        ifs: {
          refMetrics: { rmse: 1.61, mae: 1.2, bias: 0.0, n: 227590 },
          rawGfsOnCommon: { rmse: 1.88, mae: 1.4, bias: -0.4, n: 227590 },
          gfsMlV1OnCommon: { rmse: 1.63, mae: 1.22, bias: -0.1, n: 227590 },
          m7OnCommon: { rmse: 1.67, mae: 1.25, bias: -0.1, n: 227590 },
          m7MinusRefCi: { ...ci, point: 0.06, ci95Low: 0.03, ci95High: 0.09, excludesZeroBelow: false, excludesZeroAbove: true },
        },
      },
    };
    const mockM7: StationM7EvaluationResponse = {
      generatedAt: '2026-12-02T09:56:00Z',
      milestone: 'M7',
      modelId: 'gfs_ml2',
      modelLabel: 'GFS-ML v2 (Station-Trained)',
      source: 'NOAA NCEI GHCNh v1.1',
      attribution: 'NOAA NCEI GHCNh',
      splits: {
        train: '2022-01-01..2024-12-24',
        val: '2025-01-01..2025-06-22',
        test: '2025-07-01..2026-11-09',
        leakageGapDays: 5,
        spatialBlocks: 5,
        spatialBufferKm: 100,
        bootstrapReplicates: 2000,
      },
      stationCounts: {},
      gateSummary: {
        passedVariables: ['t2m'],
        integrateGfsMl2: true,
        t2mDecision: 'INTEGRATE',
        windDecision: 'DO_NOT_INTEGRATE',
      },
      supportRadiusByVariable: { t2m: { innerKm: 300, outerKm: 500 } },
      variables: {
        t2m: {
          featureNames: ['gfs_t2m_c', 'gfs_rh2m_pct'],
          useCycleFeature: false,
          s1: { box: { ...domEval, scenario: 'S1' }, vietnam: { ...domEval, scenario: 'S1', nStations: 32 } },
          s2: { box: domEval, vietnam: { ...domEval, nStations: 32 } },
          gate: { passed: true, decision: 'INTEGRATE', checks: { noVetoTriggered: true }, vetoFailures: [] },
          supportRadiusKm: { innerKm: 300, outerKm: 500 },
          diagnostics: {
            byLocalSolarHour3h: [
              {
                label: '12-15',
                hourMid: 13.5,
                box: { raw_gfs: metric, gfs_ml_v1: metric, idw_spatial: metric, m7_lgbm: metric },
                vietnam: { raw_gfs: metric, gfs_ml_v1: metric, idw_spatial: metric, m7_lgbm: metric },
              },
            ],
            byDistanceToNearestTrainKm: [
              {
                label: '100-150 km',
                minKm: 100,
                maxKm: 150,
                nStations: 9,
                nPairs: 10000,
                raw_gfs: metric,
                gfs_ml_v1: metric,
                idw_spatial: metric,
                m7_lgbm: metric,
                m7MinusRawRmse: -0.42,
              },
            ],
            featureImportance: [{ feature: 'gfs_rh2m_pct', gainPct: 14.4 }],
            perStationS2: [
              {
                id: 'VMM00048820',
                name: 'NOIBAI INTL',
                country: 'Vietnam',
                isVietnam: true,
                region: 'vietnam_north',
                lat: 21.22,
                lon: 105.8,
                blockId: 2,
                distNearestTrainKm: 185,
                nPairs: 3200,
                rawRmse: 1.95,
                v1Rmse: 1.8,
                idwRmse: 1.88,
                m7Rmse: 1.69,
                deltaVsRaw: -0.26,
                deltaVsV1: -0.11,
              },
            ],
          },
          operational30dCheck: { available: false },
        },
      },
      exploratoryStratifiedT2m: {
        exploratory: true,
        statusNote: 'Exploratory post-hoc check.',
        generatedAt: '2026-12-02T12:15:00Z',
        variable: 't2m',
        scenario: 'S2',
        bootstrapMethod: 'dual',
        v1DomainVerdict: {
          boxInsideV1Domain: 'indistinguishable_ci_includes_zero',
          vietnamInsideV1Domain: 'indistinguishable_ci_includes_zero',
          v2BeatsV1InsideV1Domain: false,
          boxDeltaM7MinusV1: {
            point: 0.088,
            ci95Low: -0.004,
            ci95High: 0.157,
            dayCi95Low: 0.072,
            dayCi95High: 0.104,
            spatialCi95Low: -0.004,
            spatialCi95High: 0.157,
            widerSource: 'spatial_blocks',
          },
          vietnamDeltaM7MinusV1: {
            point: 0.191,
            ci95Low: -0.032,
            ci95High: 0.221,
            dayCi95Low: 0.162,
            dayCi95High: 0.221,
            spatialCi95Low: -0.032,
            spatialCi95High: 0.208,
            widerSource: 'spatial_blocks',
          },
          v1CloserWithWiderCiExcludingZeroSlices: [],
          plainSummary: 'Exploratory summary',
          futureOptionsIfV1StrongerInDomain: ['Valid-hour routing'],
        },
        byV1Activity: {
          v1_fully_active: {
            box: {
              nPairs: 455109,
              nStations: 406,
              nDays: 125,
              models: { raw_gfs: metric, gfs_ml_v1: metric, m7_lgbm: metric },
              pairedBootstrapCIs: { m7_minus_v1: { ...ci, point: 0.088, ci95Low: -0.004, ci95High: 0.157, excludesZeroBelow: false } },
            },
            vietnam: {
              nPairs: 33082,
              nStations: 32,
              nDays: 125,
              models: { raw_gfs: metric, gfs_ml_v1: metric, m7_lgbm: metric },
              pairedBootstrapCIs: { m7_minus_v1: { ...ci, point: 0.191, ci95Low: -0.032, ci95High: 0.221, excludesZeroBelow: false } },
            },
          },
          v1_partly_or_fully_off: {
            box: {
              nPairs: 944951,
              nStations: 406,
              nDays: 125,
              models: { raw_gfs: metric, gfs_ml_v1: metric, m7_lgbm: metric },
              pairedBootstrapCIs: { m7_minus_v1: ci },
            },
            vietnam: {
              nPairs: 71099,
              nStations: 32,
              nDays: 125,
              models: { raw_gfs: metric, gfs_ml_v1: metric, m7_lgbm: metric },
              pairedBootstrapCIs: { m7_minus_v1: ci },
            },
          },
        },
        byV1Substratum: {},
        byCycleUtc: {},
        byValidHourUtc: {},
      },
      caveats: {},
    };

    for (const locale of ['en', 'vi'] as const) {
      const html = renderM7StationCheckSection(mockM7, locale, { variable: 't2m', domain: 'box' });
      expect(html).toContain('m7-station-section');
      expect(html).toContain('m7-stratified-box');
      expect(html).toContain(M7_I18N[locale].stratBadge);
      expect(html).toContain(M7_I18N[locale].gateT2mPass);
      expect(html).toContain(M7_I18N[locale].gateWindFail.replace(/&/g, '&amp;'));
      expect(html).toContain('300–500 km');
      expect(html.toLowerCase()).not.toContain('<a ');
      expect(html.toLowerCase()).not.toContain('target="_blank"');
      expect(html.toLowerCase()).not.toContain('window.open');
      expect(html.toLowerCase()).not.toContain('more accurate');
      expect(html.toLowerCase()).not.toContain('chính xác hơn');
    }
  });
});
