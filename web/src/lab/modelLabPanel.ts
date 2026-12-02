import {
  WEATHER_MODELS,
  WEATHER_MODEL_CATALOG,
  type BootstrapDiffStats,
  type CycloneVerificationResponse,
  type DriftMonitorResponse,
  type StationEvalDomain,
  type StationEvalVariable,
  type StationEvaluationResponse,
  type StationM7EvaluationResponse,
  type TrainingEvalRegion,
  type TrainingReportResponse,
  type TrainingTargetVariable,
  type VerificationRegion,
  type VerificationSummaryResponse,
  type VerificationVariable,
} from '@disaster-globe/shared';
import {
  fetchCycloneVerification,
  fetchDriftMonitor,
  fetchStationEvaluation,
  fetchStationM7Evaluation,
  fetchTrainingReport,
  fetchVerificationSummary,
} from '../api';
import { escapeHtml } from '../globeConfig';
import { APP_I18N, localizeServerTruthLabel } from '../i18n';
import { TRAINING_I18N, type NearLocale } from '../near/i18n';
import { renderM7StationCheckSection, type M7StationViewState } from './m7StationSection';
import {
  renderStationCheckSection,
  type StationCheckViewState,
  type StationScatterModelKey,
} from './stationCheckView';

function formatShortPeriod(
  startIso: string | null,
  endIso: string | null,
  locale: NearLocale,
): string {
  if (!startIso && !endIso) return APP_I18N[locale].labNoScoredPeriod;
  const s = startIso ? `${startIso.slice(0, 10)} ${startIso.slice(11, 16)}Z` : '—';
  const e = endIso ? `${endIso.slice(0, 10)} ${endIso.slice(11, 16)}Z` : '—';
  return s === e ? s : `${s} → ${e}`;
}

interface LineSeriesInput {
  label: string;
  color: string;
  dashed?: boolean;
  points: Array<{ x: number; y: number }>;
}

/**
 * Lightweight pure SVG line chart (zero external deps, zero per-frame work).
 */
function renderSvgLineChart(options: {
  title: string;
  yUnit: string;
  series: LineSeriesInput[];
  emptyText: string;
  zeroLine?: boolean;
  minYFloor?: number;
}): string {
  const W = 440;
  const H = 195;
  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allPts = options.series.flatMap((s) => s.points);
  if (allPts.length === 0) {
    return `
      <div class="lab-chart-card">
        <div class="lab-chart-title">${escapeHtml(options.title)}</div>
        <div class="lab-empty-chart">${escapeHtml(options.emptyText)}</div>
      </div>
    `;
  }

  const xs = Array.from(new Set(allPts.map((p) => p.x))).sort((a, b) => a - b);
  const minX = xs[0];
  const maxX = xs.length > 1 ? xs[xs.length - 1] : minX + 24;
  const xSpan = Math.max(1, maxX - minX);

  let minY = Math.min(...allPts.map((p) => p.y));
  let maxY = Math.max(...allPts.map((p) => p.y));
  if (options.zeroLine) {
    minY = Math.min(minY, 0);
    maxY = Math.max(maxY, 0.2);
  }
  if (options.minYFloor !== undefined) {
    minY = Math.min(minY, options.minYFloor);
  }
  const yPad = Math.max(0.05, (maxY - minY) * 0.14);
  minY = options.minYFloor !== undefined ? Math.max(options.minYFloor, minY - yPad * 0.2) : minY - yPad;
  maxY = maxY + yPad;
  const ySpan = Math.max(1e-4, maxY - minY);

  const sx = (x: number) => padL + ((x - minX) / xSpan) * plotW;
  const sy = (y: number) => padT + plotH - ((y - minY) / ySpan) * plotH;

  // Horizontal grid + ticks (4 divisions)
  const gridLines: string[] = [];
  for (let i = 0; i <= 4; i++) {
    const val = minY + (ySpan * i) / 4;
    const py = sy(val);
    gridLines.push(
      `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>`,
      `<text x="${padL - 6}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="10">${val.toFixed(val >= 10 ? 1 : 2)}</text>`,
    );
  }

  // Zero reference line (for skill score)
  let zeroRefSvg = '';
  if (options.zeroLine && minY <= 0 && maxY >= 0) {
    const zy = sy(0);
    zeroRefSvg = `<line x1="${padL}" y1="${zy.toFixed(1)}" x2="${W - padR}" y2="${zy.toFixed(1)}" stroke="rgba(248,250,252,0.45)" stroke-dasharray="4 3" stroke-width="1"/>`;
  }

  // X ticks (up to 7 evenly spaced labels)
  const xTickStep = Math.max(1, Math.ceil(xs.length / 7));
  const xTicksSvg = xs
    .filter((_, idx) => idx % xTickStep === 0 || idx === xs.length - 1)
    .map((xv) => {
      const px = sx(xv);
      return `<text x="${px.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="#94a3b8" font-size="10">+${xv}h</text>`;
    })
    .join('');

  const pathsSvg = options.series
    .map((s) => {
      if (s.points.length === 0) return '';
      const sorted = [...s.points].sort((a, b) => a.x - b.x);
      const d = sorted
        .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
        .join(' ');
      const dashAttr = s.dashed ? 'stroke-dasharray="5 4"' : '';
      const dots = s.dashed
        ? ''
        : sorted
            .map(
              (p) =>
                `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3" fill="${s.color}"><title>${escapeHtml(s.label)} +${p.x}h: ${p.y.toFixed(3)} ${escapeHtml(options.yUnit)}</title></circle>`,
            )
            .join('');
      return `
        <path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.dashed ? 1.5 : 2.2}" ${dashAttr} stroke-linejoin="round" stroke-linecap="round"/>
        ${dots}
      `;
    })
    .join('');

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(options.title)}</span>
        <span class="lab-chart-unit">${escapeHtml(options.yUnit)}</span>
      </div>
      <svg class="lab-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(options.title)}">
        ${gridLines.join('')}
        ${zeroRefSvg}
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" stroke-width="1"/>
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" stroke-width="1"/>
        ${xTicksSvg}
        ${pathsSvg}
      </svg>
    </div>
  `;
}

/**
 * Lightweight pure SVG grouped bar chart for mean cyclone track error (km) per lead time per model.
 */
function renderCycloneBarChart(
  data: CycloneVerificationResponse | null,
  locale: NearLocale,
): string {
  const s = APP_I18N[locale];
  const W = 440;
  const H = 195;
  const padL = 48;
  const padR = 14;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const activeSeries = (data?.series ?? []).filter((sr) => sr.points.length > 0);
  if (!data || activeSeries.length === 0) {
    const trackedCount = data?.trackedStorms.length ?? 0;
    const note =
      trackedCount > 0 ? s.labCycloneEmptyTracked(trackedCount) : s.labCycloneEmptyNone;
    return `
      <div class="lab-chart-card">
        <div class="lab-chart-header">
          <span class="lab-chart-title">${escapeHtml(s.labCycloneChartTitle)}</span>
          <span class="lab-chart-unit">km</span>
        </div>
        <div class="lab-empty-chart">${escapeHtml(note)}</div>
      </div>
    `;
  }

  const leads = Array.from(
    new Set(activeSeries.flatMap((s) => s.points.map((p) => p.leadHour))),
  ).sort((a, b) => a - b);

  const maxErr = Math.max(
    50,
    ...activeSeries.flatMap((s) => s.points.map((p) => p.meanErrorKm)),
  ) * 1.15;

  const sy = (val: number) => padT + plotH - (val / maxErr) * plotH;

  const gridLines: string[] = [];
  for (let i = 0; i <= 4; i++) {
    const val = (maxErr * i) / 4;
    const py = sy(val);
    gridLines.push(
      `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>`,
      `<text x="${padL - 6}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="10">${Math.round(val)}</text>`,
    );
  }

  const groupW = plotW / Math.max(1, leads.length);
  const barGap = 3;
  const usableGroupW = Math.min(groupW * 0.78, 54);
  const barW = Math.max(5, (usableGroupW - barGap * (activeSeries.length - 1)) / activeSeries.length);

  const barsSvg: string[] = [];
  const xLabelsSvg: string[] = [];

  const labelStride = leads.length > 9 ? 2 : 1;

  leads.forEach((lh, gIdx) => {
    const groupCenterX = padL + groupW * (gIdx + 0.5);
    const totalW = barW * activeSeries.length + barGap * (activeSeries.length - 1);
    const startX = groupCenterX - totalW / 2;

    if (gIdx % labelStride === 0 || gIdx === leads.length - 1) {
      xLabelsSvg.push(
        `<text x="${groupCenterX.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="#94a3b8" font-size="10">+${lh}h</text>`,
      );
    }

    activeSeries.forEach((s, sIdx) => {
      const pt = s.points.find((p) => p.leadHour === lh);
      if (!pt) return;
      const bx = startX + sIdx * (barW + barGap);
      const by = sy(pt.meanErrorKm);
      const bh = Math.max(2, padT + plotH - by);
      barsSvg.push(
        `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${s.color}" opacity="0.92"><title>${escapeHtml(s.shortLabel)} +${lh}h: ${pt.meanErrorKm.toFixed(1)} km (n=${pt.n}, ${pt.nStorms} storms)</title></rect>`,
      );
    });
  });

  const truthLevelText =
    data.truthLevel === 'final' ? s.trTruthLevelFinal : s.trTruthLevelProvisional;

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(s.labCycloneChartTitle)}</span>
        <span class="lab-chart-unit">km (${escapeHtml(truthLevelText)})</span>
      </div>
      <svg class="lab-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(s.labCycloneChartTitle)}">
        ${gridLines.join('')}
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" stroke-width="1"/>
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" stroke-width="1"/>
        ${xLabelsSvg.join('')}
        ${barsSvg.join('')}
      </svg>
    </div>
  `;
}

const TRAIN_MODEL_LABELS: Record<string, { label: string; color: string }> = {
  raw_gfs: { label: 'Raw GFS', color: '#38bdf8' },
  clim_bias: { label: 'Clim Bias', color: '#94a3b8' },
  lightgbm: { label: 'LightGBM', color: '#22d3ee' },
  cnn: { label: 'U-Net CNN (Raw)', color: '#c084fc' },
  cnn_guarded: { label: 'GFS-ML (Guarded)', color: '#34d399' },
  ifs: { label: 'ECMWF IFS', color: '#a78bfa' },
  aifs: { label: 'ECMWF AIFS', color: '#fbbf24' },
};

const TRAIN_MODEL_ORDER = [
  'raw_gfs',
  'clim_bias',
  'lightgbm',
  'cnn',
  'cnn_guarded',
  'ifs',
  'aifs',
] as const;

function fmtNum(val: number | null | undefined, digits = 3, signed = false): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const s = val.toFixed(digits);
  return signed && val > 0 ? `+${s}` : s;
}

function fmtCiCell(ci: BootstrapDiffStats | undefined): string {
  if (!ci || ci.diff === null || ci.ciLow === null || ci.ciHigh === null) {
    return '<span class="tr-muted">—</span>';
  }
  const star = ci.significant ? '★ ' : '';
  const cls = ci.significantlyBetter
    ? 'tr-sig-good'
    : ci.significant && ci.diff > 0
      ? 'tr-sig-bad'
      : 'tr-sig-neutral';
  const main = `${star}${fmtNum(ci.diff, 3, true)}`;
  const range = `[${fmtNum(ci.ciLow, 3, true)}, ${fmtNum(ci.ciHigh, 3, true)}]`;
  return `<span class="${cls}">${escapeHtml(main)}</span><span class="tr-ci-sub">${escapeHtml(range)}</span>`;
}

/** Diverging blue -> slate -> red color for raw GFS mean error heatmap */
function divergingHeatColor(val: number, maxAbs: number): string {
  const t = Math.max(-1, Math.min(1, val / Math.max(maxAbs, 1e-4)));
  const mag = Math.abs(t);
  if (t < 0) {
    // Blue for cold/weak GFS bias
    const r = Math.round(30 + (1 - mag) * 20);
    const g = Math.round(64 + mag * 100);
    const b = Math.round(115 + mag * 140);
    return `rgb(${r},${g},${b})`;
  }
  // Red/amber for warm/strong GFS bias
  const r = Math.round(70 + mag * 175);
  const g = Math.round(62 + (1 - mag) * 40 + mag * 18);
  const b = Math.round(74 * (1 - mag) + 28);
  return `rgb(${r},${g},${b})`;
}

function renderLearningCurvesSvg(
  report: TrainingReportResponse,
  variable: TrainingTargetVariable,
  title: string,
  locale: NearLocale,
): string {
  const s = APP_I18N[locale];
  const unit = variable === 't2m' ? '°C' : 'm/s';
  const lgbCurve = report.modelsMeta.lightgbm.learningCurve?.[variable];
  const cnnCurve = report.modelsMeta.cnn.learningCurve ?? [];

  const lgbTrain = lgbCurve?.train ?? [];
  const lgbVal = lgbCurve?.val ?? [];

  const renderMiniCurve = (
    subTitle: string,
    xLabelPrefix: string,
    trainPts: Array<{ x: number; y: number }>,
    valPts: Array<{ x: number; y: number }>,
    valColor: string,
  ): string => {
    const W = 440;
    const H = 152;
    const padL = 44;
    const padR = 14;
    const padT = 14;
    const padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const all = [...trainPts, ...valPts];
    if (all.length === 0) {
      return `<div class="lab-empty-chart">${escapeHtml(s.trNoLearningCurve(subTitle))}</div>`;
    }

    const minX = Math.min(...all.map((p) => p.x));
    const maxX = Math.max(minX + 1, ...all.map((p) => p.x));
    const minYRaw = Math.min(...all.map((p) => p.y));
    const maxYRaw = Math.max(...all.map((p) => p.y));
    const yPad = Math.max(0.02, (maxYRaw - minYRaw) * 0.14);
    const minY = Math.max(0, minYRaw - yPad);
    const maxY = maxYRaw + yPad;
    const ySpan = Math.max(1e-4, maxY - minY);

    const sx = (x: number) => padL + ((x - minX) / (maxX - minX)) * plotW;
    const sy = (y: number) => padT + plotH - ((y - minY) / ySpan) * plotH;

    const grid: string[] = [];
    for (let i = 0; i <= 3; i++) {
      const yv = minY + (ySpan * i) / 3;
      const py = sy(yv);
      grid.push(
        `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>`,
        `<text x="${padL - 5}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9.5">${yv.toFixed(2)}</text>`,
      );
    }

    const toPath = (pts: Array<{ x: number; y: number }>) =>
      pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');

    const xTicks = [minX, Math.round((minX + maxX) / 2), maxX];
    const xSvg = xTicks
      .map(
        (xv) =>
          `<text x="${sx(xv).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${escapeHtml(xLabelPrefix)}${xv}</text>`,
      )
      .join('');

    return `
      <div class="tr-subchart">
        <div class="tr-subchart-hdr">
          <span>${escapeHtml(subTitle)}</span>
          <span class="tr-curve-legend">
            <span><i style="background:#94a3b8"></i>${escapeHtml(s.trTrainLegend)}</span>
            <span><i style="background:${valColor}"></i>${escapeHtml(s.trValLegend)}</span>
          </span>
        </div>
        <svg class="lab-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(subTitle)}">
          ${grid.join('')}
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.32)" stroke-width="1"/>
          <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.32)" stroke-width="1"/>
          ${xSvg}
          ${trainPts.length > 0 ? `<path d="${toPath(trainPts)}" fill="none" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4 3"/>` : ''}
          ${valPts.length > 0 ? `<path d="${toPath(valPts)}" fill="none" stroke="${valColor}" stroke-width="2.1"/>` : ''}
        </svg>
      </div>
    `;
  };

  const lgbHtml = renderMiniCurve(
    s.trLgbCurveTitle(unit),
    'iter ',
    lgbTrain.map((p) => ({ x: p.step, y: p.rmse })),
    lgbVal.map((p) => ({ x: p.step, y: p.rmse })),
    '#34d399',
  );

  const cnnHtml = renderMiniCurve(
    s.trCnnCurveTitle(unit),
    'ep ',
    cnnCurve.map((p) => ({ x: p.epoch, y: variable === 't2m' ? p.trainT2mRmse : p.trainWindRmse })),
    cnnCurve.map((p) => ({ x: p.epoch, y: variable === 't2m' ? p.valT2mRmse : p.valWindRmse })),
    '#c084fc',
  );

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(title)}</span>
        <span class="lab-chart-unit">${escapeHtml(unit)}</span>
      </div>
      ${lgbHtml}
      ${cnnHtml}
    </div>
  `;
}

function renderFeatureImportanceSvg(
  report: TrainingReportResponse,
  variable: TrainingTargetVariable,
  title: string,
  locale: NearLocale,
): string {
  const s = APP_I18N[locale];
  const items = (report.modelsMeta.lightgbm.featureImportance?.[variable] ?? []).slice(0, 10);
  if (items.length === 0) {
    return '';
  }
  const W = 440;
  const rowH = 19;
  const padL = 132;
  const padR = 44;
  const padT = 8;
  const H = padT + items.length * rowH + 6;
  const plotW = W - padL - padR;
  const maxPct = Math.max(5, ...items.map((it) => it.gainPct));

  const rowsSvg = items
    .map((it, idx) => {
      const y = padT + idx * rowH;
      const bw = Math.max(2, (it.gainPct / maxPct) * plotW);
      return `
        <text x="${padL - 6}" y="${(y + 12).toFixed(1)}" text-anchor="end" fill="#cbd5e1" font-size="10">${escapeHtml(it.feature)}</text>
        <rect x="${padL}" y="${(y + 3).toFixed(1)}" width="${bw.toFixed(1)}" height="11" rx="2.5" fill="#34d399" opacity="0.88">
          <title>${escapeHtml(it.feature)}: ${it.gainPct.toFixed(1)}% (${it.splits})</title>
        </rect>
        <text x="${(padL + bw + 5).toFixed(1)}" y="${(y + 12).toFixed(1)}" fill="#94a3b8" font-size="9.5">${it.gainPct.toFixed(1)}%</text>
      `;
    })
    .join('');

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(title)}</span>
        <span class="lab-chart-unit">${escapeHtml(s.trTopFeatures(items.length))}</span>
      </div>
      <svg class="lab-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(title)}">
        ${rowsSvg}
      </svg>
    </div>
  `;
}

function renderRawGfsErrorMapSvg(
  report: TrainingReportResponse,
  variable: TrainingTargetVariable,
  title: string,
  caption: string,
): string {
  const errMap = report.test.rawGfsMeanErrorMap;
  if (!errMap || errMap.lats.length === 0 || errMap.lons.length === 0) return '';
  const grid = variable === 't2m' ? errMap.t2mBiasC : errMap.windBiasMs;
  const unit = variable === 't2m' ? '°C' : 'm/s';
  const rows = grid.length;
  const cols = grid[0]?.length ?? 0;
  if (rows === 0 || cols === 0) return '';

  let maxAbs = variable === 't2m' ? 1.5 : 1.0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const a = Math.abs(grid[r][c] ?? 0);
      if (a > maxAbs) maxAbs = a;
    }
  }
  maxAbs = Math.ceil(maxAbs * 2) / 2;

  const W = 440;
  const padL = 38;
  const padR = 14;
  const padT = 10;
  const padB = 34;
  const cellW = (W - padL - padR) / cols;
  const cellH = cellW * 0.78;
  const plotH = cellH * rows;
  const H = Math.round(padT + plotH + padB);

  const cells: string[] = [];
  for (let r = 0; r < rows; r++) {
    const lat = errMap.lats[r];
    for (let c = 0; c < cols; c++) {
      const lon = errMap.lons[c];
      const val = grid[r][c] ?? 0;
      const fill = divergingHeatColor(val, maxAbs);
      cells.push(
        `<rect x="${(padL + c * cellW).toFixed(1)}" y="${(padT + r * cellH).toFixed(1)}" width="${(cellW + 0.4).toFixed(1)}" height="${(cellH + 0.4).toFixed(1)}" fill="${fill}"><title>${lat}°N, ${lon}°E: ${val >= 0 ? '+' : ''}${val.toFixed(2)} ${unit}</title></rect>`,
      );
    }
  }

  // Lat ticks: top (30°N), mid (15°N), bottom (0°N)
  const latTicks = [
    { y: padT + 4, label: `${errMap.lats[0]}°N` },
    { y: padT + plotH / 2 + 3, label: `${errMap.lats[Math.floor(rows / 2)]}°N` },
    { y: padT + plotH, label: `${errMap.lats[rows - 1]}°N` },
  ];
  const lonTicks = [
    { x: padL, label: `${errMap.lons[0]}°E`, anchor: 'start' },
    { x: padL + (cols * cellW) / 2, label: `${errMap.lons[Math.floor(cols / 2)]}°E`, anchor: 'middle' },
    { x: padL + cols * cellW, label: `${errMap.lons[cols - 1]}°E`, anchor: 'end' },
  ];

  const tickSvg = [
    ...latTicks.map(
      (t) => `<text x="${padL - 5}" y="${t.y.toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9.5">${t.label}</text>`,
    ),
    ...lonTicks.map(
      (t) => `<text x="${t.x.toFixed(1)}" y="${(padT + plotH + 13).toFixed(1)}" text-anchor="${t.anchor}" fill="#94a3b8" font-size="9.5">${t.label}</text>`,
    ),
  ].join('');

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(title)}</span>
        <span class="lab-chart-unit">±${maxAbs.toFixed(1)} ${escapeHtml(unit)}</span>
      </div>
      <svg class="lab-svg tr-heat-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(title)}">
        ${cells.join('')}
        <rect x="${padL}" y="${padT}" width="${(cols * cellW).toFixed(1)}" height="${plotH.toFixed(1)}" fill="none" stroke="rgba(148,163,184,0.38)" stroke-width="1"/>
        ${tickSvg}
      </svg>
      <div class="tr-heat-scale">
        <span>−${maxAbs.toFixed(1)} ${escapeHtml(unit)}</span>
        <div class="tr-heat-bar"></div>
        <span>+${maxAbs.toFixed(1)} ${escapeHtml(unit)}</span>
      </div>
      <p class="lab-caveat">${escapeHtml(caption)}</p>
    </div>
  `;
}

function renderTrainingReportSection(
  report: TrainingReportResponse | null,
  locale: NearLocale,
  variable: TrainingTargetVariable,
  region: TrainingEvalRegion,
): string {
  const t = TRAINING_I18N[locale];
  const s = APP_I18N[locale];
  const modelName = (m: string): string =>
    s.trModelLabels[m] ?? TRAIN_MODEL_LABELS[m]?.label ?? m;

  if (!report) {
    return `
      <section class="training-report-section" id="training-report-section" aria-label="${escapeHtml(t.sectionTitle)}">
        <div class="tr-header">
          <h3 class="tr-title">${escapeHtml(t.sectionTitle)}</h3>
          <p class="lab-caveat">${escapeHtml(t.sectionSubtitle)}</p>
        </div>
        <div class="lab-empty-chart">${escapeHtml(t.notAvailable)}</div>
      </section>
    `;
  }

  const gate = report.gate;
  const prodLabel =
    gate.selectedProductionModel === 'cnn' && report.stormGuard
      ? 'GFS-ML (U-Net CNN)'
      : gate.selectedProductionModel
        ? modelName(gate.selectedProductionModel)
        : '';
  const gateBadgeHtml = gate.passed
    ? `<span class="gate-badge is-pass">${escapeHtml(t.gatePassed(prodLabel))}</span>`
    : `<span class="gate-badge is-fail">${escapeHtml(t.gateFailed)}</span>`;

  const rationaleText =
    locale === 'vi'
      ? gate.passed
        ? s.trGateRationalePassVi(prodLabel)
        : s.trGateRationaleFailVi
      : gate.rationale;

  const reanalysisNoteText = t.era5ReanalysisCaveat;

  const varEval = report.test.byVariable[variable];
  const overall = varEval?.overallByRegion?.[region] ?? {};
  const ciVsGfs = varEval?.bootstrapVsRawGfs?.[region] ?? {};
  const ciVsClim = varEval?.bootstrapVsClimBias?.[region] ?? {};
  const extremes = varEval?.extremesTop5 ?? {};
  const unit = variable === 't2m' ? '°C' : 'm/s';

  const tableRowsHtml = TRAIN_MODEL_ORDER.filter((m) => overall[m] && overall[m].n > 0)
    .map((m) => {
      const meta = TRAIN_MODEL_LABELS[m] ?? { label: m, color: '#cbd5e1' };
      const st = overall[m];
      const ext = extremes[m];
      const isSelected =
        gate.passed &&
        (m === 'cnn_guarded' || (gate.selectedProductionModel === m && !overall.cnn_guarded));
      return `
        <tr class="${isSelected ? 'tr-row-selected' : ''}">
          <th>
            <span class="tr-model-cell">
              <span class="model-dot" style="background:${meta.color}"></span>
              <span>${escapeHtml(modelName(m))}</span>
            </span>
          </th>
          <td>${fmtNum(st.rmse, 3)}</td>
          <td>${fmtNum(st.mae, 3)}</td>
          <td>${fmtNum(st.bias, 3, true)}</td>
          <td>${m === 'raw_gfs' ? `<span class="tr-muted">${escapeHtml(s.trRefCell)}</span>` : fmtCiCell(ciVsGfs[m])}</td>
          <td>${m === 'clim_bias' ? `<span class="tr-muted">${escapeHtml(s.trRefCell)}</span>` : fmtCiCell(ciVsClim[m])}</td>
          <td>${ext && ext.rmse !== null ? fmtNum(ext.rmse, 3) : '—'}</td>
        </tr>
      `;
    })
    .join('');

  // Compact lead-hour RMSE strip for box
  const leads = report.splits.leadHours;
  const leadHeaderCols = leads.map((lh) => `<th>+${lh}h</th>`).join('');
  const leadRows = TRAIN_MODEL_ORDER.filter((m) => overall[m] && overall[m].n > 0)
    .map((m) => {
      const meta = TRAIN_MODEL_LABELS[m] ?? { label: m, color: '#cbd5e1' };
      const cells = leads
        .map((lh) => {
          const v = varEval?.byLead?.[String(lh)]?.[m]?.rmse;
          return `<td>${fmtNum(v, 2)}</td>`;
        })
        .join('');
      return `<tr><th><span class="model-dot" style="background:${meta.color}"></span> ${escapeHtml(modelName(m))}</th>${cells}</tr>`;
    })
    .join('');

  const diskMb = report.dataset.diskMB?.totalMlDataMB;
  const samples = report.dataset.totalGridLeadSamples;
  const lgbSec = report.modelsMeta.lightgbm.trainTimeSec;
  const cnnSec = report.modelsMeta.cnn.trainTimeSec;
  const cnnVram = report.modelsMeta.cnn.peakVramMB;
  const cnnDev = report.modelsMeta.cnn.device;
  const extThresh =
    variable === 't2m'
      ? `≥ ${report.test.extremeThresholds95.t2mC.toFixed(1)} °C`
      : `≥ ${report.test.extremeThresholds95.windMs.toFixed(1)} m/s`;

  const sg = report.stormGuard;
  const stormGuardHtml = sg
    ? (() => {
        const allW = sg.testAllWind;
        const topW = sg.testTop5Wind;
        const sc = sg.stormCaseStudy;
        const costTxt =
          allW.rmseCostPct !== null
            ? `${allW.rmseCostPct >= 0 ? '+' : ''}${allW.rmseCostPct.toFixed(2)}%${allW.exceedsOnePctCost ? s.trStormExceeds1Pct : ''}`
            : '—';
        return `
          <div class="tr-drift-box tr-storm-box">
            <div class="tr-drift-title">${escapeHtml(t.stormGuardHeading)}</div>
            <ul class="tr-drift-list">
              <li>${escapeHtml(
                s.trStormAllWind(
                  fmtNum(allW.unguarded?.rmse, 3),
                  fmtNum(allW.guarded?.rmse, 3),
                  costTxt,
                  fmtNum(allW.unguarded?.mae, 3),
                  fmtNum(allW.guarded?.mae, 3),
                  fmtNum(allW.unguarded?.bias, 3, true),
                  fmtNum(allW.guarded?.bias, 3, true),
                ),
              )}</li>
              <li>${escapeHtml(
                s.trStormTop5Wind(
                  topW.thresholdMs.toFixed(1),
                  fmtNum(topW.unguarded?.bias, 3, true),
                  fmtNum(topW.guarded?.bias, 3, true),
                  fmtNum(topW.unguarded?.rmse, 3),
                  fmtNum(topW.guarded?.rmse, 3),
                  fmtNum(topW.rawGfs?.rmse, 3),
                ),
              )}</li>
              ${
                sc
                  ? `<li>${escapeHtml(
                      s.trStormCase(
                        sc.initDate,
                        sc.leadHour,
                        sc.peakLat,
                        sc.peakLon,
                        sc.boxMaxWindMs.rawGfs.toFixed(1),
                        sc.boxMaxWindMs.cnnUnguarded.toFixed(1),
                        sc.boxMaxWindMs.cnnGuarded.toFixed(1),
                        sc.boxMaxWindMs.era5.toFixed(1),
                      ),
                    )}</li>`
                  : ''
              }
            </ul>
          </div>
        `;
      })()
    : '';

  const consistencyText =
    locale === 'vi' && s.trEra5ConsistencyVi ? s.trEra5ConsistencyVi : report.era5ConsistencyNote;
  const consistencyHtml = consistencyText
    ? `
      <div class="tr-drift-box">
        <div class="tr-drift-title">${escapeHtml(t.era5ConsistencyHeading)}</div>
        <p class="lab-caveat">${escapeHtml(consistencyText)}</p>
      </div>
    `
    : '';

  const driftNotesList =
    locale === 'vi' && s.trGfsDriftVi.length > 0 ? s.trGfsDriftVi : report.gfsDriftNotes;
  const gfsUpgradeNote =
    locale === 'vi' ? t.driftGfsUpgradeNote : (report.gfsV16UpgradeNote ?? t.driftGfsUpgradeNote);
  const driftHtml =
    driftNotesList.length > 0
      ? `
        <div class="tr-drift-box">
          <div class="tr-drift-title">${escapeHtml(t.driftHeading)}</div>
          <ul class="tr-drift-list">
            ${driftNotesList.map((n) => `<li>${escapeHtml(n)}</li>`).join('')}
          </ul>
          <p class="lab-caveat" style="margin-top:5px">${escapeHtml(gfsUpgradeNote)}</p>
        </div>
      `
      : '';

  return `
    <section class="training-report-section" id="training-report-section" aria-label="${escapeHtml(t.sectionTitle)}">
      <div class="tr-header">
        <div class="tr-header-top">
          <h3 class="tr-title">${escapeHtml(t.sectionTitle)}</h3>
          ${gateBadgeHtml}
        </div>
        <p class="lab-caveat">${escapeHtml(t.sectionSubtitle)}</p>
        <p class="tr-rationale">${escapeHtml(rationaleText)}</p>
        <div class="tr-reanalysis-note" role="note">
          <strong>${escapeHtml(t.closenessToEra5Badge)}:</strong> ${escapeHtml(reanalysisNoteText)}
        </div>
      </div>

      <div class="lab-meta-grid">
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(t.trainPeriod)}</span>
          <span class="lab-meta-v">${escapeHtml(report.splits.train.range[0])} → ${escapeHtml(report.splits.train.range[1])} (${report.splits.train.nDays}${escapeHtml(s.trDaysSuffix)})</span>
        </div>
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(t.valPeriod)} · ${escapeHtml(t.testPeriod)}</span>
          <span class="lab-meta-v">${escapeHtml(s.trValShort)} ${report.splits.val.nDays}${escapeHtml(s.trDaysSuffix)} (${escapeHtml(report.splits.val.range[0].slice(0, 7))}) · ${escapeHtml(s.trTestShort)} ${report.splits.test.nDays}${escapeHtml(s.trDaysSuffix)} (${escapeHtml(report.splits.test.range[0])} → ${escapeHtml(report.splits.test.range[1])})</span>
        </div>
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(t.datasetStats)}</span>
          <span class="lab-meta-v">${samples ? samples.toLocaleString() : '—'} ${escapeHtml(s.trSamplesWord)}${diskMb ? ` · ${diskMb.toFixed(0)} MB` : ''} · ${escapeHtml(t.gapNote(report.splits.gapDays))}</span>
        </div>
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(t.hardwareVram)}</span>
          <span class="lab-meta-v">LGB ${lgbSec !== null ? `${lgbSec.toFixed(0)}s` : '—'} · CNN ${cnnSec !== null ? `${cnnSec.toFixed(0)}s` : '—'}${cnnVram !== null ? ` · ${escapeHtml(s.trPeakShort)} ${cnnVram.toFixed(0)} MB` : ''}${cnnDev ? ` (${escapeHtml(cnnDev)})` : ''}</span>
        </div>
      </div>

      <div class="lab-controls-row">
        <label class="lab-control-field">
          <span>${escapeHtml(s.labVariable)}</span>
          <select id="tr-var-select" class="lab-select" aria-label="${escapeHtml(s.labVariable)}">
            <option value="t2m" ${variable === 't2m' ? 'selected' : ''}>${escapeHtml(t.varTemp)}</option>
            <option value="wind" ${variable === 'wind' ? 'selected' : ''}>${escapeHtml(t.varWind)}</option>
          </select>
        </label>
        <label class="lab-control-field">
          <span>${escapeHtml(s.labSubRegion)}</span>
          <select id="tr-region-select" class="lab-select" aria-label="${escapeHtml(s.labSubRegion)}">
            ${(Object.keys(t.regions) as TrainingEvalRegion[])
              .map(
                (rk) =>
                  `<option value="${rk}" ${region === rk ? 'selected' : ''}>${escapeHtml(t.regions[rk])}</option>`,
              )
              .join('')}
          </select>
        </label>
      </div>

      <div class="tr-table-wrap">
        <table class="tr-table" aria-label="${escapeHtml(t.sectionTitle)}">
          <thead>
            <tr>
              <th>${escapeHtml(t.colModel)}</th>
              <th>${escapeHtml(t.colRmse)} (${escapeHtml(unit)})</th>
              <th>${escapeHtml(t.colMae)}</th>
              <th>${escapeHtml(t.colBias)}</th>
              <th>${escapeHtml(t.colVsGfs)}</th>
              <th>${escapeHtml(t.colVsClim)}</th>
              <th>${escapeHtml(t.colExtremes)} (${escapeHtml(extThresh)})</th>
            </tr>
          </thead>
          <tbody>${tableRowsHtml}</tbody>
        </table>
      </div>
      <p class="lab-caveat">${escapeHtml(t.sigNote)}</p>

      <div class="tr-table-wrap">
        <table class="tr-table tr-table-compact" aria-label="${escapeHtml(s.trRmseByLead(unit))}">
          <thead>
            <tr><th>${escapeHtml(s.trRmseByLead(unit))}</th>${leadHeaderCols}</tr>
          </thead>
          <tbody>${leadRows}</tbody>
        </table>
      </div>

      <div class="lab-charts-grid">
        ${renderLearningCurvesSvg(report, variable, t.learningCurveTitle, locale)}
        ${renderFeatureImportanceSvg(report, variable, t.featureImportanceTitle, locale)}
        ${renderRawGfsErrorMapSvg(report, variable, t.errorMapTitle, t.errorMapCaption)}
      </div>

      ${stormGuardHtml}
      ${consistencyHtml}
      ${driftHtml}
    </section>
  `;
}

function renderDriftMonitorSection(
  drift: DriftMonitorResponse | null,
  locale: NearLocale,
): string {
  const t = TRAINING_I18N[locale];
  const s = APP_I18N[locale];
  if (!drift) return '';

  const badgeCls =
    drift.overallStatus === 'warn'
      ? 'is-warn'
      : drift.overallStatus === 'ok'
        ? 'is-ok'
        : 'is-low';
  const badgeText =
    drift.overallStatus === 'warn'
      ? `⚠ ${t.driftStatusWarn}`
      : drift.overallStatus === 'ok'
        ? t.driftStatusOk
        : t.driftStatusInsufficient;

  const renderWindowTable = (key: '14d' | '30d', heading: string): string => {
    const win = drift.windows[key];
    if (!win) return '';
    const period = formatShortPeriod(win.periodStart, win.periodEnd, locale);
    const rows = win.metrics
      .map((m) => {
        const varName = m.variable === 'temp' ? s.driftTempShort : s.driftWindShort;
        const statusCls =
          m.status === 'warn'
            ? 'tr-sig-bad'
            : m.status === 'ok'
              ? 'tr-sig-good'
              : 'tr-muted';
        const ratioTxt =
          m.rmseRatio !== null
            ? `${m.status === 'warn' ? '⚠ ' : ''}${m.rmseRatio.toFixed(3)}`
            : '—';
        const refTxt = m.testRatio !== null ? `${m.testRatio.toFixed(3)}` : '—';
        return `
          <tr class="${m.status === 'warn' ? 'drift-row-warn' : ''}">
            <th>${escapeHtml(varName)} +${m.leadHour}h</th>
            <td>${m.nRuns}</td>
            <td>${fmtNum(m.gfsRmse, 2)}</td>
            <td>${fmtNum(m.gfsMlRmse, 2)}</td>
            <td class="${statusCls}">${escapeHtml(ratioTxt)}</td>
            <td>${escapeHtml(refTxt)}</td>
          </tr>
        `;
      })
      .join('');
    return `
      <div class="drift-win-block">
        <div class="drift-win-hdr">
          <span>${escapeHtml(heading)}</span>
          <span class="lab-chart-unit">${escapeHtml(period)}</span>
        </div>
        <div class="tr-table-wrap">
          <table class="tr-table tr-table-compact" aria-label="${escapeHtml(heading)}">
            <thead>
              <tr>
                <th>${escapeHtml(t.driftColMetric)}</th>
                <th>${escapeHtml(t.driftColN)}</th>
                <th>${escapeHtml(t.driftColGfs)}</th>
                <th>${escapeHtml(t.driftColMl)}</th>
                <th>${escapeHtml(t.driftColRatio)}</th>
                <th>${escapeHtml(t.driftColBaseline)}</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>
    `;
  };

  const marginDesc = locale === 'vi' && s.driftMarginDescVi ? s.driftMarginDescVi : drift.marginDescription;
  const resolutionNote =
    locale === 'vi' && s.driftResolutionNoteVi ? s.driftResolutionNoteVi : drift.resolutionNote;

  return `
    <section class="drift-monitor-section" id="drift-monitor-section" aria-label="${escapeHtml(t.driftMonitorTitle)}">
      <div class="tr-header">
        <div class="tr-header-top">
          <h3 class="tr-title">${escapeHtml(t.driftMonitorTitle)}</h3>
          <span class="drift-badge ${badgeCls}" role="status">${escapeHtml(badgeText)}</span>
        </div>
        <p class="lab-caveat">${escapeHtml(t.driftMonitorSubtitle)} · ${escapeHtml(s.driftMarginLabel)}: +${drift.margin.toFixed(2)}</p>
      </div>
      ${renderWindowTable('14d', t.driftWindow14d)}
      ${renderWindowTable('30d', t.driftWindow30d)}
      <p class="tr-rationale">${escapeHtml(t.driftGfsUpgradeNote)} ${escapeHtml(t.driftNeverDisableNote)}</p>
      <p class="lab-caveat">${escapeHtml(marginDesc)} ${escapeHtml(resolutionNote)}</p>
    </section>
  `;
}

export interface ModelLabController {
  refresh(): Promise<void>;
  setLocale(locale: NearLocale): void;
  abort(): void;
}

export function createModelLabPanel(): ModelLabController {
  const bodyEl = document.getElementById('model-lab-body');

  let selectedVariable: VerificationVariable = 'temp';
  let selectedRegion: VerificationRegion = 'global';
  let selectedTruth: string | undefined;
  let selectedTrainingVar: TrainingTargetVariable = 't2m';
  let selectedTrainingRegion: TrainingEvalRegion = 'box';
  let stationState: StationCheckViewState = {
    variable: 't2m',
    domain: 'vietnam',
    selectedStationId: null,
    scatterModel: 'gfs_ml',
  };
  let m7State: M7StationViewState = {
    variable: 't2m',
    domain: 'box',
  };
  let locale: NearLocale = 'en';
  let activeController: AbortController | null = null;

  let summaryData: VerificationSummaryResponse | null = null;
  let cycloneData: CycloneVerificationResponse | null = null;
  let trainingReport: TrainingReportResponse | null = null;
  let driftMonitor: DriftMonitorResponse | null = null;
  let stationReport: StationEvaluationResponse | null = null;
  let stationM7Report: StationM7EvaluationResponse | null = null;
  let isLoading = false;
  let loadError: string | null = null;

  function render(): void {
    if (!bodyEl) return;
    const prevScrollTop = bodyEl.scrollTop;
    const s = APP_I18N[locale];
    const regionLabels = s.labRegions;
    const variableLabels = s.labVariables;

    const legendChips = WEATHER_MODELS.map((id) => {
      const d = WEATHER_MODEL_CATALOG[id];
      const kindText = s.modelKindLabel[d.kind];
      return `
        <span class="lab-legend-chip">
          <span class="model-dot" style="background: ${d.color}"></span>
          <span>${escapeHtml(d.shortLabel)}</span>
          <span class="model-kind-chip model-kind-${d.kind}">${escapeHtml(kindText)}</span>
        </span>
      `;
    }).join('');

    const truthOptions =
      summaryData && summaryData.availableTruthSources.length > 1
        ? `
          <label class="lab-control-field">
            <span>${escapeHtml(s.labTruth)}</span>
            <select id="lab-truth-select" class="lab-select" aria-label="${escapeHtml(s.labTruth)}">
              ${summaryData.availableTruthSources
                .map(
                  (ts) =>
                    `<option value="${escapeHtml(ts.id)}" ${(selectedTruth ?? summaryData?.truthSource) === ts.id ? 'selected' : ''}>${escapeHtml(localizeServerTruthLabel(ts.label, locale))}</option>`,
                )
                .join('')}
            </select>
          </label>
        `
        : '';

    const controlsHtml = `
      <div class="lab-controls-row">
        <label class="lab-control-field">
          <span>${escapeHtml(s.labVariable)}</span>
          <select id="lab-var-select" class="lab-select" aria-label="${escapeHtml(s.labVariable)}">
            ${(Object.keys(variableLabels) as VerificationVariable[])
              .map(
                (v) =>
                  `<option value="${v}" ${selectedVariable === v ? 'selected' : ''}>${escapeHtml(variableLabels[v])}</option>`,
              )
              .join('')}
          </select>
        </label>
        <label class="lab-control-field">
          <span>${escapeHtml(s.labRegion)}</span>
          <select id="lab-region-select" class="lab-select" aria-label="${escapeHtml(s.labRegion)}">
            ${(Object.keys(regionLabels) as VerificationRegion[])
              .map(
                (r) =>
                  `<option value="${r}" ${selectedRegion === r ? 'selected' : ''}>${escapeHtml(regionLabels[r])}</option>`,
              )
              .join('')}
          </select>
        </label>
        ${truthOptions}
      </div>
      <div class="lab-legend-row" aria-label="${escapeHtml(s.forecastModel)}">
        ${legendChips}
        <span class="lab-legend-chip">
          <span class="lab-dash-swatch"></span>
          <span>${escapeHtml(s.labPersistence)}</span>
        </span>
      </div>
    `;

    if (isLoading && !summaryData) {
      bodyEl.innerHTML = `${controlsHtml}<p class="detail-loading">${escapeHtml(s.labLoading)}</p>`;
      return;
    }

    if (loadError) {
      bodyEl.innerHTML = `${controlsHtml}<p class="error-banner">${escapeHtml(loadError)}</p>`;
      return;
    }

    // Build RMSE + Persistence and Skill Score SVG charts
    const rmseSeries: LineSeriesInput[] = [];
    const skillSeries: LineSeriesInput[] = [];

    if (summaryData) {
      // Persistence baseline (average across available model points per lead hour)
      const persistByLead = new Map<number, number[]>();
      for (const sr of summaryData.series) {
        if (sr.points.length > 0) {
          rmseSeries.push({
            label: sr.shortLabel,
            color: sr.color,
            points: sr.points.map((p) => ({ x: p.leadHour, y: p.rmse })),
          });
          skillSeries.push({
            label: sr.shortLabel,
            color: sr.color,
            points: sr.points.map((p) => ({ x: p.leadHour, y: p.skillScore })),
          });
          for (const p of sr.points) {
            const arr = persistByLead.get(p.leadHour) ?? [];
            arr.push(p.persistenceRmse);
            persistByLead.set(p.leadHour, arr);
          }
        }
      }

      if (persistByLead.size > 0) {
        const persistPts = Array.from(persistByLead.entries())
          .sort((a, b) => a[0] - b[0])
          .map(([lh, vals]) => ({
            x: lh,
            y: vals.reduce((acc, v) => acc + v, 0) / vals.length,
          }));
        rmseSeries.push({
          label: s.labPersistence,
          color: '#94a3b8',
          dashed: true,
          points: persistPts,
        });
      }
    }

    const nRuns = summaryData?.maxSampleRuns ?? 0;
    const nStorms = cycloneData?.totalStorms ?? 0;
    const periodText = formatShortPeriod(
      summaryData?.periodStart ?? null,
      summaryData?.periodEnd ?? null,
      locale,
    );
    const cycPeriodText = formatShortPeriod(
      cycloneData?.periodStart ?? null,
      cycloneData?.periodEnd ?? null,
      locale,
    );

    const smallSampleParts: string[] = [];
    if (nRuns < 10) {
      smallSampleParts.push(s.labSmallSampleRuns(nRuns));
    }
    if (nStorms < 5) {
      smallSampleParts.push(s.labSmallSampleStorms(nStorms));
    }

    const smallSampleBanner =
      smallSampleParts.length > 0
        ? `
          <div class="lab-warning-banner" role="status">
            <strong>${escapeHtml(s.labSmallSampleHeading)}</strong> ${escapeHtml(smallSampleParts.join(' · '))}.
            ${escapeHtml(s.labSmallSampleTail)}
          </div>
        `
        : '';

    const fieldTruthDisplay = localizeServerTruthLabel(
      summaryData?.truthLabel ?? 'GFS + IFS Analysis Mean',
      locale,
    );
    const cycloneTruthDisplay = localizeServerTruthLabel(
      cycloneData?.truthSource ?? 'GDACS provisional / IBTrACS final',
      locale,
    );
    const ownBiasText =
      locale === 'vi'
        ? s.labOwnAnalysisDefault
        : (summaryData?.ownAnalysisBiasNote ?? s.labOwnAnalysisDefault);

    const metaHtml = `
      <div class="lab-meta-grid">
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(s.labFieldTruthSource)}</span>
          <span class="lab-meta-v">${escapeHtml(fieldTruthDisplay)}</span>
        </div>
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(s.labSampleSize)}</span>
          <span class="lab-meta-v">${escapeHtml(s.labRunsStorms(nRuns, nStorms))}</span>
        </div>
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(s.labFieldPeriod)}</span>
          <span class="lab-meta-v">${escapeHtml(periodText)}</span>
        </div>
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(s.labCycloneTrackTruth)}</span>
          <span class="lab-meta-v">${escapeHtml(cycloneTruthDisplay)} (${escapeHtml(cycPeriodText)})</span>
        </div>
      </div>
      ${smallSampleBanner}
      <p class="lab-caveat">${escapeHtml(ownBiasText)} ${escapeHtml(s.labPrecipExcluded)}</p>
    `;

    const isEra5 = summaryData?.truthSource === 'era5';
    const rmseChart = renderSvgLineChart({
      title: isEra5
        ? s.labRmseTitleEra5(variableLabels[selectedVariable], regionLabels[selectedRegion])
        : s.labRmseTitleObs(variableLabels[selectedVariable], regionLabels[selectedRegion]),
      yUnit: summaryData?.unit ?? '',
      series: rmseSeries,
      emptyText: s.labNoLeadData,
      minYFloor: 0,
    });

    const skillChart = renderSvgLineChart({
      title: isEra5 ? s.labSkillTitleEra5 : s.labSkillTitleObs,
      yUnit: '1 − RMSE/RMSE_p',
      series: skillSeries,
      emptyText: s.labNoLeadData,
      zeroLine: true,
    });

    const cycloneChart = renderCycloneBarChart(cycloneData, locale);
    const stationSection = renderStationCheckSection(stationReport, locale, stationState);
    const m7StationSection = renderM7StationCheckSection(stationM7Report, locale, m7State);
    const driftSection = renderDriftMonitorSection(driftMonitor, locale);
    const trainingSection = renderTrainingReportSection(
      trainingReport,
      locale,
      selectedTrainingVar,
      selectedTrainingRegion,
    );

    bodyEl.innerHTML = `
      ${controlsHtml}
      ${metaHtml}
      <div class="lab-charts-grid">
        ${rmseChart}
        ${skillChart}
        ${cycloneChart}
      </div>
      ${stationSection}
      ${m7StationSection}
      ${driftSection}
      ${trainingSection}
    `;
    bodyEl.scrollTop = prevScrollTop;
  }

  async function refresh(): Promise<void> {
    activeController?.abort();
    activeController = new AbortController();
    const signal = activeController.signal;

    isLoading = true;
    loadError = null;
    render();

    try {
      const [summary, cyclones, training, drift, stations, stationsM7] = await Promise.all([
        fetchVerificationSummary(
          {
            region: selectedRegion,
            variable: selectedVariable,
            truth: selectedTruth,
          },
          signal,
        ),
        fetchCycloneVerification(undefined, signal),
        fetchTrainingReport(signal).catch(() => null),
        fetchDriftMonitor(signal).catch(() => null),
        fetchStationEvaluation(undefined, signal).catch(() => null),
        fetchStationM7Evaluation(signal).catch(() => null),
      ]);
      if (signal.aborted) return;
      summaryData = summary;
      cycloneData = cyclones;
      trainingReport = training;
      driftMonitor = drift;
      stationReport = stations;
      stationM7Report = stationsM7;
      isLoading = false;
      render();
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      isLoading = false;
      loadError = err instanceof Error ? err.message : APP_I18N[locale].labLoadError;
      render();
    }
  }

  bodyEl?.addEventListener('change', (ev) => {
    const target = ev.target as HTMLSelectElement | null;
    if (!target) return;
    if (target.id === 'lab-var-select') {
      selectedVariable = target.value as VerificationVariable;
      void refresh();
    } else if (target.id === 'lab-region-select') {
      selectedRegion = target.value as VerificationRegion;
      void refresh();
    } else if (target.id === 'lab-truth-select') {
      selectedTruth = target.value || undefined;
      void refresh();
    } else if (target.id === 'tr-var-select') {
      selectedTrainingVar = target.value as TrainingTargetVariable;
      render();
    } else if (target.id === 'tr-region-select') {
      selectedTrainingRegion = target.value as TrainingEvalRegion;
      render();
    } else if (target.id === 'st-var-select') {
      stationState = {
        ...stationState,
        variable: target.value as StationEvalVariable,
      };
      render();
    } else if (target.id === 'st-domain-select') {
      stationState = {
        ...stationState,
        domain: target.value as StationEvalDomain,
      };
      render();
    } else if (target.id === 'st-scatter-model-select') {
      stationState = {
        ...stationState,
        scatterModel: target.value as StationScatterModelKey,
      };
      render();
    } else if (target.id === 'm7-var-select') {
      m7State = {
        ...m7State,
        variable: target.value === 'wind' ? 'wind' : 't2m',
      };
      render();
    } else if (target.id === 'm7-dom-select') {
      m7State = {
        ...m7State,
        domain: target.value === 'vietnam' ? 'vietnam' : 'box',
      };
      render();
    }
  });

  function selectStationFromTarget(target: EventTarget | null): boolean {
    if (!(target instanceof Element)) return false;
    const dot = target.closest('[data-station-id]');
    if (!dot) return false;
    const stId = dot.getAttribute('data-station-id');
    if (!stId || stId === stationState.selectedStationId) return false;
    stationState = { ...stationState, selectedStationId: stId };
    render();
    return true;
  }

  bodyEl?.addEventListener('click', (ev) => {
    selectStationFromTarget(ev.target);
  });

  bodyEl?.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Enter' && ev.key !== ' ') return;
    if (selectStationFromTarget(ev.target)) {
      ev.preventDefault();
      // Restore keyboard focus to the newly rendered selected station dot
      const nextDot = bodyEl.querySelector<SVGElement>(
        `[data-station-id="${CSS.escape(stationState.selectedStationId ?? '')}"]`,
      );
      nextDot?.focus();
    }
  });

  render();

  return {
    refresh,
    setLocale(next: NearLocale): void {
      if (locale === next) return;
      locale = next;
      render();
    },
    abort(): void {
      activeController?.abort();
    },
  };
}
