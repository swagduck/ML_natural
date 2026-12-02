import type {
  StationBootstrapDiff,
  StationEvalDomain,
  StationEvalVariable,
  StationEvaluationResponse,
  StationPointSummary,
  StationScatterSeries,
} from '@disaster-globe/shared';
import { escapeHtml } from '../globeConfig';
import { APP_I18N } from '../i18n';
import { STATION_I18N, type NearLocale } from '../near/i18n';

export type StationScatterModelKey =
  | 'gfs_ml'
  | 'raw_gfs'
  | 'station_cal_gfs'
  | 'ifs'
  | 'aifs'
  | 'era5_ref';

export interface StationCheckViewState {
  variable: StationEvalVariable;
  domain: StationEvalDomain;
  selectedStationId: string | null;
  scatterModel: StationScatterModelKey;
}

const MODEL_COLORS: Record<string, string> = {
  raw_gfs: '#38bdf8',
  station_clim: '#64748b',
  station_cal_gfs: '#f472b6',
  clim_bias: '#94a3b8',
  lightgbm: '#22d3ee',
  cnn_unguarded: '#c084fc',
  gfs_ml: '#34d399',
  ifs: '#a78bfa',
  aifs: '#fbbf24',
  era5_ref: '#cbd5e1',
};

const SUMMARY_MODEL_ORDER = [
  'raw_gfs',
  'station_clim',
  'station_cal_gfs',
  'clim_bias',
  'lightgbm',
  'cnn_unguarded',
  'gfs_ml',
  'ifs',
  'aifs',
  'era5_ref',
] as const;

const SCATTER_MODEL_ORDER: readonly StationScatterModelKey[] = [
  'gfs_ml',
  'raw_gfs',
  'station_cal_gfs',
  'ifs',
  'aifs',
  'era5_ref',
];

const MAP_DOMAIN_OPTIONS = [
  'vietnam',
  'box',
  'vietnam_north',
  'vietnam_central',
  'vietnam_south',
  'inland_only',
  'coastal_island_only',
  'rest_of_box',
] as const;

// Lightweight simplified reference coastlines for visual context inside 0-30N, 90-130E (lon, lat)
const SIMPLIFIED_COASTLINES: readonly (readonly [number, number][])[] = [
  // Mainland SE Asia + Vietnam S-curve + South China coast
  [
    [90, 22], [92.3, 21], [94.3, 18.2], [94.8, 16.0], [97.6, 16.5], [98.5, 13.5],
    [98.4, 9.5], [100.3, 5.5], [103.8, 1.3], [104.2, 2.5], [103.3, 4.5], [102.2, 6.2],
    [100.1, 8.2], [99.8, 12.8], [100.8, 13.5], [102.8, 11.8], [104.5, 10.4],
    [105.0, 8.6], [106.7, 10.4], [109.2, 12.2], [109.3, 13.8], [108.3, 16.1],
    [106.6, 17.5], [105.7, 19.6], [106.8, 20.9], [108.1, 21.5], [110.3, 20.3],
    [113.5, 22.2], [116.8, 23.4], [119.5, 25.5], [121.8, 29.8],
  ],
  // Hainan Island
  [
    [108.7, 19.2], [109.8, 20.0], [111.0, 19.8], [110.4, 18.4], [109.0, 18.3], [108.7, 19.2],
  ],
  // Taiwan
  [
    [120.2, 22.0], [120.1, 23.5], [121.5, 25.2], [121.9, 24.4], [121.2, 22.7], [120.2, 22.0],
  ],
  // Luzon (Philippines)
  [
    [120.0, 14.5], [120.4, 18.4], [122.2, 18.5], [122.5, 15.8], [124.0, 13.0],
    [122.0, 13.8], [120.0, 14.5],
  ],
  // Sumatra north + Borneo north
  [
    [95.3, 5.5], [98.7, 3.6], [101.8, 1.5], [104.2, 0.0],
  ],
  [
    [109.0, 1.5], [114.5, 4.5], [117.0, 6.9], [118.8, 5.2], [117.6, 1.0],
  ],
];

/** Maps station longitude/latitude inside 0-30N, 90-130E onto the SVG map viewport. */
export function projectStationLonLat(
  lon: number,
  lat: number,
  padL = 34,
  padT = 12,
  plotW = 392,
  plotH = 264,
): { x: number; y: number } {
  const clampedLon = Math.max(90, Math.min(130, lon));
  const clampedLat = Math.max(0, Math.min(30, lat));
  const x = padL + ((clampedLon - 90) / 40) * plotW;
  const y = padT + ((30 - clampedLat) / 30) * plotH;
  return { x, y };
}

/**
 * Color for RMSE(GFS-ML) - RMSE(Raw GFS):
 * negative = teal/green (GFS-ML closer to station observations),
 * near zero = neutral slate, positive = amber/red (further from station observations).
 */
export function stationDeltaColor(delta: number | null, maxAbs: number): string {
  if (delta === null || !Number.isFinite(delta)) return '#64748b';
  if (Math.abs(delta) < 0.03) return '#94a3b8';
  const norm = Math.max(-1, Math.min(1, delta / Math.max(maxAbs, 0.2)));
  const mag = Math.abs(norm);
  if (norm < 0) {
    // Slate-teal -> emerald green
    const r = Math.round(52 - mag * 36);
    const g = Math.round(168 + mag * 46);
    const b = Math.round(162 - mag * 32);
    return `rgb(${r},${g},${b})`;
  }
  // Amber -> coral red
  const r = Math.round(232 + mag * 15);
  const g = Math.round(170 - mag * 102);
  const b = Math.round(68 - mag * 12);
  return `rgb(${r},${g},${b})`;
}

/** Computes nice symmetric bounds for the forecast-vs-obs scatter plot. */
export function computeScatterBounds(
  obs: Array<number | null>,
  fcst: Array<number | null>,
): { min: number; max: number; pairs: Array<{ obs: number; fcst: number }> } {
  const pairs: Array<{ obs: number; fcst: number }> = [];
  const n = Math.min(obs.length, fcst.length);
  for (let i = 0; i < n; i++) {
    const o = obs[i];
    const f = fcst[i];
    if (typeof o === 'number' && Number.isFinite(o) && typeof f === 'number' && Number.isFinite(f)) {
      pairs.push({ obs: o, fcst: f });
    }
  }
  if (pairs.length === 0) {
    return { min: 0, max: 10, pairs: [] };
  }
  let lo = Infinity;
  let hi = -Infinity;
  for (const p of pairs) {
    if (p.obs < lo) lo = p.obs;
    if (p.fcst < lo) lo = p.fcst;
    if (p.obs > hi) hi = p.obs;
    if (p.fcst > hi) hi = p.fcst;
  }
  const span = Math.max(1.5, hi - lo);
  const pad = span * 0.1;
  return {
    min: Math.floor((lo - pad) * 2) / 2,
    max: Math.ceil((hi + pad) * 2) / 2,
    pairs,
  };
}

function fmtVal(v: number | null | undefined, digits = 2, signed = false): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  const s = v.toFixed(digits);
  return signed && v > 0 ? `+${s}` : s;
}

function fmtStationCi(ci: StationBootstrapDiff | undefined | null): string {
  if (!ci || ci.diff === null || ci.ciLow === null || ci.ciHigh === null) {
    return '<span class="tr-muted">—</span>';
  }
  const star = ci.significant ? '★ ' : '';
  const cls = ci.significantlyBetter
    ? 'tr-sig-good'
    : ci.significant && ci.diff > 0
      ? 'tr-sig-bad'
      : 'tr-sig-neutral';
  const main = `${star}${fmtVal(ci.diff, 3, true)}`;
  const sub = `[${fmtVal(ci.ciLow, 3, true)}, ${fmtVal(ci.ciHigh, 3, true)}]`;
  return `<span class="${cls}">${escapeHtml(main)}</span><span class="tr-ci-sub">${escapeHtml(sub)}</span>`;
}

function renderLeadChartSvg(
  report: StationEvaluationResponse,
  variable: StationEvalVariable,
  domain: StationEvalDomain,
  locale: NearLocale,
): string {
  const t = STATION_I18N[locale];
  const suiteKey = variable === 't2m_raw' ? 't2m' : variable;
  const suite = report.variables[suiteKey];
  const byLead = suite?.byLead;
  if (!byLead) return '';

  const leadDomain = domain.startsWith('vietnam') ? 'vietnam' : 'box';
  const domainLead = byLead[leadDomain];
  if (!domainLead) return '';

  const leads = Object.keys(domainLead)
    .map((k) => Number(k))
    .filter((n) => Number.isFinite(n))
    .sort((a, b) => a - b);
  if (leads.length === 0) return '';

  const plotModels = ['raw_gfs', 'station_cal_gfs', 'gfs_ml', 'ifs', 'aifs', 'era5_ref'] as const;
  const unit = variable === 'wind' ? 'm/s' : '°C';

  const series = plotModels
    .map((m) => ({
      id: m,
      label: t.modelLabels[m] ?? m,
      color: MODEL_COLORS[m] ?? '#cbd5e1',
      dashed: m === 'era5_ref' || m === 'station_cal_gfs',
      pts: leads
        .map((lh) => ({ x: lh, y: domainLead[String(lh)]?.[m]?.rmse ?? null }))
        .filter((p): p is { x: number; y: number } => p.y !== null && Number.isFinite(p.y)),
    }))
    .filter((s) => s.pts.length > 0);

  const allPts = series.flatMap((s) => s.pts);
  if (allPts.length === 0) return '';

  const W = 440;
  const H = 190;
  const padL = 44;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const minX = leads[0];
  const maxX = Math.max(minX + 12, leads[leads.length - 1]);
  const minYRaw = Math.min(...allPts.map((p) => p.y));
  const maxYRaw = Math.max(...allPts.map((p) => p.y));
  const yPad = Math.max(0.1, (maxYRaw - minYRaw) * 0.14);
  const minY = Math.max(0, minYRaw - yPad);
  const maxY = maxYRaw + yPad;
  const ySpan = Math.max(1e-4, maxY - minY);

  const sx = (x: number) => padL + ((x - minX) / (maxX - minX)) * plotW;
  const sy = (y: number) => padT + plotH - ((y - minY) / ySpan) * plotH;

  const gridLines: string[] = [];
  for (let i = 0; i <= 4; i++) {
    const val = minY + (ySpan * i) / 4;
    const py = sy(val);
    gridLines.push(
      `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>`,
      `<text x="${padL - 6}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9.5">${val.toFixed(2)}</text>`,
    );
  }

  const xTicks = leads
    .map(
      (lh) =>
        `<text x="${sx(lh).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="9.5">+${lh}h</text>`,
    )
    .join('');

  const paths = series
    .map((s) => {
      const d = s.pts
        .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
        .join(' ');
      const dash = s.dashed ? 'stroke-dasharray="4 3"' : '';
      const dots = s.pts
        .map(
          (p) =>
            `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${s.dashed ? 2.2 : 3}" fill="${s.color}"><title>${escapeHtml(s.label)} +${p.x}h: ${p.y.toFixed(3)} ${unit}</title></circle>`,
        )
        .join('');
      return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.dashed ? 1.5 : 2.1}" ${dash} stroke-linejoin="round"/>${dots}`;
    })
    .join('');

  const legend = series
    .map(
      (s) =>
        `<span class="st-legend-item"><i style="background:${s.color}${s.dashed ? ';opacity:0.75' : ''}"></i>${escapeHtml(s.label)}</span>`,
    )
    .join('');

  const s = APP_I18N[locale];
  const domainTag = leadDomain === 'vietnam' ? s.stDomainShortVn : s.stDomainShortBox;
  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(t.leadChartTitle)} (${escapeHtml(domainTag)})</span>
        <span class="lab-chart-unit">${escapeHtml(unit)}</span>
      </div>
      <div class="st-mini-legend">${legend}</div>
      <svg class="lab-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(t.leadChartTitle)}">
        ${gridLines.join('')}
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" stroke-width="1"/>
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" stroke-width="1"/>
        ${xTicks}
        ${paths}
      </svg>
    </div>
  `;
}

function filterStationsForMap(
  stations: StationPointSummary[],
  domain: StationEvalDomain,
): StationPointSummary[] {
  if (domain === 'box') return stations;
  if (domain === 'vietnam') return stations.filter((s) => s.isVietnam);
  if (domain === 'rest_of_box') return stations.filter((s) => !s.isVietnam);
  if (domain === 'inland_only') return stations.filter((s) => !s.isCoastalOrIsland);
  if (domain === 'coastal_island_only') return stations.filter((s) => s.isCoastalOrIsland);
  if (domain === 'vietnam_inland_only') return stations.filter((s) => s.isVietnam && !s.isCoastalOrIsland);
  return stations.filter((s) => s.region === domain);
}

function renderStationMapSvg(
  stations: StationPointSummary[],
  selectedId: string | null,
  unit: string,
  locale: NearLocale,
): string {
  const t = STATION_I18N[locale];
  const W = 440;
  const H = 300;
  const padL = 34;
  const padT = 12;
  const plotW = 392;
  const plotH = 260;

  const deltas = stations
    .map((s) => s.rmseDelta)
    .filter((d): d is number => d !== null && Number.isFinite(d));
  const maxAbs = Math.max(0.35, ...deltas.map((d) => Math.abs(d)));
  const scaleCap = Math.min(2.0, Math.ceil(maxAbs * 4) / 4);

  // Graticule lines
  const gridSvg: string[] = [];
  for (const lat of [0, 10, 20, 30]) {
    const p = projectStationLonLat(90, lat, padL, padT, plotW, plotH);
    gridSvg.push(
      `<line x1="${padL}" y1="${p.y.toFixed(1)}" x2="${padL + plotW}" y2="${p.y.toFixed(1)}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>`,
      `<text x="${padL - 5}" y="${(p.y + 3.5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9">${lat}°N</text>`,
    );
  }
  for (const lon of [90, 100, 110, 120, 130]) {
    const p = projectStationLonLat(lon, 0, padL, padT, plotW, plotH);
    gridSvg.push(
      `<line x1="${p.x.toFixed(1)}" y1="${padT}" x2="${p.x.toFixed(1)}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>`,
      `<text x="${p.x.toFixed(1)}" y="${(padT + plotH + 14).toFixed(1)}" text-anchor="middle" fill="#94a3b8" font-size="9">${lon}°E</text>`,
    );
  }

  // Stylized reference coastlines
  const coastSvg = SIMPLIFIED_COASTLINES.map((poly) => {
    const d = poly
      .map(([lon, lat], idx) => {
        const pt = projectStationLonLat(lon, lat, padL, padT, plotW, plotH);
        return `${idx === 0 ? 'M' : 'L'}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
      })
      .join(' ');
    return `<path d="${d}" fill="none" stroke="rgba(148,163,184,0.34)" stroke-width="1.15" stroke-linejoin="round"/>`;
  }).join('');

  // Vietnam focus box (8-24N, 102-110E)
  const vnNW = projectStationLonLat(102, 24, padL, padT, plotW, plotH);
  const vnSE = projectStationLonLat(110, 8, padL, padT, plotW, plotH);
  const vnBoxSvg = `<rect x="${vnNW.x.toFixed(1)}" y="${vnNW.y.toFixed(1)}" width="${(vnSE.x - vnNW.x).toFixed(1)}" height="${(vnSE.y - vnNW.y).toFixed(1)}" fill="rgba(56,189,248,0.05)" stroke="rgba(56,189,248,0.42)" stroke-dasharray="3 2" stroke-width="1"/>`;

  // Plot non-Vietnam stations first, then Vietnam stations on top, then selected station ring
  const ordered = [...stations].sort((a, b) => Number(a.isVietnam) - Number(b.isVietnam));
  const dotsSvg = ordered
    .map((st) => {
      const pt = projectStationLonLat(st.lon, st.lat, padL, padT, plotW, plotH);
      const fill = stationDeltaColor(st.rmseDelta, scaleCap);
      const isSel = st.id === selectedId;
      const r = isSel ? 5.8 : st.isVietnam ? 4.3 : 3.2;
      const stroke = isSel ? '#ffffff' : st.isVietnam ? '#e2e8f0' : 'rgba(15,23,42,0.8)';
      const strokeW = isSel ? 2.0 : st.isVietnam ? 0.9 : 0.7;
      const deltaTxt =
        st.rmseDelta !== null ? `${st.rmseDelta >= 0 ? '+' : ''}${st.rmseDelta.toFixed(2)} ${unit}` : 'n/a';
      const aria = `${st.name} (${st.country}): GFS-ML minus Raw GFS RMSE ${deltaTxt}, raw GFS ${fmtVal(st.rmseRawGfs, 2)}, GFS-ML ${fmtVal(st.rmseGfsMl, 2)} ${unit}`;
      return `<circle class="st-map-dot${isSel ? ' is-selected' : ''}" cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeW}" tabindex="0" role="button" data-station-id="${escapeHtml(st.id)}" aria-pressed="${isSel ? 'true' : 'false'}" aria-label="${escapeHtml(aria)}"><title>${escapeHtml(aria)}</title></circle>`;
    })
    .join('');

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(t.mapTitle)}</span>
        <span class="lab-chart-unit">±${scaleCap.toFixed(2)} ${escapeHtml(unit)}</span>
      </div>
      <p class="lab-caveat" style="margin-bottom:4px">${escapeHtml(t.mapSubtitle)}</p>
      <svg class="lab-svg st-map-svg" viewBox="0 0 ${W} ${H}" role="group" aria-label="${escapeHtml(t.mapTitle)}">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="rgba(8,14,28,0.72)" stroke="rgba(148,163,184,0.35)" stroke-width="1"/>
        ${gridSvg.join('')}
        ${coastSvg}
        ${vnBoxSvg}
        ${dotsSvg}
      </svg>
      <div class="st-map-scale">
        <span class="tr-sig-good">${escapeHtml(t.mapLegendCloser)}</span>
        <div class="st-delta-bar"></div>
        <span class="tr-sig-bad">${escapeHtml(t.mapLegendWorse)}</span>
      </div>
    </div>
  `;
}

function renderScatterSvg(
  station: StationPointSummary | null,
  scatter: StationScatterSeries | undefined,
  modelKey: StationScatterModelKey,
  unit: string,
  locale: NearLocale,
): string {
  const t = STATION_I18N[locale];
  const modelOptions = SCATTER_MODEL_ORDER.map(
    (m) =>
      `<option value="${m}" ${m === modelKey ? 'selected' : ''}>${escapeHtml(t.modelLabels[m] ?? m)}</option>`,
  ).join('');

  if (!station || !scatter) {
    return `
      <div class="lab-chart-card">
        <div class="lab-chart-header">
          <span class="lab-chart-title">${escapeHtml(t.scatterTitle)}</span>
        </div>
        <div class="lab-empty-chart">${escapeHtml(t.scatterSelectHint)}</div>
      </div>
    `;
  }

  const fcstVals = scatter[modelKey] ?? [];
  const { min, max, pairs } = computeScatterBounds(scatter.obs ?? [], fcstVals);
  const W = 440;
  const H = 220;
  const padL = 44;
  const padR = 16;
  const padT = 14;
  const padB = 32;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const span = Math.max(1e-4, max - min);
  const sx = (v: number) => padL + ((v - min) / span) * plotW;
  const sy = (v: number) => padT + plotH - ((v - min) / span) * plotH;

  const grid: string[] = [];
  for (let i = 0; i <= 4; i++) {
    const v = min + (span * i) / 4;
    const px = sx(v);
    const py = sy(v);
    grid.push(
      `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="rgba(148,163,184,0.14)" stroke-width="1"/>`,
      `<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.14)" stroke-width="1"/>`,
      `<text x="${padL - 5}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9">${v.toFixed(1)}</text>`,
      `<text x="${px.toFixed(1)}" y="${(padT + plotH + 12).toFixed(1)}" text-anchor="middle" fill="#94a3b8" font-size="9">${v.toFixed(1)}</text>`,
    );
  }

  const color = MODEL_COLORS[modelKey] ?? '#34d399';
  const dots = pairs
    .map(
      (p) =>
        `<circle cx="${sx(p.obs).toFixed(1)}" cy="${sy(p.fcst).toFixed(1)}" r="3.1" fill="${color}" fill-opacity="0.78" stroke="rgba(15,23,42,0.65)" stroke-width="0.6"><title>Obs: ${p.obs.toFixed(2)} ${unit} · Fcst: ${p.fcst.toFixed(2)} ${unit}</title></circle>`,
    )
    .join('');

  const s = APP_I18N[locale];
  const coastalTag = station.isCoastalOrIsland ? s.stCoastalTag : s.stInlandTag;
  const stationMeta = `${station.name} (${station.country}${station.icaoId ? ` · ${station.icaoId}` : ''}) · ${station.lat.toFixed(2)}°N, ${station.lon.toFixed(2)}°E · ${s.stElevMeta(Math.round(station.elevationM), Math.round(station.modelElevM))} · ${coastalTag}`;
  const stationStats = `n=${station.n} · ${t.modelLabels.raw_gfs} ${fmtVal(station.rmseRawGfs, 2)} · GFS-ML ${fmtVal(station.rmseGfsMl, 2)} (${fmtVal(station.rmseDelta, 2, true)}) · Sta-Cal ${fmtVal(station.rmseStationCal, 2)} · IFS ${fmtVal(station.rmseIfs, 2)} · AIFS ${fmtVal(station.rmseAifs, 2)} ${unit}`;

  return `
    <div class="lab-chart-card">
      <div class="lab-chart-header">
        <span class="lab-chart-title">${escapeHtml(t.scatterTitle)}</span>
        <label class="st-inline-select">
          <span>${escapeHtml(t.scatterModelLabel)}</span>
          <select id="st-scatter-model-select" class="lab-select" aria-label="${escapeHtml(t.scatterModelLabel)}">
            ${modelOptions}
          </select>
        </label>
      </div>
      <div class="st-selected-meta">
        <div class="st-selected-name">${escapeHtml(stationMeta)}</div>
        <div class="st-selected-stats">${escapeHtml(stationStats)}</div>
      </div>
      ${
        pairs.length === 0
          ? `<div class="lab-empty-chart">${escapeHtml(s.stScatterEmpty(t.modelLabels[modelKey] ?? modelKey))}</div>`
          : `
            <svg class="lab-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(station.name)} forecast vs observed scatter">
              ${grid.join('')}
              <line x1="${sx(min).toFixed(1)}" y1="${sy(min).toFixed(1)}" x2="${sx(max).toFixed(1)}" y2="${sy(max).toFixed(1)}" stroke="rgba(248,250,252,0.45)" stroke-dasharray="4 3" stroke-width="1.2"/>
              <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="rgba(148,163,184,0.35)" stroke-width="1"/>
              ${dots}
              <text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 4}" text-anchor="middle" fill="#cbd5e1" font-size="9.5">${escapeHtml(t.scatterAxisObs)} (${escapeHtml(unit)})</text>
              <text x="12" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" fill="#cbd5e1" font-size="9.5" transform="rotate(-90 12 ${(padT + plotH / 2).toFixed(1)})">${escapeHtml(t.scatterAxisFcst)} (${escapeHtml(unit)})</text>
            </svg>
          `
      }
    </div>
  `;
}

export function renderStationCheckSection(
  report: StationEvaluationResponse | null,
  locale: NearLocale,
  state: StationCheckViewState,
): string {
  const t = STATION_I18N[locale];
  const s = APP_I18N[locale];
  if (!report) {
    return `
      <section class="station-check-section" id="station-check-section" aria-label="${escapeHtml(t.sectionTitle)}">
        <div class="tr-header">
          <h3 class="tr-title">${escapeHtml(t.sectionTitle)}</h3>
          <p class="lab-caveat">${escapeHtml(t.sectionSubtitle)}</p>
        </div>
        <div class="lab-empty-chart">${escapeHtml(t.notAvailable)}</div>
      </section>
    `;
  }

  const suite = report.variables[state.variable] ?? report.variables.t2m;
  const mapSuite = state.variable === 't2m_raw' ? report.variables.t2m : suite;
  const unit = state.variable === 'wind' ? 'm/s' : '°C';

  const domMetrics = suite.overallByDomain[state.domain] ?? suite.overallByDomain.box;
  const domBoot = suite.bootstrapByDomain[state.domain] ?? suite.bootstrapByDomain.box ?? {};
  const vsRaw = domBoot.vsRawGfs ?? {};
  const vsCal = domBoot.vsStationCalGfs ?? {};

  const drRaw = suite.decisionRule.closerThanRawGfs;
  const drCal = suite.decisionRule.closerThanStationCalGfs;

  const validatedBadge = report.operationalArchiveCheck?.fixApplied
    ? `<span class="st-validated-badge">${escapeHtml(t.validatedOnlyBadge)}</span>`
    : '';

  const rowsHtml = SUMMARY_MODEL_ORDER.filter((m) => domMetrics?.models?.[m] && domMetrics.models[m].n > 0)
    .map((m) => {
      const st = domMetrics.models[m];
      const color = MODEL_COLORS[m] ?? '#cbd5e1';
      const label = t.modelLabels[m] ?? m;
      const isRef = m === 'era5_ref';
      const isMl = m === 'gfs_ml';
      return `
        <tr class="${isMl ? 'tr-row-selected' : isRef ? 'st-row-ref' : ''}">
          <th>
            <span class="tr-model-cell">
              <span class="model-dot" style="background:${color}"></span>
              <span>${escapeHtml(label)}</span>
            </span>
          </th>
          <td>${fmtVal(st.rmse, 3)}</td>
          <td>${fmtVal(st.mae, 3)}</td>
          <td>${fmtVal(st.bias, 3, true)}</td>
          <td>${fmtVal(st.corr, 3)}</td>
          <td>${m === 'raw_gfs' ? `<span class="tr-muted">${escapeHtml(s.trRefCell)}</span>` : fmtStationCi(vsRaw[m])}</td>
          <td>${m === 'station_cal_gfs' ? `<span class="tr-muted">${escapeHtml(s.trRefCell)}</span>` : fmtStationCi(vsCal[m])}</td>
        </tr>
      `;
    })
    .join('');

  // Pick map stations & active selected station
  const allMapStations = mapSuite?.perStation ?? [];
  const filteredStations = filterStationsForMap(allMapStations, state.domain);
  const displayStations = filteredStations.length > 0 ? filteredStations : allMapStations;
  const selectedStation =
    displayStations.find((s) => s.id === state.selectedStationId) ??
    displayStations.find((s) => s.isVietnam) ??
    displayStations[0] ??
    null;
  const scatter = selectedStation ? mapSuite?.scatterByStation?.[selectedStation.id] : undefined;

  // Operational check summary block
  const op = report.operationalArchiveCheck;
  const opVarKey = state.variable === 'wind' ? 'wind' : 't2m';
  const opDomainKey: 'vietnam' | 'box' = state.domain.startsWith('vietnam') ? 'vietnam' : 'box';
  const opDomLabel = opDomainKey === 'vietnam' ? s.stDomainShortVn : s.stDomainShortBox;
  const opVar = op?.available ? op[opVarKey] : undefined;
  const opBeforeVar = op?.beforeFix?.[opVarKey];
  const opHtml = opVar
    ? (() => {
        const bucketKeys = [
          'trained_exact_00z',
          'unseen_cycle_or_lead_00z12z',
          'unseen_valid_06z',
          'unseen_valid_18z',
        ] as const;
        const opRows = bucketKeys
          .map((bk) => {
            const lbl = s.stOpBuckets[bk] ?? bk;
            const cur = opVar.buckets?.[bk]?.[opDomainKey];
            const bef = opBeforeVar?.buckets?.[bk]?.[opDomainKey];
            if (!cur || !cur.bootstrapGfsMlVsGfs || cur.bootstrapGfsMlVsGfs.nSamples === 0) return '';
            const curDiff = cur.bootstrapGfsMlVsGfs;
            const befCell =
              bef && bef.bootstrapGfsMlVsGfs && bef.bootstrapGfsMlVsGfs.diff !== null
                ? `<td class="${bef.gfsMlSignificantlyWorse ? 'tr-sig-bad' : ''}">${fmtVal(bef.models.gfs_ml?.rmse, 3)} (${fmtVal(bef.bootstrapGfsMlVsGfs.diff, 3, true)})</td>`
                : '<td>—</td>';
            return `
              <tr>
                <th>${escapeHtml(lbl)}</th>
                <td>${fmtVal(cur.models.gfs?.rmse, 3)}</td>
                ${opBeforeVar ? befCell : ''}
                <td>${fmtVal(cur.models.gfs_ml?.rmse, 3)}</td>
                <td>${fmtStationCi(curDiff)}</td>
              </tr>
            `;
          })
          .filter(Boolean)
          .join('');
        return `
          <div class="tr-drift-box">
            <div class="tr-drift-title">${escapeHtml(t.operationalHeading)} ${validatedBadge}</div>
            <p class="lab-caveat" style="margin-bottom:6px">
              ${escapeHtml(s.stOpRunsLine(opVar.matchedRuns, opVar.cycles.join(', '), opVar.validPeriod[0] ?? '—', opVar.validPeriod[1] ?? '—'))}
              ${op.fixApplied ? ` · ${escapeHtml(s.stOpPolicyNote)}` : ''}
            </p>
            <div class="tr-table-wrap">
              <table class="tr-table tr-table-compact" aria-label="${escapeHtml(t.operationalHeading)}">
                <thead>
                  <tr>
                    <th>${escapeHtml(s.stOpBucketCol(opDomLabel))}</th>
                    <th>GFS</th>
                    ${opBeforeVar ? `<th>${escapeHtml(s.stOpBeforeCol)}</th>` : ''}
                    <th>${escapeHtml(opBeforeVar ? s.stOpAfterCol : 'GFS-ML')}</th>
                    <th>${escapeHtml(s.stOpDeltaCol)}</th>
                  </tr>
                </thead>
                <tbody>${opRows}</tbody>
              </table>
            </div>
          </div>
        `;
      })()
    : '';

  // Optional Part C experimental station-trained LightGBM block
  const exp = report.stationTrainedExperiment;
  const expVar = exp?.variables?.[opVarKey];
  const expHtml = expVar
    ? (() => {
        const subKeys = [
          'seen_stations_box',
          'unseen_holdout_box',
          'unseen_holdout_vietnam',
        ] as const;
        const subRows = subKeys
          .map((sk) => {
            const lbl = s.stExpSplits[sk] ?? sk;
            const sub = expVar.subsets?.[sk];
            if (!sub || !sub.metrics || sub.nStations === 0) return '';
            return `
              <tr>
                <th>${escapeHtml(lbl)} (${sub.nStations})</th>
                <td>${fmtVal(sub.metrics.raw_gfs?.rmse, 3)}</td>
                <td>${fmtVal(sub.metrics.station_cal_gfs?.rmse, 3)}</td>
                <td>${fmtVal(sub.metrics.gfs_ml_cnn?.rmse, 3)}</td>
                <td>${fmtVal(sub.metrics.station_lgbm?.rmse, 3)}</td>
                <td>${fmtStationCi(sub.bootstrapStationLgbmVsCnn)}</td>
              </tr>
            `;
          })
          .filter(Boolean)
          .join('');
        return `
          <div class="tr-drift-box">
            <div class="tr-drift-title">${escapeHtml(t.experimentHeading)}</div>
            <p class="lab-caveat" style="margin-bottom:6px">${escapeHtml(s.stExpNote)}</p>
            <div class="tr-table-wrap">
              <table class="tr-table tr-table-compact" aria-label="${escapeHtml(t.experimentHeading)}">
                <thead>
                  <tr>
                    <th>${escapeHtml(s.stExpSplitCol)}</th>
                    <th>${escapeHtml(t.modelLabels.raw_gfs)}</th>
                    <th>Sta-Cal</th>
                    <th>GFS-ML CNN</th>
                    <th>Sta-LGBM</th>
                    <th>LGBM − CNN (CI)</th>
                  </tr>
                </thead>
                <tbody>${subRows}</tbody>
              </table>
            </div>
          </div>
        `;
      })()
    : '';

  // Paired block-bootstrap comparison block: GFS-ML vs ECMWF IFS and ECMWF AIFS (Vietnam & Box)
  const vnBoot = suite.bootstrapByDomain.vietnam;
  const boxBoot = suite.bootstrapByDomain.box;
  const hasPairedNwp = Boolean(
    vnBoot?.vsIfs?.gfs_ml || vnBoot?.vsAifs?.gfs_ml || boxBoot?.vsIfs?.gfs_ml || boxBoot?.vsAifs?.gfs_ml,
  );
  const isWindVar = state.variable === 'wind';
  const pairedNwpHtml = hasPairedNwp
    ? `
      <div class="tr-drift-box" id="st-paired-nwp-box">
        <div class="tr-drift-title">${escapeHtml(s.stPairedHeading)}</div>
        <p class="lab-caveat" style="margin-bottom:6px">${escapeHtml(s.stPairedNote)}</p>
        <div class="tr-table-wrap">
          <table class="tr-table tr-table-compact" aria-label="${escapeHtml(s.stPairedHeading)}">
            <thead>
              <tr>
                <th>${escapeHtml(s.stPairedColDomain)}</th>
                <th>${escapeHtml(s.stPairedColVsIfs)} (${escapeHtml(unit)})</th>
                <th>${escapeHtml(s.stPairedColVsAifs)} (${escapeHtml(unit)})</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>${escapeHtml(s.stPairedDomainVn(suite.overallByDomain.vietnam?.nStations ?? 0, isWindVar))}</th>
                <td>${fmtStationCi(vnBoot?.vsIfs?.gfs_ml)}</td>
                <td>${fmtStationCi(vnBoot?.vsAifs?.gfs_ml)}</td>
              </tr>
              <tr>
                <th>${escapeHtml(s.stPairedDomainBox(suite.overallByDomain.box?.nStations ?? 0))}</th>
                <td>${fmtStationCi(boxBoot?.vsIfs?.gfs_ml)}</td>
                <td>${fmtStationCi(boxBoot?.vsAifs?.gfs_ml)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    `
    : '';

  return `
    <section class="station-check-section" id="station-check-section" aria-label="${escapeHtml(t.sectionTitle)}">
      <div class="tr-header">
        <div class="tr-header-top">
          <h3 class="tr-title">${escapeHtml(t.sectionTitle)}</h3>
          ${validatedBadge}
        </div>
        <p class="lab-caveat">${escapeHtml(t.sectionSubtitle)}</p>
        <div class="st-decision-badges">
          <span class="gate-badge ${drRaw.passed ? 'is-pass' : 'is-fail'}">${escapeHtml(drRaw.passed ? t.decisionVsRawPass : t.decisionVsRawFail)}</span>
          <span class="gate-badge ${drCal.passed ? 'is-pass' : 'is-fail'}">${escapeHtml(drCal.passed ? t.decisionVsCalPass : t.decisionVsCalFail)}</span>
        </div>
      </div>

      <div class="lab-meta-grid">
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(s.stStationsCardLabel)}</span>
          <span class="lab-meta-v">${escapeHtml(s.stStationsCardVal(domMetrics?.nStations ?? 0, report.stationCounts.includedT2mBox, report.stationCounts.includedT2mVietnam, report.stationCounts.includedWindBox, report.stationCounts.includedWindVietnam))}</span>
        </div>
        <div class="lab-meta-card">
          <span class="lab-meta-k">${escapeHtml(s.stTestCardLabel)}</span>
          <span class="lab-meta-v">${escapeHtml(s.stTestCardVal(report.testPeriod.startDate, report.testPeriod.endDate, domMetrics?.nDays ?? report.testPeriod.nDays, domMetrics?.nPairedRawGfs ?? 0))}</span>
        </div>
      </div>

      <div class="lab-controls-row">
        <label class="lab-control-field">
          <span>${escapeHtml(s.labVariable)}</span>
          <select id="st-var-select" class="lab-select" aria-label="${escapeHtml(s.labVariable)}">
            <option value="t2m" ${state.variable === 't2m' ? 'selected' : ''}>${escapeHtml(t.varTempAdj)}</option>
            <option value="t2m_raw" ${state.variable === 't2m_raw' ? 'selected' : ''}>${escapeHtml(t.varTempRaw)}</option>
            <option value="wind" ${state.variable === 'wind' ? 'selected' : ''}>${escapeHtml(t.varWind)}</option>
          </select>
        </label>
        <label class="lab-control-field">
          <span>${escapeHtml(s.labDomain)}</span>
          <select id="st-domain-select" class="lab-select" aria-label="${escapeHtml(s.labDomain)}">
            ${MAP_DOMAIN_OPTIONS.map(
              (dk) =>
                `<option value="${dk}" ${state.domain === dk ? 'selected' : ''}>${escapeHtml(t.domains[dk])}</option>`,
            ).join('')}
          </select>
        </label>
      </div>

      <div class="tr-table-wrap">
        <table class="tr-table" aria-label="${escapeHtml(t.sectionSubtitle)}">
          <thead>
            <tr>
              <th>${escapeHtml(t.colModel)}</th>
              <th>${escapeHtml(t.colRmse)} (${escapeHtml(unit)})</th>
              <th>${escapeHtml(t.colMae)}</th>
              <th>${escapeHtml(t.colBias)}</th>
              <th>${escapeHtml(t.colCorr)}</th>
              <th>${escapeHtml(t.colVsGfs)}</th>
              <th>${escapeHtml(t.colVsCal)}</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
      <p class="lab-caveat">${escapeHtml(t.sigNote)} ${escapeHtml(t.era5RefNote)}</p>

      ${pairedNwpHtml}

      <div class="lab-charts-grid">
        ${renderLeadChartSvg(report, state.variable, state.domain, locale)}
        ${renderStationMapSvg(displayStations, selectedStation?.id ?? null, unit, locale)}
        ${renderScatterSvg(selectedStation, scatter, state.scatterModel, unit, locale)}
      </div>

      ${opHtml}
      ${expHtml}

      <div class="tr-drift-box st-notes-box" role="note">
        <div class="tr-drift-title">${escapeHtml(t.notesHeading)}</div>
        <ul class="tr-drift-list">
          <li><strong>${escapeHtml(s.stNoteStationBiasLabel)}</strong> ${escapeHtml(s.stNoteStationBiasBody)}</li>
          <li><strong>${escapeHtml(s.stNoteIfsAifsLabel)}</strong> ${escapeHtml(s.stNoteIfsAifsBody)}</li>
          <li><strong>${escapeHtml(s.stNoteLocalTimeLabel)}</strong> ${escapeHtml(s.stNoteLocalTimeBody)}</li>
          <li><strong>${escapeHtml(s.stNoteVnSampleLabel)}</strong> ${escapeHtml(s.stNoteVnSampleBody(report.stationCounts.includedT2mVietnam, report.stationCounts.includedWindVietnam))}</li>
          <li><strong>${escapeHtml(s.stNoteWindHazardLabel)}</strong> ${escapeHtml(s.stNoteWindHazardBody)}</li>
          <li><strong>${escapeHtml(s.stNoteEra5Label)}</strong> ${escapeHtml(t.era5RefNote)}</li>
          <li><strong>${escapeHtml(s.stNoteRepLabel)}</strong> ${escapeHtml(s.stNoteRepBody)}</li>
          <li><strong>${escapeHtml(s.stNoteSourceLabel)}</strong> ${escapeHtml(s.stNoteSourceBody)}</li>
        </ul>
      </div>
    </section>
  `;
}
