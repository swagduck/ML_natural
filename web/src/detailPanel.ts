import {
  WEATHER_MODEL_CATALOG,
  type CycloneModelTrackPoint,
  type CycloneTimelinePoint,
  type SerializedEvent,
  type WeatherModelId,
} from '@disaster-globe/shared';
import { APP_I18N, type AppLocale } from './i18n';
import { getDisasterIconSvg, getDisasterTypeMeta } from './icons';
import {
  escapeHtml,
  formatAbsoluteTime,
  formatCoordinates,
  formatRelativeTime,
  formatSourceName,
  getSeverityDisplay,
} from './globeConfig';

interface MetricCard {
  label: string;
  value: string;
  subtext?: string;
}

function formatPopulation(pop: number): string {
  if (pop >= 1_000_000) {
    return `${(pop / 1_000_000).toFixed(2)}M`;
  }
  if (pop >= 1_000) {
    return `${(pop / 1_000).toFixed(1)}K`;
  }
  return pop.toLocaleString();
}

function buildMetricsForEvent(event: SerializedEvent, locale: AppLocale): MetricCard[] {
  const s = APP_I18N[locale];
  const metrics: MetricCard[] = [];
  const p = event.props ?? {};

  if (event.type === 'earthquake') {
    if (typeof event.magnitude === 'number') {
      metrics.push({ label: s.metricMagnitude, value: `M ${event.magnitude.toFixed(1)}` });
    }
    if (typeof p.depthKm === 'number') {
      metrics.push({ label: s.metricDepth, value: `${p.depthKm.toFixed(1)} km` });
    }
  }

  if (event.type === 'cyclone' || event.type === 'severe_storm') {
    if (typeof p.windKnots === 'number') {
      const kmh = Math.round(p.windKnots * 1.852);
      metrics.push({
        label: s.metricMaxWind,
        value: `${Math.round(p.windKnots)} kt`,
        subtext: `${kmh} km/h`,
      });
    }
    if (p.category) {
      metrics.push({ label: s.metricCategory, value: p.category });
    }
    if (typeof p.pressureHpa === 'number') {
      metrics.push({ label: s.metricCentralPressure, value: `${p.pressureHpa} hPa` });
    }
  }

  if (typeof p.areaKm2 === 'number') {
    const label =
      event.type === 'wildfire'
        ? s.metricBurnedArea
        : event.type === 'sea_lake_ice'
          ? s.metricIceArea
          : s.metricAffectedArea;
    const formatted =
      p.areaKm2 >= 100
        ? `${Math.round(p.areaKm2).toLocaleString()} km²`
        : `${p.areaKm2.toFixed(1)} km²`;
    metrics.push({ label, value: formatted });
  }

  if (p.alertLevel) {
    metrics.push({
      label: s.metricAlertLevel,
      value: p.alertLevel.charAt(0).toUpperCase() + p.alertLevel.slice(1),
    });
  }

  if (typeof p.populationExposed === 'number') {
    metrics.push({
      label: s.metricPopExposed,
      value: formatPopulation(p.populationExposed),
      subtext: s.metricPopEst(p.populationExposed.toLocaleString()),
    });
  }

  if (p.status) {
    metrics.push({
      label: s.metricStatus,
      value: p.status.charAt(0).toUpperCase() + p.status.slice(1),
    });
  }

  if (metrics.length === 0) {
    const sev = getSeverityDisplay(event.severity);
    metrics.push({ label: s.metricSeverity, value: `${s.severityLabel[event.severity]} (${sev.level}/3)` });
    metrics.push({ label: s.metricReportingAgency, value: formatSourceName(event.source) });
  }

  return metrics;
}

function buildCycloneTimelinePoints(event: SerializedEvent): CycloneTimelinePoint[] {
  if (event.props?.timeline && event.props.timeline.length > 0) {
    return event.props.timeline;
  }

  const points: CycloneTimelinePoint[] = [];
  if (event.track?.coordinates) {
    event.track.coordinates.forEach((coord, idx) => {
      points.push({
        label: `Past #${idx + 1}`,
        coordinates: [coord[0], coord[1]],
        forecast: false,
      });
    });
  }
  if (event.forecastTrack?.coordinates) {
    event.forecastTrack.coordinates.forEach((coord, idx) => {
      points.push({
        label: `Forecast #${idx + 1}`,
        coordinates: [coord[0], coord[1]],
        forecast: true,
      });
    });
  }
  return points;
}

function formatCompactLatLon(lat: number, lon: number): string {
  const latStr = `${Math.abs(lat).toFixed(1)}°${lat >= 0 ? 'N' : 'S'}`;
  const lonStr = `${Math.abs(lon).toFixed(1)}°${lon >= 0 ? 'E' : 'W'}`;
  return `${latStr}, ${lonStr}`;
}

function renderModelTracksTableHtml(event: SerializedEvent, locale: AppLocale): string {
  if (event.type !== 'cyclone') return '';
  const tracks = event.props?.modelTracks;
  if (!tracks || tracks.length === 0) return '';
  const s = APP_I18N[locale];

  const activeModels: WeatherModelId[] = tracks.map((t) => t.model);
  const byModelLead = new Map<string, CycloneModelTrackPoint>();
  const leadSet = new Set<number>();
  let anyError = false;
  let truthLevel: string | null = null;

  for (const track of tracks) {
    for (const pt of track.points) {
      if (pt.leadH % 12 === 0 || pt.leadH === 6) {
        leadSet.add(pt.leadH);
      }
      byModelLead.set(`${track.model}:${pt.leadH}`, pt);
      if (typeof pt.errorKm === 'number') {
        anyError = true;
        if (pt.errorTruthLevel) truthLevel = pt.errorTruthLevel;
      }
    }
  }

  const leads = Array.from(leadSet).sort((a, b) => a - b);
  if (leads.length === 0) return '';

  const legendHtml = tracks
    .map((t) => {
      const desc = WEATHER_MODEL_CATALOG[t.model];
      const lostText =
        typeof t.lostAtLeadH === 'number' ? s.modelTracksLostAt(t.lostAtLeadH) : '';
      return `
        <span class="model-track-pill">
          <span class="model-dot" style="background: ${desc?.color ?? '#38bdf8'}"></span>
          <span>${escapeHtml(desc?.shortLabel ?? t.model.toUpperCase())}${escapeHtml(lostText)}</span>
        </span>
      `;
    })
    .join('');

  const headerCols = activeModels
    .map((m) => {
      const desc = WEATHER_MODEL_CATALOG[m];
      return `<th style="color: ${desc?.color ?? '#e2e8f0'}">${escapeHtml(desc?.shortLabel ?? m.toUpperCase())}</th>`;
    })
    .join('');

  const rowsHtml = leads
    .map((lh) => {
      const cells = activeModels
        .map((m) => {
          const pt = byModelLead.get(`${m}:${lh}`);
          if (!pt) {
            return '<td class="track-cell-empty">—</td>';
          }
          const errTag =
            typeof pt.errorKm === 'number'
              ? `<span class="track-err-chip">${Math.round(pt.errorKm)} km</span>`
              : '';
          return `
            <td>
              <div class="track-cell-coord">${escapeHtml(formatCompactLatLon(pt.lat, pt.lon))}</div>
              <div class="track-cell-sub">${Math.round(pt.mslpHpa)} hPa ${errTag}</div>
            </td>
          `;
        })
        .join('');

      return `
        <tr>
          <th scope="row">+${lh}h</th>
          ${cells}
        </tr>
      `;
    })
    .join('');

  const truthCaption = anyError
    ? `<span class="timeline-summary">${escapeHtml(s.modelTracksErrorsVs(truthLevel === 'final'))}</span>`
    : `<span class="timeline-summary">${escapeHtml(s.modelTracksVortexNote)}</span>`;

  return `
    <section class="detail-section" aria-label="${escapeHtml(s.modelTracksTitle)}">
      <div class="detail-section-header">
        <h3 class="detail-section-title">${escapeHtml(s.modelTracksTitle)}</h3>
        ${truthCaption}
      </div>
      <div class="model-track-legend">${legendHtml}</div>
      <div class="model-track-table-wrap">
        <table class="model-track-table">
          <thead>
            <tr>
              <th>${escapeHtml(s.modelTracksLead)}</th>
              ${headerCols}
            </tr>
          </thead>
          <tbody>
            ${rowsHtml}
          </tbody>
        </table>
      </div>
    </section>
  `;
}

function renderCycloneTimelineHtml(event: SerializedEvent, locale: AppLocale): string {
  if (event.type !== 'cyclone') {
    return '';
  }
  const s = APP_I18N[locale];

  const allPoints = buildCycloneTimelinePoints(event);
  if (allPoints.length === 0) {
    return `
      <section class="detail-section" aria-label="${escapeHtml(s.timelineTitle)}">
        <h3 class="detail-section-title">${escapeHtml(s.timelineTitle)}</h3>
        <p class="detail-muted">${escapeHtml(s.timelineNoPositions)}</p>
      </section>
    `;
  }

  const pastPoints = allPoints.filter((pt) => !pt.forecast);
  const forecastPoints = allPoints.filter((pt) => pt.forecast);

  const compress = (list: CycloneTimelinePoint[], maxItems: number): CycloneTimelinePoint[] => {
    if (list.length <= maxItems) return list;
    const step = (list.length - 1) / (maxItems - 1);
    const sampled: CycloneTimelinePoint[] = [];
    for (let i = 0; i < maxItems; i++) {
      sampled.push(list[Math.round(i * step)]);
    }
    return sampled;
  };

  const displayed = [...compress(pastPoints, 5), ...compress(forecastPoints, 5)];

  const itemsHtml = displayed
    .map((pt) => {
      const timeText = pt.label
        ? pt.label
        : pt.time
          ? formatAbsoluteTime(pt.time)
          : pt.forecast
            ? s.timelineLabelForecast
            : s.timelineLabelObserved;
      const metaBits: string[] = [];
      if (pt.category) metaBits.push(pt.category);
      if (typeof pt.windKnots === 'number') metaBits.push(`${Math.round(pt.windKnots)} kt`);
      metaBits.push(formatCoordinates(pt.coordinates));

      return `
        <li class="timeline-item ${pt.forecast ? 'timeline-forecast' : 'timeline-past'}">
          <span class="timeline-dot" aria-hidden="true"></span>
          <div class="timeline-body">
            <div class="timeline-row">
              <span class="timeline-time">${escapeHtml(timeText)}</span>
              <span class="timeline-tag">${escapeHtml(pt.forecast ? s.timelineTagForecast : s.timelineTagPast)}</span>
            </div>
            <div class="timeline-meta">${escapeHtml(metaBits.join(' · '))}</div>
          </div>
        </li>
      `;
    })
    .join('');

  return `
    <section class="detail-section" aria-label="${escapeHtml(s.timelineTitle)}">
      <div class="detail-section-header">
        <h3 class="detail-section-title">${escapeHtml(s.timelinePastForecastTitle)}</h3>
        <span class="timeline-summary">${escapeHtml(s.timelineSummaryCounts(pastPoints.length, forecastPoints.length))}</span>
      </div>
      <ol class="cyclone-timeline">${itemsHtml}</ol>
    </section>
  `;
}

export interface DetailPanelController {
  showEvent(event: SerializedEvent, loadingDetails: boolean): void;
  update(event: SerializedEvent): void;
  showDetailError(message: string): void;
  clear(): void;
  hasEvent(): boolean;
  setLocale(locale: AppLocale): void;
}

export function createDetailPanel(contentEl: HTMLElement): DetailPanelController {
  let currentEvent: SerializedEvent | null = null;
  let lastLoadingDetails = false;
  let lastErrorNote: string | undefined;
  let locale: AppLocale = 'en';

  const renderEmpty = (): void => {
    contentEl.innerHTML = `
      <div class="detail-empty">
        <p>${escapeHtml(APP_I18N[locale].detailEmpty)}</p>
      </div>
    `;
  };

  const renderEvent = (event: SerializedEvent, loadingDetails: boolean, errorNote?: string): void => {
    lastLoadingDetails = loadingDetails;
    lastErrorNote = errorNote;
    const s = APP_I18N[locale];
    const typeMeta = getDisasterTypeMeta(event.type);
    const typeLabel = s.typeSingular[event.type] ?? typeMeta.label;
    const sev = getSeverityDisplay(event.severity);
    const sevLabel = s.severityLabel[event.severity] ?? sev.label;
    const metrics = buildMetricsForEvent(event, locale);

    const sources = [formatSourceName(event.source)];
    if (event.alsoReportedBy && event.alsoReportedBy.length > 0) {
      for (const alias of event.alsoReportedBy) {
        const label = formatSourceName(alias.source);
        if (!sources.includes(label)) {
          sources.push(label);
        }
      }
    }

    const locationText = event.props?.country?.trim() || s.detailOpenOcean;
    const coordsText = formatCoordinates(event.geometry.coordinates);

    const showUpdated =
      Math.abs(Date.parse(event.updatedTime) - Date.parse(event.startTime)) > 60_000;

    const metricsHtml = metrics
      .map(
        (m) => `
          <div class="metric-card">
            <span class="metric-label">${escapeHtml(m.label)}</span>
            <span class="metric-value">${escapeHtml(m.value)}</span>
            ${m.subtext ? `<span class="metric-subtext">${escapeHtml(m.subtext)}</span>` : ''}
          </div>
        `,
      )
      .join('');

    const descriptionHtml = loadingDetails
      ? `<p class="detail-loading">${escapeHtml(s.detailLoading)}</p>`
      : errorNote
        ? `<p class="detail-muted">${escapeHtml(errorNote)}</p>`
        : event.props?.description
          ? `<p class="detail-description">${escapeHtml(event.props.description)}</p>`
          : `<p class="detail-muted">${escapeHtml(s.detailNoNarrative)}</p>`;

    const modelTracksHtml = renderModelTracksTableHtml(event, locale);
    const timelineHtml = renderCycloneTimelineHtml(event, locale);

    contentEl.innerHTML = `
      <div class="detail-type-row">
        <span class="detail-type-pill" style="color: ${typeMeta.accent}; border-color: ${typeMeta.accent}44; background: ${typeMeta.accent}18">
          ${getDisasterIconSvg(event.type, 16)}
          <span>${escapeHtml(typeLabel)}</span>
        </span>
        <span class="detail-severity-pill" style="color: ${sev.color}; background: ${sev.bgColor}; border-color: ${sev.color}44">
          <span class="sev-dot" style="background: ${sev.color}"></span>
          ${escapeHtml(s.detailSevTag(sevLabel, sev.level))}
        </span>
      </div>

      <h2 id="detail-panel-title" class="detail-title">${escapeHtml(event.title)}</h2>

      <div class="detail-meta-list">
        <div class="detail-meta-item">
          <span class="detail-meta-label">${escapeHtml(s.detailTime)}</span>
          <span class="detail-meta-value">
            <strong>${escapeHtml(formatRelativeTime(event.startTime, locale))}</strong>
            <span class="detail-meta-sub">${escapeHtml(formatAbsoluteTime(event.startTime, locale))}</span>
          </span>
        </div>
        ${
          showUpdated
            ? `
          <div class="detail-meta-item">
            <span class="detail-meta-label">${escapeHtml(s.detailUpdated)}</span>
            <span class="detail-meta-value">
              ${escapeHtml(formatRelativeTime(event.updatedTime, locale))}
              <span class="detail-meta-sub">${escapeHtml(formatAbsoluteTime(event.updatedTime, locale))}</span>
            </span>
          </div>
        `
            : ''
        }
        <div class="detail-meta-item">
          <span class="detail-meta-label">${escapeHtml(s.detailLocation)}</span>
          <span class="detail-meta-value">
            <strong>${escapeHtml(locationText)}</strong>
            <span class="detail-meta-sub">${escapeHtml(coordsText)}</span>
          </span>
        </div>
      </div>

      <section class="detail-section" aria-label="${escapeHtml(s.detailKeyMetrics)}">
        <h3 class="detail-section-title">${escapeHtml(s.detailKeyMetrics)}</h3>
        <div class="metrics-grid">${metricsHtml}</div>
      </section>

      <section class="detail-section" aria-label="${escapeHtml(s.detailSummary)}">
        <h3 class="detail-section-title">${escapeHtml(s.detailSummary)}</h3>
        ${descriptionHtml}
      </section>

      ${modelTracksHtml}
      ${timelineHtml}

      <footer class="detail-credit">
        <span>${escapeHtml(s.detailReportedBy(sources.join(', ')))}</span>
        <span class="detail-id">ID: ${escapeHtml(event.sourceId)}</span>
      </footer>
    `;
  };

  return {
    showEvent(event: SerializedEvent, loadingDetails: boolean): void {
      currentEvent = event;
      renderEvent(event, loadingDetails);
      contentEl.scrollTop = 0;
    },

    update(event: SerializedEvent): void {
      if (!currentEvent) {
        return;
      }
      currentEvent = event;
      renderEvent(event, false);
    },

    showDetailError(message: string): void {
      if (!currentEvent) {
        return;
      }
      renderEvent(currentEvent, false, message);
    },

    clear(): void {
      currentEvent = null;
      renderEmpty();
    },

    hasEvent: () => currentEvent !== null,

    setLocale(next: AppLocale): void {
      if (locale === next) return;
      locale = next;
      if (currentEvent) {
        renderEvent(currentEvent, lastLoadingDetails, lastErrorNote);
      } else {
        renderEmpty();
      }
    },
  };
}
