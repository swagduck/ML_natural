import type { EventSeverity, SerializedEvent } from '@disaster-globe/shared';
import { getDisasterIconSvg, getDisasterTypeMeta } from './icons';

export interface SeverityDisplay {
  level: EventSeverity;
  label: string;
  color: string;
  bgColor: string;
}

export const SEVERITY_DISPLAY: Record<EventSeverity, SeverityDisplay> = {
  0: { level: 0, label: 'Minor', color: '#38bdf8', bgColor: 'rgba(56, 189, 248, 0.16)' },
  1: { level: 1, label: 'Light', color: '#facc15', bgColor: 'rgba(250, 204, 21, 0.16)' },
  2: { level: 2, label: 'Strong', color: '#f97316', bgColor: 'rgba(249, 115, 22, 0.18)' },
  3: { level: 3, label: 'Major', color: '#ef4444', bgColor: 'rgba(239, 68, 68, 0.2)' },
};

const SOURCE_LABELS: Record<string, string> = {
  usgs: 'USGS',
  gdacs: 'GDACS',
  eonet: 'NASA EONET',
};

export function formatSourceName(source: string): string {
  return SOURCE_LABELS[source.toLowerCase()] ?? source.toUpperCase();
}

export function getSeverityDisplay(severity: EventSeverity): SeverityDisplay {
  return SEVERITY_DISPLAY[severity] ?? SEVERITY_DISPLAY[0];
}

export function getSeverityColor(severity: EventSeverity): string {
  return getSeverityDisplay(severity).color;
}

/**
 * Computes point radius on the globe: earthquakes scale by magnitude,
 * other event types scale by severity and intensity metrics.
 */
export function getEventPointRadius(event: SerializedEvent): number {
  if (typeof event.magnitude === 'number' && Number.isFinite(event.magnitude)) {
    const safeMag = Math.max(0, event.magnitude);
    return Math.max(0.18, Math.min(1.25, 0.12 + Math.pow(safeMag, 1.35) * 0.068));
  }
  const bySev = [0.28, 0.44, 0.68, 0.94];
  return bySev[event.severity] ?? 0.36;
}

/**
 * Computes 3D point altitude on the globe: earthquakes scale by magnitude,
 * other event types scale cleanly by severity.
 */
export function getEventPointAltitude(event: SerializedEvent): number {
  if (typeof event.magnitude === 'number' && Number.isFinite(event.magnitude)) {
    const safeMag = Math.max(0, event.magnitude);
    return Math.max(0.012, Math.min(0.4, 0.008 + Math.pow(safeMag, 1.85) * 0.0075));
  }
  const bySev = [0.025, 0.06, 0.13, 0.24];
  return bySev[event.severity] ?? 0.05;
}

export function escapeHtml(value: string): string {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

export function formatRelativeTime(isoDate: string): string {
  const timestamp = Date.parse(isoDate);
  if (Number.isNaN(timestamp)) {
    return 'Unknown time';
  }

  const diffSeconds = Math.max(0, Math.floor((Date.now() - timestamp) / 1000));
  if (diffSeconds < 60) {
    return `${diffSeconds}s ago`;
  }
  const diffMinutes = Math.floor(diffSeconds / 60);
  if (diffMinutes < 60) {
    return `${diffMinutes}m ago`;
  }
  const diffHours = Math.floor(diffMinutes / 60);
  if (diffHours < 24) {
    const remMinutes = diffMinutes % 60;
    return remMinutes > 0 ? `${diffHours}h ${remMinutes}m ago` : `${diffHours}h ago`;
  }
  const diffDays = Math.floor(diffHours / 24);
  return `${diffDays}d ago`;
}

export function formatAbsoluteTime(isoDate: string): string {
  const parsed = new Date(isoDate);
  if (Number.isNaN(parsed.getTime())) {
    return 'Unknown';
  }
  return parsed.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    timeZoneName: 'short',
  });
}

export function formatCoordinates(coords: [number, number] | [number, number, number]): string {
  const [lng, lat] = coords;
  const latDir = lat >= 0 ? 'N' : 'S';
  const lngDir = lng >= 0 ? 'E' : 'W';
  return `${Math.abs(lat).toFixed(2)}°${latDir}, ${Math.abs(lng).toFixed(2)}°${lngDir}`;
}

/**
 * Returns a concise primary metric badge for list rows and tooltips.
 */
export function getPrimaryMetricBadge(event: SerializedEvent): string | null {
  if (typeof event.magnitude === 'number' && Number.isFinite(event.magnitude)) {
    return `M ${event.magnitude.toFixed(1)}`;
  }
  if (typeof event.props?.windKnots === 'number') {
    return `${Math.round(event.props.windKnots)} kt`;
  }
  if (typeof event.props?.areaKm2 === 'number') {
    return event.props.areaKm2 >= 100
      ? `${Math.round(event.props.areaKm2).toLocaleString()} km²`
      : `${event.props.areaKm2.toFixed(1)} km²`;
  }
  if (event.props?.alertLevel) {
    return `${event.props.alertLevel.toUpperCase()} alert`;
  }
  return null;
}

export function getEventKey(event: SerializedEvent): string {
  return event.id ?? `${event.source}:${event.sourceId}`;
}

export function formatEventTooltip(event: SerializedEvent): string {
  const sev = getSeverityDisplay(event.severity);
  const typeMeta = getDisasterTypeMeta(event.type);
  const metric = getPrimaryMetricBadge(event);
  const relative = formatRelativeTime(event.startTime);
  const absolute = formatAbsoluteTime(event.startTime);

  return `
    <div class="eq-tooltip">
      <div class="eq-tooltip-type" style="color: ${typeMeta.accent}">
        ${getDisasterIconSvg(event.type, 14)}
        <span>${escapeHtml(typeMeta.label)}</span>
      </div>
      <div class="eq-tooltip-title">${escapeHtml(event.title)}</div>
      <div class="eq-tooltip-row">
        <span class="eq-tooltip-mag">${metric ? escapeHtml(metric) : escapeHtml(event.props?.country || formatCoordinates(event.geometry.coordinates))}</span>
        <span class="eq-tooltip-sev" style="color: ${sev.color}">
          <span class="eq-tooltip-dot" style="background: ${sev.color}"></span>
          ${sev.label} (${sev.level})
        </span>
      </div>
      <div class="eq-tooltip-row">
        <span>${escapeHtml(absolute)}</span>
        <span>${escapeHtml(relative)}</span>
      </div>
      <div class="eq-tooltip-cta">Click to inspect details</div>
    </div>
  `;
}
