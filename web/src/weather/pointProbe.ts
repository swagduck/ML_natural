import * as THREE from 'three';
import type { PointProbeResult } from './weatherTextureManager';
import { escapeHtml, formatCoordinates } from '../globeConfig';
import { APP_I18N, type AppLocale } from '../i18n';

const RAD2DEG = 180 / Math.PI;

export interface GlobeSurfacePicker {
  pickLatLng(
    clientX: number,
    clientY: number,
    viewportWidth: number,
    viewportHeight: number,
    camera: THREE.Camera,
    outLatLng: [number, number],
  ): boolean;
}

/**
 * Analytic ray-sphere intersection against the globe centered at origin (0,0,0).
 * Allocates zero objects per call and uses the inverse of three-globe's polar2Cartesian.
 */
export function createGlobeSurfacePicker(globeRadius: number): GlobeSurfacePicker {
  const _raycaster = new THREE.Raycaster();
  const _ndc = new THREE.Vector2();
  const _hit = new THREE.Vector3();
  const r2 = globeRadius * globeRadius;

  return {
    pickLatLng(clientX, clientY, viewportWidth, viewportHeight, camera, outLatLng): boolean {
      if (viewportWidth <= 0 || viewportHeight <= 0) return false;

      _ndc.set((clientX / viewportWidth) * 2 - 1, -(clientY / viewportHeight) * 2 + 1);
      _raycaster.setFromCamera(_ndc, camera);

      const o = _raycaster.ray.origin;
      const d = _raycaster.ray.direction;

      const b = o.dot(d);
      const c = o.lengthSq() - r2;
      const disc = b * b - c;
      if (disc < 0) {
        return false;
      }

      const t = -b - Math.sqrt(disc);
      if (t <= 0) {
        return false;
      }

      _hit.copy(d).multiplyScalar(t).add(o);

      const lat = 90 - Math.acos(Math.max(-1, Math.min(1, _hit.y / globeRadius))) * RAD2DEG;
      let lng = 90 - Math.atan2(_hit.z, _hit.x) * RAD2DEG;
      if (lng > 180) lng -= 360;
      if (lng < -180) lng += 360;

      outLatLng[0] = lat;
      outLatLng[1] = lng;
      return true;
    },
  };
}

export function formatPointProbeHtml(probe: PointProbeResult, locale: AppLocale = 'en'): string {
  const s = APP_I18N[locale];
  const rows: string[] = [];

  if (probe.change) {
    const c = probe.change;
    const sign = c.delta >= 0 ? '+' : '';
    const deltaColor = c.delta > 0.05 ? '#fbbf24' : c.delta < -0.05 ? '#38bdf8' : '#e2e8f0';
    rows.push(`
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(c.label)} (${escapeHtml(c.nowLabel)})</span>
        <span class="probe-val">${c.valueNow.toFixed(1)} ${escapeHtml(c.unit)}</span>
      </div>
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(s.probeRef)} (${escapeHtml(c.refLabel)})</span>
        <span class="probe-val">${c.valueRef.toFixed(1)} ${escapeHtml(c.unit)}</span>
      </div>
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(s.probeChange)}</span>
        <span class="probe-val" style="color: ${deltaColor}">${sign}${c.delta.toFixed(1)} ${escapeHtml(c.unit)}</span>
      </div>
    `);
  }

  if (probe.diff) {
    const sign = probe.diff.delta >= 0 ? '+' : '';
    const d = probe.diff;
    rows.push(`
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(d.modelALabel)} − ${escapeHtml(d.modelBLabel)}</span>
        <span class="probe-val">${sign}${d.delta.toFixed(1)} ${escapeHtml(d.unit)}</span>
      </div>
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(d.modelALabel)}</span>
        <span class="probe-val">${d.valueA.toFixed(1)} ${escapeHtml(d.unit)}</span>
      </div>
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(d.modelBLabel)}</span>
        <span class="probe-val">${d.valueB.toFixed(1)} ${escapeHtml(d.unit)}</span>
      </div>
    `);
  }

  if (probe.wind) {
    rows.push(`
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(s.probeWind)}</span>
        <span class="probe-val">${probe.wind.speedMs.toFixed(1)} m/s <span class="probe-sub">(${Math.round(probe.wind.speedKt)} kt ${probe.wind.compass})</span></span>
      </div>
    `);
  }

  if (probe.tempC !== undefined) {
    rows.push(`
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(s.probeTemp)}</span>
        <span class="probe-val">${probe.tempC.toFixed(1)} °C</span>
      </div>
    `);
  }

  if (probe.cloudPct !== undefined) {
    rows.push(`
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(s.probeClouds)}</span>
        <span class="probe-val">${Math.round(probe.cloudPct)}%</span>
      </div>
    `);
  }

  if (probe.precipMmH !== undefined) {
    rows.push(`
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(s.probePrecip)}</span>
        <span class="probe-val">${probe.precipMmH < 0.05 ? '0.0' : probe.precipMmH.toFixed(1)} mm/h</span>
      </div>
    `);
  }

  if (probe.pressureHpa !== undefined) {
    rows.push(`
      <div class="probe-row">
        <span class="probe-label">${escapeHtml(s.probeMslp)}</span>
        <span class="probe-val">${probe.pressureHpa.toFixed(1)} hPa</span>
      </div>
    `);
  }

  if (rows.length === 0) {
    return '';
  }

  return `
    <div class="eq-tooltip probe-tooltip">
      <div class="probe-coords">${escapeHtml(formatCoordinates([probe.lng, probe.lat]))}</div>
      ${rows.join('')}
    </div>
  `;
}
