import {
  WEATHER_MODEL_CATALOG,
  type EventType,
  type SerializedEvent,
  type WeatherModelId,
} from '@disaster-globe/shared';
import { escapeHtml, formatCoordinates } from '../globeConfig';
import { APP_I18N, loadInitialLocale, saveLocalePreference } from '../i18n';
import { getDisasterIconSvg, getDisasterTypeMeta } from '../icons';
import {
  loadOfflineCities,
  searchCities,
  type CityEntry,
} from './citySearch';
import { normalizeLon, validateCoordinates } from './geo';
import { NEAR_I18N, type NearLocale } from './i18n';
import {
  clearRememberedLocation,
  loadRememberedLocation,
  saveRememberedLocation,
  type UserLocation,
} from './locationStore';
import type { LocationForecastSeries } from './locationWeatherSampler';
import {
  DEFAULT_RADIUS_KM,
  RADIUS_PRESETS_KM,
  type RadiusPresetKm,
} from './relevanceConfig';
import type { NearbyHazard, NearbyReport } from './relevanceEngine';

export interface NearMePanelCallbacks {
  onLocationChange(location: UserLocation | null): void;
  onRadiusChange(radiusKm: RadiusPresetKm): void;
  onLocaleChange(locale: NearLocale): void;
  onPickModeChange(active: boolean): void;
  onSelectHazard(event: SerializedEvent): void;
  onTypeFilterChange(type: EventType | 'all'): void;
  onRequestFlyToLocation(lat: number, lon: number): void;
}

export interface NearMePanelController {
  getLocation(): UserLocation | null;
  getRadiusKm(): RadiusPresetKm;
  getLocale(): NearLocale;
  isPickingOnGlobe(): boolean;
  setPickingOnGlobe(active: boolean): void;
  setLocationFromGlobePick(lat: number, lon: number): void;
  setLocationProgrammatic(loc: UserLocation | null): void;
  setRadiusKm(radiusKm: RadiusPresetKm): void;
  setLocale(locale: NearLocale): void;
  setReport(report: NearbyReport | null, sharedSelectedType: EventType | 'all'): void;
  setWeatherSeries(series: LocationForecastSeries | null, activeModelId: WeatherModelId): void;
  setUnreadBadgeCount(count: number): void;
  showAlertToast(newHazards: readonly NearbyHazard[], onOpenNearMe: () => void): void;
  dismissToast(): void;
  maybeSendBrowserNotifications(newHazards: readonly NearbyHazard[]): void;
  triggerLocateMe(): void;
  dispose(): void;
}

function formatAccuracyText(meters: number): string {
  if (meters < 1000) {
    return `${Math.round(meters)} m`;
  }
  const km = meters / 1000;
  return km < 10 ? `${km.toFixed(1)} km` : `${Math.round(km)} km`;
}

function formatShortUtc(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms)) return '—';
  const d = new Date(ms);
  const mm = String(d.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(d.getUTCDate()).padStart(2, '0');
  const hh = String(d.getUTCHours()).padStart(2, '0');
  return `${mm}/${dd} ${hh}Z`;
}

function renderWeatherSvgChart(
  series: LocationForecastSeries | null,
  activeModelId: WeatherModelId,
  locale: NearLocale,
): string {
  const s = NEAR_I18N[locale];
  const modelDesc = WEATHER_MODEL_CATALOG[activeModelId];

  if (!series || series.points.length === 0) {
    const statusText = series?.loading
      ? s.weatherLoading(series.loadedFrameCount, series.targetFrameCount)
      : s.weatherUnavailable;
    return `
      <section class="near-section near-weather-card" aria-label="${escapeHtml(s.weatherTitle)}">
        <div class="near-section-head">
          <h3 class="near-section-title">${escapeHtml(s.weatherTitle)}</h3>
          <span class="near-model-badge" style="border-color: ${modelDesc.color}66; color: ${modelDesc.color}">${escapeHtml(modelDesc.shortLabel)}</span>
        </div>
        <p class="near-muted">${escapeHtml(statusText)}</p>
        <p class="near-precision-note">${escapeHtml(s.weatherPrecisionNote)}</p>
      </section>
    `;
  }

  const pts = series.points;
  const nowPt = pts[0];
  const nowTemp = nowPt.tempC !== null ? `${nowPt.tempC.toFixed(1)}°C` : '—';
  const nowWind = nowPt.windMs !== null ? `${nowPt.windMs.toFixed(1)} m/s` : '—';
  const nowPrecip = nowPt.precipMmH !== null ? `${nowPt.precipMmH.toFixed(1)} mm/h` : '—';

  const W = 316;
  const H = 122;
  const padL = 32;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxH = Math.max(24, pts[pts.length - 1].forecastHour);
  const sx = (fh: number) => padL + (fh / maxH) * plotW;

  const temps = pts.map((p) => p.tempC).filter((v): v is number => v !== null);
  const winds = pts.map((p) => p.windMs).filter((v): v is number => v !== null);
  const precips = pts.map((p) => p.precipMmH).filter((v): v is number => v !== null);

  let minT = temps.length > 0 ? Math.min(...temps) : 0;
  let maxT = temps.length > 0 ? Math.max(...temps) : 30;
  if (maxT - minT < 4) {
    minT -= 2;
    maxT += 2;
  } else {
    minT -= 1;
    maxT += 1;
  }
  const syTemp = (t: number) => padT + plotH - ((t - minT) / Math.max(1, maxT - minT)) * plotH;

  const maxWind = Math.max(12, ...(winds.length > 0 ? winds : [12])) * 1.15;
  const syWind = (w: number) => padT + plotH - (w / maxWind) * plotH;

  const maxPrecip = Math.max(4, ...(precips.length > 0 ? precips : [4])) * 1.2;

  const precipBars = pts
    .filter((p) => p.precipMmH !== null && p.precipMmH > 0.05)
    .map((p) => {
      const h = Math.max(2, (Math.min(maxPrecip, p.precipMmH!) / maxPrecip) * (plotH * 0.45));
      const bx = sx(p.forecastHour) - 5;
      const by = padT + plotH - h;
      return `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="10" height="${h.toFixed(1)}" rx="2" fill="rgba(56,189,248,0.42)"><title>+${p.forecastHour}h: ${p.precipMmH!.toFixed(1)} mm/h</title></rect>`;
    })
    .join('');

  const tempPts = pts.filter((p) => p.tempC !== null);
  const tempPath =
    tempPts.length >= 2
      ? `<path d="${tempPts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.forecastHour).toFixed(1)},${syTemp(p.tempC!).toFixed(1)}`).join(' ')}" fill="none" stroke="#fb923c" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`
      : '';
  const tempDots = tempPts
    .map(
      (p) =>
        `<circle cx="${sx(p.forecastHour).toFixed(1)}" cy="${syTemp(p.tempC!).toFixed(1)}" r="2.3" fill="#fb923c"><title>+${p.forecastHour}h: ${p.tempC!.toFixed(1)}°C</title></circle>`,
    )
    .join('');

  const windPts = pts.filter((p) => p.windMs !== null);
  const windPath =
    windPts.length >= 2
      ? `<path d="${windPts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.forecastHour).toFixed(1)},${syWind(p.windMs!).toFixed(1)}`).join(' ')}" fill="none" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="4 3" stroke-linejoin="round"/>`
      : '';

  const xTicks = [0, 24, 48, 72, 96, 120]
    .filter((h) => h <= maxH + 1)
    .map(
      (h) =>
        `<text x="${sx(Math.min(h, maxH)).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#94a3b8" font-size="9">+${h}h</text>`,
    )
    .join('');

  const loadingBadge = series.loading
    ? `<span class="loading-pill">${escapeHtml(s.weatherLoading(series.loadedFrameCount, series.targetFrameCount))}</span>`
    : '';

  return `
    <section class="near-section near-weather-card" aria-label="${escapeHtml(s.weatherTitle)}">
      <div class="near-section-head">
        <h3 class="near-section-title">${escapeHtml(s.weatherTitle)}</h3>
        <div class="near-head-pills">
          ${loadingBadge}
          <span class="near-model-badge" style="border-color: ${modelDesc.color}66; color: ${modelDesc.color}">${escapeHtml(modelDesc.shortLabel)}</span>
        </div>
      </div>
      <div class="near-now-grid">
        <div class="near-now-item">
          <span class="near-now-k">${escapeHtml(s.weatherTemp)}</span>
          <span class="near-now-v" style="color: #fdba74">${escapeHtml(nowTemp)}</span>
        </div>
        <div class="near-now-item">
          <span class="near-now-k">${escapeHtml(s.weatherWind)}</span>
          <span class="near-now-v" style="color: #7dd3fc">${escapeHtml(nowWind)}</span>
        </div>
        <div class="near-now-item">
          <span class="near-now-k">${escapeHtml(s.weatherPrecip)}</span>
          <span class="near-now-v" style="color: #93c5fd">${escapeHtml(nowPrecip)}</span>
        </div>
      </div>
      <svg class="near-weather-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(s.weatherTitle)}">
        <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="rgba(148,163,184,0.14)" stroke-width="1"/>
        <line x1="${padL}" y1="${padT + plotH / 2}" x2="${W - padR}" y2="${padT + plotH / 2}" stroke="rgba(148,163,184,0.14)" stroke-width="1"/>
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.28)" stroke-width="1"/>
        <text x="${padL - 4}" y="${padT + 4}" text-anchor="end" fill="#fdba74" font-size="9">${Math.round(maxT)}°</text>
        <text x="${padL - 4}" y="${padT + plotH + 3}" text-anchor="end" fill="#fdba74" font-size="9">${Math.round(minT)}°</text>
        ${precipBars}
        ${windPath}
        ${tempPath}
        ${tempDots}
        ${xTicks}
      </svg>
      <div class="near-weather-legend">
        <span><i class="near-swatch-line" style="background: #fb923c"></i>${escapeHtml(s.weatherTemp)} (°C)</span>
        <span><i class="near-swatch-dash" style="border-color: #38bdf8"></i>${escapeHtml(s.weatherWind)} (m/s)</span>
        <span><i class="near-swatch-bar" style="background: rgba(56,189,248,0.55)"></i>${escapeHtml(s.weatherPrecip)} (mm/h)</span>
      </div>
      <p class="near-precision-note">${escapeHtml(s.weatherPrecisionNote)}</p>
    </section>
  `;
}

export function createNearMePanel(callbacks: NearMePanelCallbacks): NearMePanelController {
  const bodyEl = document.getElementById('near-me-body');
  const tabBtnEl = document.getElementById('tab-btn-near');
  const tabLabelEl = document.getElementById('tab-near-label');
  const tabBadgeEl = document.getElementById('near-tab-badge');
  const navNearBtn = document.getElementById('nav-near-btn');
  const navNearLabel = document.getElementById('nav-near-label');
  const navNearBadge = document.getElementById('nav-near-badge');
  const toastRegionEl = document.getElementById('near-toast-region');

  let locale: NearLocale = loadInitialLocale();
  let radiusKm: RadiusPresetKm = DEFAULT_RADIUS_KM;
  let userLocation: UserLocation | null = loadRememberedLocation();
  let rememberOnDevice = userLocation !== null;
  let pickingOnGlobe = false;
  let locating = false;
  let geoError: string | null = null;
  let notifyEnabled = false;
  let notifyNote: string | null = null;

  // Offline city search state
  let cityQuery = '';
  let cityResults: CityEntry[] = [];
  let cityActiveIdx = -1;
  let cityLoading = false;
  let cityError: string | null = null;
  let cityDropdownOpen = false;
  let cityDebounceTimer: number | null = null;

  // Report & weather state
  let latestReport: NearbyReport | null = null;
  let sharedSelectedType: EventType | 'all' = 'all';
  let latestWeatherSeries: LocationForecastSeries | null = null;
  let activeModelId: WeatherModelId = 'gfs';
  const hazardByKey = new Map<string, SerializedEvent>();

  function syncTabLabels(): void {
    const s = NEAR_I18N[locale];
    if (tabLabelEl) tabLabelEl.textContent = s.tabLabel;
    if (navNearLabel) navNearLabel.textContent = s.tabLabel;
  }

  function setUnreadBadgeCount(count: number): void {
    const show = count > 0;
    const text = count > 99 ? '99+' : String(count);
    if (tabBadgeEl) {
      tabBadgeEl.hidden = !show;
      tabBadgeEl.textContent = text;
    }
    if (navNearBadge) {
      navNearBadge.hidden = !show;
      navNearBadge.textContent = text;
    }
    if (tabBtnEl) {
      tabBtnEl.classList.toggle('has-alert', show);
    }
    if (navNearBtn) {
      navNearBtn.classList.toggle('has-alert', show);
    }
  }

  function applyLocation(next: UserLocation | null, flyTo = false): void {
    userLocation = next;
    geoError = null;
    if (next && rememberOnDevice) {
      saveRememberedLocation(next);
    } else if (!next) {
      clearRememberedLocation();
    }
    callbacks.onLocationChange(next);
    if (next && flyTo) {
      callbacks.onRequestFlyToLocation(next.lat, next.lon);
    }
    render();
  }

  function triggerLocateMe(): void {
    const s = NEAR_I18N[locale];
    const isLocalhost =
      window.location.hostname === 'localhost' ||
      window.location.hostname === '127.0.0.1' ||
      window.location.hostname === '[::1]';

    if (!window.isSecureContext && !isLocalhost) {
      geoError = s.geoErrInsecure;
      render();
      return;
    }

    if (!('geolocation' in navigator) || !navigator.geolocation) {
      geoError = s.geoErrUnsupported;
      render();
      return;
    }

    if (pickingOnGlobe) {
      pickingOnGlobe = false;
      callbacks.onPickModeChange(false);
    }

    locating = true;
    geoError = null;
    render();

    navigator.geolocation.getCurrentPosition(
      (pos) => {
        locating = false;
        const lat = pos.coords.latitude;
        const lon = normalizeLon(pos.coords.longitude);
        if (!validateCoordinates(lat, lon)) {
          geoError = NEAR_I18N[locale].geoErrUnavailable;
          render();
          return;
        }
        const accuracyMeters =
          typeof pos.coords.accuracy === 'number' && Number.isFinite(pos.coords.accuracy)
            ? pos.coords.accuracy
            : undefined;
        applyLocation(
          {
            lat,
            lon,
            source: 'gps',
            accuracyMeters,
            updatedAtMs: Date.now(),
          },
          true,
        );
      },
      (err) => {
        locating = false;
        const cur = NEAR_I18N[locale];
        if (err.code === 1) {
          geoError = cur.geoErrDenied;
        } else if (err.code === 3) {
          geoError = cur.geoErrTimeout;
        } else {
          geoError = cur.geoErrUnavailable;
        }
        render();
      },
      {
        enableHighAccuracy: false,
        timeout: 10_000,
        maximumAge: 300_000, // 5 minutes
      },
    );
  }

  async function ensureCitiesAndSearch(query: string): Promise<void> {
    cityQuery = query;
    const trimmed = query.trim();
    if (!trimmed) {
      cityResults = [];
      cityActiveIdx = -1;
      cityDropdownOpen = false;
      renderCityDropdownOnly();
      return;
    }

    cityLoading = true;
    cityError = null;
    cityDropdownOpen = true;
    renderCityDropdownOnly();

    try {
      const cities = await loadOfflineCities();
      cityLoading = false;
      if (cityQuery !== query) return;
      cityResults = searchCities(cities, trimmed, 8);
      cityActiveIdx = cityResults.length > 0 ? 0 : -1;
      cityDropdownOpen = true;
      renderCityDropdownOnly();
    } catch {
      cityLoading = false;
      cityError = NEAR_I18N[locale].cityLoadError;
      cityResults = [];
      cityActiveIdx = -1;
      renderCityDropdownOnly();
    }
  }

  function renderCityDropdownOnly(): void {
    const listEl = document.getElementById('near-city-results');
    const inputEl = document.getElementById('near-city-input') as HTMLInputElement | null;
    if (!listEl || !inputEl) return;

    const s = NEAR_I18N[locale];
    if (!cityDropdownOpen || !cityQuery.trim()) {
      listEl.hidden = true;
      listEl.innerHTML = '';
      inputEl.setAttribute('aria-expanded', 'false');
      inputEl.removeAttribute('aria-activedescendant');
      return;
    }

    inputEl.setAttribute('aria-expanded', 'true');
    listEl.hidden = false;

    if (cityLoading) {
      listEl.innerHTML = `<div class="near-city-status">${escapeHtml(s.cityLoading)}</div>`;
      return;
    }
    if (cityError) {
      listEl.innerHTML = `<div class="near-city-status near-error-text">${escapeHtml(cityError)}</div>`;
      return;
    }
    if (cityResults.length === 0) {
      listEl.innerHTML = `<div class="near-city-status">${escapeHtml(s.cityNoMatch)}</div>`;
      return;
    }

    listEl.innerHTML = cityResults
      .map((c, idx) => {
        const active = idx === cityActiveIdx;
        const altSpan = c.alt ? `<span class="near-city-alt">(${escapeHtml(c.alt)})</span>` : '';
        return `
          <button
            type="button"
            role="option"
            id="near-city-opt-${idx}"
            class="near-city-option ${active ? 'is-active' : ''}"
            data-city-idx="${idx}"
            aria-selected="${String(active)}"
          >
            <span class="near-city-main">
              <span class="near-city-name">${escapeHtml(c.name)} ${altSpan}</span>
              <span class="near-city-coords">${escapeHtml(formatCoordinates([c.lon, c.lat]))}</span>
            </span>
            <span class="near-city-cc">${escapeHtml(c.country)}</span>
          </button>
        `;
      })
      .join('');

    if (cityActiveIdx >= 0) {
      inputEl.setAttribute('aria-activedescendant', `near-city-opt-${cityActiveIdx}`);
    } else {
      inputEl.removeAttribute('aria-activedescendant');
    }
  }

  function selectCityEntry(city: CityEntry): void {
    cityQuery = '';
    cityResults = [];
    cityActiveIdx = -1;
    cityDropdownOpen = false;
    if (pickingOnGlobe) {
      pickingOnGlobe = false;
      callbacks.onPickModeChange(false);
    }
    const label = city.alt ? `${city.name} (${city.alt}), ${city.country}` : `${city.name}, ${city.country}`;
    applyLocation(
      {
        lat: city.lat,
        lon: city.lon,
        source: 'city',
        label,
        updatedAtMs: Date.now(),
      },
      true,
    );
  }

  function renderHazardCard(h: NearbyHazard): string {
    const s = NEAR_I18N[locale];
    const meta = getDisasterTypeMeta(h.type);
    const levelText = s.levelLabel[h.level];
    const distLabel =
      h.distanceKm < 10
        ? `${h.distanceKm.toFixed(1)} km`
        : `${Math.round(h.distanceKm).toLocaleString()} km`;

    let cycloneRowsHtml = '';
    if (h.cyclone && h.cyclone.approaches.length > 0) {
      const approachPills = h.cyclone.approaches
        .map((a) => {
          const leadStr =
            a.leadH !== null ? `+${Math.round(a.leadH)}h` : formatShortUtc(a.timeMs);
          const timeStr = a.timeMs !== null ? ` (${formatShortUtc(a.timeMs)})` : '';
          const wxParts: string[] = [];
          if (a.localWeather?.windMs !== null && a.localWeather?.windMs !== undefined) {
            const kt = Math.round(a.localWeather.windMs * 1.94384);
            wxParts.push(`${a.localWeather.windMs.toFixed(0)} m/s (${kt} kt)`);
          }
          if (a.localWeather?.pressureHpa !== null && a.localWeather?.pressureHpa !== undefined) {
            wxParts.push(`${Math.round(a.localWeather.pressureHpa)} hPa`);
          }
          const wxHtml =
            wxParts.length > 0
              ? `<span class="near-cyclone-wx">${escapeHtml(s.cycloneLocalWeatherAtApproach)}: ${escapeHtml(wxParts.join(' · '))}</span>`
              : '';
          return `
            <div class="near-cyclone-row ${a.withinTrackRadius ? 'is-within' : ''}">
              <span class="near-cyclone-model">
                <span class="model-dot" style="background: ${a.color}"></span>
                <strong>${escapeHtml(a.label)}</strong>
              </span>
              <span class="near-cyclone-stat">${Math.round(a.distanceKm).toLocaleString()} km · ${escapeHtml(leadStr)}${escapeHtml(timeStr)}</span>
              ${wxHtml}
            </div>
          `;
        })
        .join('');

      cycloneRowsHtml = `
        <div class="near-cyclone-box">
          <div class="near-cyclone-head">
            <span>${escapeHtml(s.cycloneApproach)}</span>
            <span>${escapeHtml(s.cycloneCurrent)}: ${Math.round(h.cyclone.currentDistanceKm).toLocaleString()} km</span>
          </div>
          ${approachPills}
        </div>
      `;
    }

    return `
      <button
        type="button"
        class="near-hazard-card near-level-${h.level}"
        data-near-event-key="${escapeHtml(h.key)}"
      >
        <div class="near-card-top">
          <span class="near-card-icon" style="color: ${meta.accent}">${getDisasterIconSvg(h.type, 16)}</span>
          <span class="near-card-summary">${escapeHtml(h.summaryLine)}</span>
          <span class="near-level-badge near-badge-${h.level}">${escapeHtml(levelText)}</span>
        </div>
        <div class="near-card-title">${escapeHtml(h.event.title)}</div>
        <div class="near-card-meta">
          <span>${escapeHtml(distLabel)} ${escapeHtml(s.compass[h.compass])}</span>
          <span class="meta-sep">•</span>
          <span>${escapeHtml(s.formatAge(h.ageMs))}</span>
          <span class="meta-sep">•</span>
          <span>${escapeHtml(APP_I18N[locale].nearSevShort(h.severity))}</span>
        </div>
        ${cycloneRowsHtml}
      </button>
    `;
  }

  function render(): void {
    syncTabLabels();
    if (!bodyEl) return;

    const s = NEAR_I18N[locale];
    const prevInputFocused = document.activeElement?.id === 'near-city-input';
    const prevSelStart = prevInputFocused
      ? (document.activeElement as HTMLInputElement).selectionStart
      : null;

    // 1. Header row (EN/VI toggle + privacy notice)
    const headerHtml = `
      <div class="near-top-row">
        <span class="near-panel-heading">${escapeHtml(s.panelTitle)}</span>
        <div class="near-lang-group" role="group" aria-label="Language">
          <button type="button" class="near-lang-btn ${locale === 'en' ? 'is-active' : ''}" data-near-lang="en" aria-pressed="${locale === 'en'}">EN</button>
          <button type="button" class="near-lang-btn ${locale === 'vi' ? 'is-active' : ''}" data-near-lang="vi" aria-pressed="${locale === 'vi'}">VI</button>
        </div>
      </div>
      <p class="near-privacy-note" role="note">${escapeHtml(s.privacyNote)}</p>
    `;

    // 2. Location actions (Locate me, Pick on globe, City search, Remember/Forget/Clear)
    const locActionsHtml = `
      <div class="near-loc-actions">
        <button
          id="near-locate-btn"
          type="button"
          class="near-action-btn near-primary-btn"
          ${locating ? 'disabled' : ''}
        >
          ${escapeHtml(locating ? s.locating : s.locateMe)}
        </button>
        <button
          id="near-pick-btn"
          type="button"
          class="near-action-btn ${pickingOnGlobe ? 'is-active' : ''}"
          aria-pressed="${String(pickingOnGlobe)}"
        >
          ${escapeHtml(pickingOnGlobe ? s.cancelPick : s.pickOnGlobe)}
        </button>
        ${
          userLocation
            ? `<button id="near-clear-btn" type="button" class="near-action-btn near-subtle-btn">${escapeHtml(s.clearLocation)}</button>`
            : ''
        }
      </div>
      ${
        pickingOnGlobe
          ? `<div class="near-pick-banner" role="status">${escapeHtml(s.pickingActive)}</div>`
          : ''
      }
      <div class="near-city-wrap">
        <input
          id="near-city-input"
          class="search-input near-city-input"
          type="search"
          role="combobox"
          autocomplete="off"
          aria-autocomplete="list"
          aria-expanded="${String(cityDropdownOpen && Boolean(cityQuery.trim()))}"
          aria-controls="near-city-results"
          aria-label="${escapeHtml(s.cityPlaceholder)}"
          placeholder="${escapeHtml(s.cityPlaceholder)}"
          value="${escapeHtml(cityQuery)}"
        />
        <div id="near-city-results" class="near-city-results" role="listbox" ${cityDropdownOpen && cityQuery.trim() ? '' : 'hidden'}></div>
      </div>
      ${geoError ? `<p class="error-banner" role="alert">${escapeHtml(geoError)}</p>` : ''}
      <div class="near-storage-row">
        <label class="near-checkbox-label">
          <input id="near-remember-cb" type="checkbox" class="layer-checkbox" ${rememberOnDevice ? 'checked' : ''} />
          <span>${escapeHtml(s.rememberDevice)}</span>
        </label>
        <button id="near-forget-btn" type="button" class="near-link-btn" ${userLocation || rememberOnDevice ? '' : 'hidden'}>
          ${escapeHtml(s.forgetLocation)}
        </button>
      </div>
    `;

    // 3. Active location status card + radius presets
    let statusCardHtml = '';
    if (userLocation) {
      const sourceText =
        userLocation.source === 'gps'
          ? s.sourceGps
          : userLocation.source === 'city'
            ? s.sourceCity
            : s.sourceGlobe;
      const coordsStr = formatCoordinates([userLocation.lon, userLocation.lat]);
      const accBadge =
        typeof userLocation.accuracyMeters === 'number'
          ? `<span class="near-acc-pill">${escapeHtml(s.accuracyLabel(formatAccuracyText(userLocation.accuracyMeters)))}</span>`
          : '';
      statusCardHtml = `
        <div class="near-status-card">
          <div class="near-status-top">
            <span class="near-you-dot" aria-hidden="true"></span>
            <strong class="near-status-label">${escapeHtml(userLocation.label ?? coordsStr)}</strong>
            <span class="near-source-pill">${escapeHtml(sourceText)}</span>
          </div>
          <div class="near-status-sub">
            <span>${escapeHtml(coordsStr)}</span>
            ${accBadge}
          </div>
        </div>
      `;
    } else {
      statusCardHtml = `
        <div class="near-empty-location">
          <strong>${escapeHtml(s.locationNotSet)}</strong>
          <p>${escapeHtml(s.locationHint)}</p>
        </div>
      `;
    }

    const radiusHtml = `
      <div class="near-radius-block">
        <span class="near-field-label">${escapeHtml(s.radiusLabel)}</span>
        <div class="near-radius-group" role="group" aria-label="${escapeHtml(s.radiusLabel)}">
          ${RADIUS_PRESETS_KM.map(
            (km) => `
              <button
                type="button"
                class="near-radius-btn ${km === radiusKm ? 'is-active' : ''}"
                data-near-radius="${km}"
                aria-pressed="${String(km === radiusKm)}"
              >
                ${km >= 1000 ? `${km / 1000}k` : km} km
              </button>
            `,
          ).join('')}
        </div>
      </div>
      <div class="near-notify-row">
        <label class="near-checkbox-label">
          <input id="near-notify-cb" type="checkbox" class="layer-checkbox" ${notifyEnabled ? 'checked' : ''} />
          <span>${escapeHtml(s.notificationsToggle)}</span>
        </label>
        ${notifyNote ? `<p class="near-muted">${escapeHtml(notifyNote)}</p>` : ''}
      </div>
    `;

    // 4. Hazards summary, shared type filter chips, and list (only when location is set)
    let reportHtml = '';
    if (userLocation && latestReport) {
      hazardByKey.clear();
      for (const h of latestReport.hazards) {
        hazardByKey.set(h.key, h.event);
      }

      const typeCounts = new Map<EventType, number>();
      for (const h of latestReport.hazards) {
        typeCounts.set(h.type, (typeCounts.get(h.type) ?? 0) + 1);
      }

      const filteredHazards =
        sharedSelectedType === 'all'
          ? latestReport.hazards
          : latestReport.hazards.filter((h) => h.type === sharedSelectedType);

      const summaryHtml = `
        <div class="near-summary-grid" aria-label="Nearby hazard counts by level">
          <div class="near-count-card near-count-close">
            <span class="near-count-num">${latestReport.counts.close}</span>
            <span class="near-count-lbl">${escapeHtml(s.levelLabel.close)}</span>
          </div>
          <div class="near-count-card near-count-watch">
            <span class="near-count-num">${latestReport.counts.watch}</span>
            <span class="near-count-lbl">${escapeHtml(s.levelLabel.watch)}</span>
          </div>
          <div class="near-count-card near-count-info">
            <span class="near-count-num">${latestReport.counts.info}</span>
            <span class="near-count-lbl">${escapeHtml(s.levelLabel.info)}</span>
          </div>
        </div>
      `;

      const appS = APP_I18N[locale];
      const typeChipsHtml =
        typeCounts.size > 0
          ? `
            <div class="near-type-chips" role="group" aria-label="Filter nearby hazards by type">
              <button
                type="button"
                class="filter-chip ${sharedSelectedType === 'all' ? 'is-active' : ''}"
                data-near-type="all"
                aria-pressed="${String(sharedSelectedType === 'all')}"
              >
                <span>${escapeHtml(appS.filterAll)}</span>
                <span class="chip-count">${latestReport.hazards.length}</span>
              </button>
              ${Array.from(typeCounts.entries())
                .sort((a, b) => b[1] - a[1])
                .map(([type, count]) => {
                  const meta = getDisasterTypeMeta(type);
                  const pluralLabel = appS.typePlural[type] ?? meta.pluralLabel;
                  const active = sharedSelectedType === type;
                  return `
                    <button
                      type="button"
                      class="filter-chip ${active ? 'is-active' : ''}"
                      data-near-type="${escapeHtml(type)}"
                      aria-pressed="${String(active)}"
                    >
                      <span class="chip-icon" style="color: ${meta.accent}">${getDisasterIconSvg(type, 13)}</span>
                      <span>${escapeHtml(pluralLabel)}</span>
                      <span class="chip-count">${count}</span>
                    </button>
                  `;
                })
                .join('')}
            </div>
          `
          : '';

      const cardsHtml =
        filteredHazards.length > 0
          ? `<div class="near-cards-list">${filteredHazards.map(renderHazardCard).join('')}</div>`
          : `
            <div class="near-none-box">
              <strong>${escapeHtml(s.noEventsHeading(latestReport.radiusKm))}</strong>
              <p>${escapeHtml(s.safetyDisclaimer)}</p>
            </div>
          `;

      const weatherSvgHtml = renderWeatherSvgChart(latestWeatherSeries, activeModelId, locale);

      reportHtml = `
        ${summaryHtml}
        ${typeChipsHtml}
        ${cardsHtml}
        ${weatherSvgHtml}
        <p class="near-disclaimer">${escapeHtml(s.heuristicNote)} ${escapeHtml(s.safetyDisclaimer)}</p>
      `;
    } else if (!userLocation) {
      reportHtml = `<p class="near-disclaimer">${escapeHtml(s.safetyDisclaimer)}</p>`;
    }

    bodyEl.innerHTML = `
      ${headerHtml}
      ${locActionsHtml}
      ${statusCardHtml}
      ${radiusHtml}
      ${reportHtml}
    `;

    renderCityDropdownOnly();

    if (prevInputFocused) {
      const nextInput = document.getElementById('near-city-input') as HTMLInputElement | null;
      if (nextInput) {
        nextInput.focus({ preventScroll: true });
        if (prevSelStart !== null) {
          nextInput.setSelectionRange(prevSelStart, prevSelStart);
        }
      }
    }
  }

  // Delegated click & change handlers inside #near-me-body
  bodyEl?.addEventListener('click', (ev) => {
    const target = ev.target as HTMLElement;

    const langBtn = target.closest<HTMLButtonElement>('button[data-near-lang]');
    if (langBtn) {
      const nextLang = langBtn.dataset.nearLang as NearLocale | undefined;
      if (nextLang && (nextLang === 'en' || nextLang === 'vi') && nextLang !== locale) {
        locale = nextLang;
        saveLocalePreference(locale);
        callbacks.onLocaleChange(locale);
        render();
      }
      return;
    }

    if (target.closest('#near-locate-btn')) {
      triggerLocateMe();
      return;
    }

    if (target.closest('#near-pick-btn')) {
      pickingOnGlobe = !pickingOnGlobe;
      callbacks.onPickModeChange(pickingOnGlobe);
      render();
      return;
    }

    if (target.closest('#near-clear-btn')) {
      if (pickingOnGlobe) {
        pickingOnGlobe = false;
        callbacks.onPickModeChange(false);
      }
      applyLocation(null, false);
      return;
    }

    if (target.closest('#near-forget-btn')) {
      rememberOnDevice = false;
      clearRememberedLocation();
      if (pickingOnGlobe) {
        pickingOnGlobe = false;
        callbacks.onPickModeChange(false);
      }
      applyLocation(null, false);
      return;
    }

    const cityOpt = target.closest<HTMLButtonElement>('button[data-city-idx]');
    if (cityOpt) {
      const idx = Number(cityOpt.dataset.cityIdx);
      if (Number.isInteger(idx) && cityResults[idx]) {
        selectCityEntry(cityResults[idx]);
      }
      return;
    }

    const radBtn = target.closest<HTMLButtonElement>('button[data-near-radius]');
    if (radBtn) {
      const nextKm = Number(radBtn.dataset.nearRadius) as RadiusPresetKm;
      if (RADIUS_PRESETS_KM.includes(nextKm) && nextKm !== radiusKm) {
        radiusKm = nextKm;
        callbacks.onRadiusChange(radiusKm);
        render();
      }
      return;
    }

    const typeChip = target.closest<HTMLButtonElement>('button[data-near-type]');
    if (typeChip) {
      const t = typeChip.dataset.nearType as EventType | 'all' | undefined;
      if (t) {
        const nextType = t === sharedSelectedType && t !== 'all' ? 'all' : t;
        sharedSelectedType = nextType;
        callbacks.onTypeFilterChange(nextType);
        render();
      }
      return;
    }

    const hazardBtn = target.closest<HTMLButtonElement>('button[data-near-event-key]');
    if (hazardBtn) {
      const key = hazardBtn.dataset.nearEventKey;
      const event = key ? hazardByKey.get(key) : undefined;
      if (event) {
        callbacks.onSelectHazard(event);
      }
    }
  });

  bodyEl?.addEventListener('change', (ev) => {
    const input = ev.target as HTMLInputElement | null;
    if (!input) return;

    if (input.id === 'near-remember-cb') {
      rememberOnDevice = input.checked;
      if (rememberOnDevice && userLocation) {
        saveRememberedLocation(userLocation);
      } else if (!rememberOnDevice) {
        clearRememberedLocation();
      }
      render();
      return;
    }

    if (input.id === 'near-notify-cb') {
      notifyNote = null;
      if (!input.checked) {
        notifyEnabled = false;
        render();
        return;
      }

      if (typeof Notification === 'undefined') {
        notifyEnabled = false;
        notifyNote = NEAR_I18N[locale].notificationsUnsupported;
        render();
        return;
      }

      if (Notification.permission === 'granted') {
        notifyEnabled = true;
        render();
        return;
      }

      if (Notification.permission === 'denied') {
        notifyEnabled = false;
        notifyNote = NEAR_I18N[locale].notificationsDenied;
        render();
        return;
      }

      void Notification.requestPermission().then((perm) => {
        notifyEnabled = perm === 'granted';
        if (perm === 'denied') {
          notifyNote = NEAR_I18N[locale].notificationsDenied;
        }
        render();
      });
    }
  });

  bodyEl?.addEventListener('input', (ev) => {
    const target = ev.target as HTMLInputElement | null;
    if (!target || target.id !== 'near-city-input') return;

    const val = target.value;
    cityQuery = val;
    if (cityDebounceTimer !== null) {
      window.clearTimeout(cityDebounceTimer);
    }
    cityDebounceTimer = window.setTimeout(() => {
      cityDebounceTimer = null;
      void ensureCitiesAndSearch(val);
    }, 150);
  });

  bodyEl?.addEventListener('keydown', (ev) => {
    const target = ev.target as HTMLElement | null;
    if (!target || target.id !== 'near-city-input') return;

    if (!cityDropdownOpen || cityResults.length === 0) {
      if (ev.key === 'Escape' && cityQuery) {
        cityQuery = '';
        cityDropdownOpen = false;
        renderCityDropdownOnly();
        ev.stopPropagation();
      }
      return;
    }

    if (ev.key === 'ArrowDown') {
      ev.preventDefault();
      cityActiveIdx = (cityActiveIdx + 1) % cityResults.length;
      renderCityDropdownOnly();
    } else if (ev.key === 'ArrowUp') {
      ev.preventDefault();
      cityActiveIdx = (cityActiveIdx - 1 + cityResults.length) % cityResults.length;
      renderCityDropdownOnly();
    } else if (ev.key === 'Enter' && cityActiveIdx >= 0 && cityResults[cityActiveIdx]) {
      ev.preventDefault();
      selectCityEntry(cityResults[cityActiveIdx]);
    } else if (ev.key === 'Escape') {
      ev.preventDefault();
      ev.stopPropagation();
      cityDropdownOpen = false;
      renderCityDropdownOnly();
    }
  });

  // In-page alert toast (aria-live="polite", dismissible)
  let toastAutoTimer: number | null = null;
  let toastOpenCallback: (() => void) | null = null;

  function dismissToast(): void {
    if (toastAutoTimer !== null) {
      window.clearTimeout(toastAutoTimer);
      toastAutoTimer = null;
    }
    toastOpenCallback = null;
    if (toastRegionEl) {
      toastRegionEl.hidden = true;
      toastRegionEl.innerHTML = '';
    }
  }

  toastRegionEl?.addEventListener('click', (ev) => {
    const target = ev.target as HTMLElement;
    if (target.closest('[data-toast-dismiss]')) {
      dismissToast();
      return;
    }
    if (target.closest('[data-toast-open]')) {
      const cb = toastOpenCallback;
      dismissToast();
      cb?.();
    }
  });

  function showAlertToast(newHazards: readonly NearbyHazard[], onOpenNearMe: () => void): void {
    if (!toastRegionEl || newHazards.length === 0) return;
    const s = NEAR_I18N[locale];
    const lead = newHazards[0];
    toastOpenCallback = onOpenNearMe;

    toastRegionEl.hidden = false;
    toastRegionEl.innerHTML = `
      <div class="near-toast glass-panel near-toast-${lead.level}" role="status">
        <div class="near-toast-main">
          <strong class="near-toast-title">${escapeHtml(s.toastNewAlertTitle(newHazards.length))}</strong>
          <span class="near-toast-desc">${escapeHtml(lead.summaryLine)}</span>
        </div>
        <div class="near-toast-actions">
          <button type="button" class="near-toast-btn near-toast-open" data-toast-open="1">${escapeHtml(s.toastOpenNearMe)}</button>
          <button type="button" class="dock-close-btn near-toast-close" data-toast-dismiss="1" aria-label="${escapeHtml(s.toastDismiss)}">×</button>
        </div>
      </div>
    `;

    if (toastAutoTimer !== null) {
      window.clearTimeout(toastAutoTimer);
    }
    toastAutoTimer = window.setTimeout(() => {
      dismissToast();
    }, 10_000);
  }

  function maybeSendBrowserNotifications(newHazards: readonly NearbyHazard[]): void {
    if (!notifyEnabled || newHazards.length === 0) return;
    if (typeof Notification === 'undefined' || Notification.permission !== 'granted') return;
    const s = NEAR_I18N[locale];
    const top = newHazards[0];
    try {
      new Notification(s.toastNewAlertTitle(newHazards.length), {
        body: `${top.summaryLine} — ${top.event.title}`,
        tag: `near-me-${top.key}`,
      });
    } catch {
      // Ignore notification errors in restricted contexts
    }
  }

  render();

  return {
    getLocation: () => userLocation,
    getRadiusKm: () => radiusKm,
    getLocale: () => locale,
    isPickingOnGlobe: () => pickingOnGlobe,

    setPickingOnGlobe(active: boolean): void {
      if (pickingOnGlobe === active) return;
      pickingOnGlobe = active;
      callbacks.onPickModeChange(active);
      render();
    },

    setLocationFromGlobePick(lat: number, lon: number): void {
      if (!validateCoordinates(lat, lon)) return;
      pickingOnGlobe = false;
      callbacks.onPickModeChange(false);
      applyLocation(
        {
          lat,
          lon: normalizeLon(lon),
          source: 'globe',
          updatedAtMs: Date.now(),
        },
        false,
      );
    },

    setLocationProgrammatic(loc: UserLocation | null): void {
      applyLocation(loc, false);
    },

    setRadiusKm(nextKm: RadiusPresetKm): void {
      if (!RADIUS_PRESETS_KM.includes(nextKm)) return;
      radiusKm = nextKm;
      callbacks.onRadiusChange(radiusKm);
      render();
    },

    setLocale(next: NearLocale): void {
      if (next === locale) return;
      locale = next;
      saveLocalePreference(locale);
      callbacks.onLocaleChange(locale);
      render();
    },

    setReport(report: NearbyReport | null, nextSharedType: EventType | 'all'): void {
      latestReport = report;
      sharedSelectedType = nextSharedType;
      render();
    },

    setWeatherSeries(series: LocationForecastSeries | null, modelId: WeatherModelId): void {
      latestWeatherSeries = series;
      activeModelId = modelId;
      render();
    },

    setUnreadBadgeCount,
    showAlertToast,
    dismissToast,
    maybeSendBrowserNotifications,
    triggerLocateMe,

    dispose(): void {
      if (cityDebounceTimer !== null) {
        window.clearTimeout(cityDebounceTimer);
      }
      dismissToast();
    },
  };
}
