import type { SerializedWeatherRunManifest } from '@disaster-globe/shared';
import { escapeHtml } from '../globeConfig';
import { APP_I18N, type AppLocale } from '../i18n';
import { formatModelRunLabel } from './weatherPanel';
import { findFrameBracketForValidTime } from './weatherTextureManager';

export interface TimeSliderState {
  frameA: number;
  frameB: number;
  mix: number;
  validTimeMs: number;
  forecastHour: number;
}

export interface TimeSliderController {
  setManifest(manifest: SerializedWeatherRunManifest | null, preserveValidTimeMs?: number | null): void;
  setLoading(loading: boolean): void;
  setReducedMotion(reduced: boolean): void;
  setLocale(locale: AppLocale): void;
  stepPlayback(deltaSeconds: number): void;
  getState(): TimeSliderState | null;
  setPlaying(playing: boolean): void;
  setPosition(position: number): void;
  setHeaderNote(note: string | null): void;
}

const SPEED_OPTIONS = [0.5, 1, 2] as const;

function formatUtcStamp(ms: number): string {
  const d = new Date(ms);
  const yyyy = d.getUTCFullYear();
  const mm = String(d.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(d.getUTCDate()).padStart(2, '0');
  const hh = String(d.getUTCHours()).padStart(2, '0');
  const min = String(d.getUTCMinutes()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd} ${hh}:${min} UTC`;
}

function formatLocalStamp(ms: number, locale: AppLocale): string {
  return new Date(ms).toLocaleString(locale === 'vi' ? 'vi-VN' : 'en-US', {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function createTimeSlider(
  onTimeChange: (state: TimeSliderState) => void,
): TimeSliderController {
  const barEl = document.getElementById('weather-timebar');
  const playBtn = document.getElementById('time-play') as HTMLButtonElement | null;
  const prevBtn = document.getElementById('time-prev') as HTMLButtonElement | null;
  const nextBtn = document.getElementById('time-next') as HTMLButtonElement | null;
  const speedBtn = document.getElementById('time-speed') as HTMLButtonElement | null;
  const rangeInput = document.getElementById('time-range-slider') as HTMLInputElement | null;
  const utcEl = document.getElementById('time-utc');
  const localEl = document.getElementById('time-local');
  const fhEl = document.getElementById('time-fh');
  const modelEl = document.getElementById('time-model-run');
  const loadingEl = document.getElementById('time-loading');

  let manifest: SerializedWeatherRunManifest | null = null;
  let position = 0; // Fractional frame index in [0 .. frames.length - 1]
  let playing = false;
  let speedIdx = 1;
  let reducedMotion = false;
  let lastNotifiedValidMs = -1;
  let lastDomSyncMs = 0;
  let headerOverrideNote: string | null = null;
  let locale: AppLocale = 'en';

  function renderHeaderBadge(): void {
    if (!modelEl) return;
    if (headerOverrideNote) {
      modelEl.innerHTML = `<span class="time-diff-badge">${escapeHtml(headerOverrideNote)}</span>`;
      return;
    }
    const { label, isStale } = formatModelRunLabel(manifest, locale);
    const s = APP_I18N[locale];
    modelEl.innerHTML = `
      <span>${escapeHtml(label)}</span>
      ${isStale ? `<span class="stale-badge">${escapeHtml(s.staleBadge)}</span>` : ''}
    `;
  }

  function computeState(): TimeSliderState | null {
    if (!manifest || manifest.frames.length === 0) return null;
    const maxIdx = manifest.frames.length - 1;
    const clamped = Math.max(0, Math.min(maxIdx, position));
    const frameA = Math.floor(clamped);
    const frameB = Math.min(maxIdx, frameA + 1);
    const mix = clamped - frameA;

    const tA = Date.parse(manifest.frames[frameA].validTime);
    const tB = Date.parse(manifest.frames[frameB].validTime);
    const validTimeMs = tA + (tB - tA) * mix;

    const fhA = manifest.frames[frameA].forecastHour;
    const fhB = manifest.frames[frameB].forecastHour;
    const forecastHour = Math.round(fhA + (fhB - fhA) * mix);

    return { frameA, frameB, mix, validTimeMs, forecastHour };
  }

  function syncDom(state: TimeSliderState): void {
    if (rangeInput) {
      rangeInput.value = position.toFixed(2);
    }
    if (utcEl) {
      utcEl.textContent = formatUtcStamp(state.validTimeMs);
    }
    if (localEl) {
      localEl.textContent = formatLocalStamp(state.validTimeMs, locale);
    }
    if (fhEl) {
      fhEl.textContent = `+${String(state.forecastHour).padStart(2, '0')}h`;
    }
  }

  function syncPlayButton(): void {
    if (!playBtn) return;
    const s = APP_I18N[locale];
    playBtn.textContent = playing ? s.pauseLabel : s.playLabel;
    playBtn.setAttribute('aria-pressed', String(playing));
    playBtn.setAttribute('aria-label', playing ? s.pauseLabel : s.playLabel);
    if (loadingEl) loadingEl.textContent = s.loadingText;
  }

  function emitChange(forceDom = false): void {
    const state = computeState();
    if (!state) return;

    const now = performance.now();
    if (forceDom || now - lastDomSyncMs >= 100) {
      lastDomSyncMs = now;
      syncDom(state);
    }

    if (Math.abs(state.validTimeMs - lastNotifiedValidMs) >= 1000 || forceDom) {
      lastNotifiedValidMs = state.validTimeMs;
      onTimeChange(state);
    }
  }

  playBtn?.addEventListener('click', () => {
    if (!manifest || manifest.frames.length < 2) return;
    playing = !playing;
    syncPlayButton();
  });

  prevBtn?.addEventListener('click', () => {
    if (!manifest) return;
    playing = false;
    syncPlayButton();
    position = Math.max(0, Math.floor(position - 0.01));
    emitChange(true);
  });

  nextBtn?.addEventListener('click', () => {
    if (!manifest) return;
    playing = false;
    syncPlayButton();
    const maxIdx = manifest.frames.length - 1;
    position = Math.min(maxIdx, Math.floor(position) + 1);
    emitChange(true);
  });

  speedBtn?.addEventListener('click', () => {
    speedIdx = (speedIdx + 1) % SPEED_OPTIONS.length;
    if (speedBtn) {
      speedBtn.textContent = `${SPEED_OPTIONS[speedIdx]}×`;
    }
  });

  rangeInput?.addEventListener('input', () => {
    if (!manifest) return;
    position = Number(rangeInput.value);
    emitChange(true);
  });

  return {
    setManifest(next: SerializedWeatherRunManifest | null, preserveValidTimeMs?: number | null): void {
      const prevState = computeState();
      const targetValidMs =
        preserveValidTimeMs !== undefined ? preserveValidTimeMs : (prevState?.validTimeMs ?? null);

      manifest = next;
      if (!barEl) return;

      if (!next || next.frames.length === 0) {
        barEl.hidden = true;
        playing = false;
        syncPlayButton();
        return;
      }

      barEl.hidden = false;
      const maxIdx = next.frames.length - 1;

      if (targetValidMs !== null && !Number.isNaN(targetValidMs)) {
        const bracket = findFrameBracketForValidTime(next, targetValidMs);
        position = bracket ? Math.max(0, Math.min(maxIdx, bracket.frameA + bracket.mix)) : 0;
      } else {
        position = Math.min(position, maxIdx);
      }

      if (rangeInput) {
        rangeInput.min = '0';
        rangeInput.max = String(maxIdx);
        rangeInput.step = '0.05';
        rangeInput.value = position.toFixed(2);
      }

      renderHeaderBadge();
      syncPlayButton();
      emitChange(true);
    },

    setHeaderNote(note: string | null): void {
      headerOverrideNote = note;
      renderHeaderBadge();
    },

    setLoading(loading: boolean): void {
      if (loadingEl) {
        loadingEl.hidden = !loading;
      }
    },

    setReducedMotion(reduced: boolean): void {
      reducedMotion = reduced;
      if (reduced && playing) {
        playing = false;
        syncPlayButton();
      }
    },

    setLocale(next: AppLocale): void {
      if (locale === next) return;
      locale = next;
      renderHeaderBadge();
      syncPlayButton();
      const state = computeState();
      if (state) {
        syncDom(state);
      }
    },

    stepPlayback(deltaSeconds: number): void {
      if (!playing || reducedMotion || !manifest || manifest.frames.length < 2) {
        return;
      }
      // Normalize visual time progression across 3h (GFS) and 6h (IFS/AIFS) cadences
      const stepFactor = manifest.stepHours === 6 ? 0.5 : 1.0;
      const framesPerSec = 0.45 * stepFactor * SPEED_OPTIONS[speedIdx];
      const maxIdx = manifest.frames.length - 1;
      position += deltaSeconds * framesPerSec;
      if (position > maxIdx) {
        position = 0;
      }
      emitChange(false);
    },

    getState: computeState,

    setPlaying(nextPlaying: boolean): void {
      playing = nextPlaying && !reducedMotion && Boolean(manifest && manifest.frames.length > 1);
      syncPlayButton();
    },

    setPosition(nextPos: number): void {
      if (!manifest) return;
      position = Math.max(0, Math.min(manifest.frames.length - 1, nextPos));
      emitChange(true);
    },
  };
}
