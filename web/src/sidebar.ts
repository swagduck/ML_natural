import type { EventSeverity, EventStats, EventType, SerializedEvent } from '@disaster-globe/shared';
import type { TimeRangeOption } from './api';
import { APP_I18N, type AppLocale } from './i18n';
import { getDisasterIconSvg, getDisasterTypeMeta } from './icons';
import {
  SEVERITY_DISPLAY,
  escapeHtml,
  formatRelativeTime,
  formatSourceName,
  getEventKey,
  getPrimaryMetricBadge,
  getSeverityColor,
} from './globeConfig';

export interface SidebarCallbacks {
  onSelectEvent: (event: SerializedEvent) => void;
  onFilterChange: (filteredEvents: SerializedEvent[]) => void;
  onTimeRangeChange: (timeRange: TimeRangeOption) => void;
  onToggleAutoRotate: () => void;
  onTypeFilterChange?: (selectedType: EventType | 'all') => void;
}

export interface SidebarController {
  setEvents(events: SerializedEvent[], stats?: EventStats | null): void;
  setSelectedKey(key: string | null): void;
  setStatus(state: 'loading' | 'live' | 'error', errorMessage?: string): void;
  setAutoRotate(enabled: boolean): void;
  setLocale(locale: AppLocale): void;
  getAllEvents(): SerializedEvent[];
  getFilteredEvents(): SerializedEvent[];
  getSelectedType(): EventType | 'all';
  setSelectedType(type: EventType | 'all'): void;
}

function compareEventsBySeverity(a: SerializedEvent, b: SerializedEvent): number {
  if (b.severity !== a.severity) {
    return b.severity - a.severity;
  }
  const magA = a.magnitude ?? a.props?.windKnots ?? -1;
  const magB = b.magnitude ?? b.props?.windKnots ?? -1;
  if (magB !== magA) {
    return magB - magA;
  }
  return Date.parse(b.startTime) - Date.parse(a.startTime);
}

export function createSidebar(callbacks: SidebarCallbacks): SidebarController {
  const railCountEl = document.getElementById('rail-event-count');
  const statusDot = document.getElementById('status-dot');
  const statusSummary = document.getElementById('status-summary');
  const lastUpdatedEl = document.getElementById('last-updated');
  const errorBanner = document.getElementById('error-banner');
  const searchInput = document.getElementById('event-search') as HTMLInputElement | null;
  const searchClearBtn = document.getElementById('search-clear') as HTMLButtonElement | null;
  const timeRangeGroup = document.getElementById('time-range-group');
  const typeChipsEl = document.getElementById('type-chips');
  const eventListEl = document.getElementById('event-list');
  const legendListEl = document.getElementById('severity-legend');
  const rotateToggleBtn = document.getElementById('toggle-rotate') as HTMLButtonElement | null;

  let allEvents: SerializedEvent[] = [];
  let serverStats: EventStats | null = null;
  let filteredEvents: SerializedEvent[] = [];
  let selectedType: EventType | 'all' = 'all';
  let searchQuery = '';
  let activeTimeRange: TimeRangeOption = 'active';
  let selectedKey: string | null = null;
  let locale: AppLocale = 'en';
  let autoRotateEnabled = true;
  let lastUpdatedMs: number | null = null;

  function formatUpdatedTime(ms: number): string {
    return new Date(ms).toLocaleTimeString(locale === 'vi' ? 'vi-VN' : 'en-US', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  }

  function renderSeverityLegend(): void {
    if (!legendListEl) return;
    const s = APP_I18N[locale];
    const levels: EventSeverity[] = [0, 1, 2, 3];
    legendListEl.innerHTML = levels
      .map((level) => {
        const meta = SEVERITY_DISPLAY[level];
        return `
          <li class="legend-item">
            <span class="legend-swatch" style="background: ${meta.color}; box-shadow: 0 0 6px ${meta.color}88"></span>
            <span>${escapeHtml(s.severityLabel[level])}</span>
          </li>
        `;
      })
      .join('');
  }

  function syncStaticSidebarTexts(): void {
    const s = APP_I18N[locale];
    if (searchInput) searchInput.placeholder = s.searchPlaceholder;
    if (rotateToggleBtn) {
      rotateToggleBtn.textContent = autoRotateEnabled ? s.rotateOn : s.rotateOff;
    }
    if (timeRangeGroup) {
      const rangeLabels: Record<TimeRangeOption, string> = {
        active: s.rangeActive,
        '24h': s.range24h,
        '7d': s.range7d,
        '30d': s.range30d,
      };
      for (const btn of timeRangeGroup.querySelectorAll<HTMLButtonElement>('button[data-range]')) {
        const key = btn.dataset.range as TimeRangeOption | undefined;
        if (key && rangeLabels[key]) btn.textContent = rangeLabels[key];
      }
    }
    if (lastUpdatedEl) {
      lastUpdatedEl.textContent =
        lastUpdatedMs !== null ? s.updatedAt(formatUpdatedTime(lastUpdatedMs)) : s.syncing;
    }
    renderSeverityLegend();
  }

  syncStaticSidebarTexts();

  rotateToggleBtn?.addEventListener('click', () => {
    callbacks.onToggleAutoRotate();
  });

  // Search filter
  searchInput?.addEventListener('input', () => {
    searchQuery = searchInput.value.trim().toLowerCase();
    if (searchClearBtn) {
      searchClearBtn.hidden = searchQuery.length === 0;
    }
    applyFiltersAndRender();
  });

  searchClearBtn?.addEventListener('click', () => {
    if (!searchInput) return;
    searchInput.value = '';
    searchQuery = '';
    searchClearBtn.hidden = true;
    searchInput.focus();
    applyFiltersAndRender();
  });

  // Time range filter
  timeRangeGroup?.addEventListener('click', (ev) => {
    const btn = (ev.target as HTMLElement).closest<HTMLButtonElement>('button[data-range]');
    if (!btn) return;
    const range = btn.dataset.range as TimeRangeOption | undefined;
    if (!range || range === activeTimeRange) return;
    activeTimeRange = range;
    for (const child of timeRangeGroup.querySelectorAll<HTMLButtonElement>('button[data-range]')) {
      const isCurrent = child.dataset.range === range;
      child.classList.toggle('is-active', isCurrent);
      child.setAttribute('aria-pressed', String(isCurrent));
    }
    callbacks.onTimeRangeChange(range);
  });

  // Type filter chips delegation
  typeChipsEl?.addEventListener('click', (ev) => {
    const btn = (ev.target as HTMLElement).closest<HTMLButtonElement>('button[data-type]');
    if (!btn) return;
    const rawType = btn.dataset.type as EventType | 'all' | undefined;
    if (!rawType) return;
    selectedType = rawType === selectedType && rawType !== 'all' ? 'all' : rawType;
    callbacks.onTypeFilterChange?.(selectedType);
    applyFiltersAndRender();
  });

  const eventByKey = new Map<string, SerializedEvent>();
  const MAX_ROWS_PER_GROUP = 60;
  let pendingRenderRaf = 0;

  eventListEl?.addEventListener('click', (ev) => {
    const btn = (ev.target as HTMLElement).closest<HTMLButtonElement>('button[data-event-key]');
    if (!btn) return;
    const key = btn.dataset.eventKey;
    if (!key) return;
    const targetEvent = eventByKey.get(key);
    if (targetEvent) {
      callbacks.onSelectEvent(targetEvent);
    }
  });

  function renderTypeChips(): void {
    if (!typeChipsEl) return;

    const counts = new Map<EventType, number>();
    if (serverStats && Object.keys(serverStats.byType).length > 0 && !searchQuery) {
      for (const [type, count] of Object.entries(serverStats.byType)) {
        if (typeof count === 'number' && count > 0) {
          counts.set(type as EventType, count);
        }
      }
    } else {
      for (const ev of allEvents) {
        counts.set(ev.type, (counts.get(ev.type) ?? 0) + 1);
      }
    }

    // Reset filter to 'all' if currently selected type has 0 events
    if (selectedType !== 'all' && !counts.has(selectedType)) {
      selectedType = 'all';
    }

    const totalCount = Array.from(counts.values()).reduce((sum, n) => sum + n, 0);
    const sortedTypes = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);

    const s = APP_I18N[locale];
    const allChipHtml = `
      <button
        type="button"
        class="filter-chip ${selectedType === 'all' ? 'is-active' : ''}"
        data-type="all"
        aria-pressed="${selectedType === 'all'}"
      >
        <span>${escapeHtml(s.filterAll)}</span>
        <span class="chip-count">${totalCount}</span>
      </button>
    `;

    const typeChipsHtml = sortedTypes
      .map(([type, count]) => {
        const meta = getDisasterTypeMeta(type);
        const active = selectedType === type;
        const pluralLabel = s.typePlural[type] ?? meta.pluralLabel;
        return `
          <button
            type="button"
            class="filter-chip ${active ? 'is-active' : ''}"
            data-type="${escapeHtml(type)}"
            aria-pressed="${active}"
            style="--chip-accent: ${meta.accent}"
          >
            <span class="chip-icon" style="color: ${meta.accent}">${getDisasterIconSvg(type, 13)}</span>
            <span>${escapeHtml(pluralLabel)}</span>
            <span class="chip-count">${count}</span>
          </button>
        `;
      })
      .join('');

    typeChipsEl.innerHTML = allChipHtml + typeChipsHtml;
  }

  function renderEventList(): void {
    if (!eventListEl) return;
    const s = APP_I18N[locale];

    eventByKey.clear();
    if (filteredEvents.length === 0) {
      eventListEl.innerHTML = `
        <div class="list-empty">
          <p>${escapeHtml(s.noMatchingEvents)}</p>
        </div>
      `;
      return;
    }

    // Group by type
    const groups = new Map<EventType, SerializedEvent[]>();
    for (const ev of filteredEvents) {
      eventByKey.set(getEventKey(ev), ev);
      const bucket = groups.get(ev.type) ?? [];
      bucket.push(ev);
      groups.set(ev.type, bucket);
    }

    // Sort events inside each group by severity descending, then order groups by max severity & count
    const sortedGroups = Array.from(groups.entries())
      .map(([type, items]) => {
        items.sort(compareEventsBySeverity);
        const maxSeverity = items[0]?.severity ?? 0;
        return { type, items, maxSeverity };
      })
      .sort((a, b) => {
        if (b.maxSeverity !== a.maxSeverity) return b.maxSeverity - a.maxSeverity;
        return b.items.length - a.items.length;
      });

    eventListEl.innerHTML = sortedGroups
      .map(({ type, items }) => {
        const meta = getDisasterTypeMeta(type);
        const pluralLabel = s.typePlural[type] ?? meta.pluralLabel;
        const visibleItems = items.slice(0, MAX_ROWS_PER_GROUP);
        const truncatedCount = items.length - visibleItems.length;
        const rowsHtml = visibleItems
          .map((ev) => {
            const key = getEventKey(ev);
            const isSelected = key === selectedKey;
            const sevColor = getSeverityColor(ev.severity);
            const metric = getPrimaryMetricBadge(ev);
            const country = ev.props?.country?.trim();
            const relativeTime = formatRelativeTime(ev.startTime, locale);

            return `
              <button
                type="button"
                class="event-row ${isSelected ? 'is-selected' : ''}"
                data-event-key="${escapeHtml(key)}"
                aria-current="${isSelected ? 'true' : 'false'}"
              >
                <span class="event-row-sev" style="background: ${sevColor}; box-shadow: 0 0 8px ${sevColor}88" aria-hidden="true"></span>
                <span class="event-row-main">
                  <span class="event-row-title">${escapeHtml(ev.title)}</span>
                  <span class="event-row-meta">
                    ${country ? `<span>${escapeHtml(country)}</span><span class="meta-sep">•</span>` : ''}
                    <span>${escapeHtml(relativeTime)}</span>
                    <span class="meta-sep">•</span>
                    <span>${escapeHtml(formatSourceName(ev.source))}</span>
                  </span>
                </span>
                ${metric ? `<span class="event-row-metric">${escapeHtml(metric)}</span>` : ''}
              </button>
            `;
          })
          .join('');

        const overflowNote =
          truncatedCount > 0
            ? `<p class="group-overflow">${escapeHtml(s.groupOverflow(visibleItems.length, truncatedCount))}</p>`
            : '';

        return `
          <section class="event-group" aria-label="${escapeHtml(pluralLabel)}">
            <header class="event-group-header">
              <span class="group-icon" style="color: ${meta.accent}">${getDisasterIconSvg(type, 15)}</span>
              <h2 class="group-title">${escapeHtml(pluralLabel)}</h2>
              <span class="group-count">${items.length}</span>
            </header>
            <div class="event-group-items">${rowsHtml}${overflowNote}</div>
          </section>
        `;
      })
      .join('');
  }

  function applyFiltersAndRender(): void {
    const s = APP_I18N[locale];
    filteredEvents = allEvents.filter((ev) => {
      if (selectedType !== 'all' && ev.type !== selectedType) {
        return false;
      }
      if (searchQuery) {
        const typeMeta = getDisasterTypeMeta(ev.type);
        const haystack = [
          ev.title,
          ev.props?.country ?? '',
          typeMeta.label,
          typeMeta.pluralLabel,
          s.typeSingular[ev.type] ?? '',
          s.typePlural[ev.type] ?? '',
          formatSourceName(ev.source),
        ]
          .join(' ')
          .toLowerCase();
        if (!haystack.includes(searchQuery)) {
          return false;
        }
      }
      return true;
    });

    callbacks.onFilterChange(filteredEvents);

    // Batch sidebar DOM rendering via requestAnimationFrame to prevent layout thrashing
    if (pendingRenderRaf) {
      window.cancelAnimationFrame(pendingRenderRaf);
    }
    pendingRenderRaf = window.requestAnimationFrame(() => {
      pendingRenderRaf = 0;
      const curS = APP_I18N[locale];
      renderTypeChips();
      renderEventList();

      if (railCountEl) {
        railCountEl.textContent = String(filteredEvents.length);
      }

      if (statusSummary) {
        const shown = filteredEvents.length;
        const total = allEvents.length;
        statusSummary.textContent =
          total === 0
            ? curS.loadingFeeds
            : shown === total
              ? curS.activeGlobalEvents(total)
              : curS.showingFilteredEvents(shown, total);
      }
    });
  }

  return {
    setEvents(events: SerializedEvent[], stats?: EventStats | null): void {
      allEvents = events;
      serverStats = stats ?? null;
      lastUpdatedMs = Date.now();
      if (lastUpdatedEl) {
        lastUpdatedEl.textContent = APP_I18N[locale].updatedAt(formatUpdatedTime(lastUpdatedMs));
      }
      applyFiltersAndRender();
    },

    setSelectedKey(key: string | null): void {
      selectedKey = key;
      renderEventList();
    },

    setStatus(state: 'loading' | 'live' | 'error', errorMessage?: string): void {
      if (statusDot) {
        statusDot.className = `status-dot status-${state}`;
      }
      if (errorBanner) {
        if (state === 'error' && errorMessage) {
          errorBanner.hidden = false;
          errorBanner.textContent = `${APP_I18N[locale].apiErrorPrefix}: ${errorMessage}`;
        } else {
          errorBanner.hidden = true;
          errorBanner.textContent = '';
        }
      }
    },

    setAutoRotate(enabled: boolean): void {
      autoRotateEnabled = enabled;
      if (!rotateToggleBtn) return;
      const s = APP_I18N[locale];
      rotateToggleBtn.setAttribute('aria-pressed', String(enabled));
      rotateToggleBtn.textContent = enabled ? s.rotateOn : s.rotateOff;
    },

    setLocale(next: AppLocale): void {
      if (locale === next) return;
      locale = next;
      syncStaticSidebarTexts();
      applyFiltersAndRender();
    },

    getAllEvents: () => allEvents,
    getFilteredEvents: () => filteredEvents,
    getSelectedType: () => selectedType,
    setSelectedType(type: EventType | 'all'): void {
      if (selectedType === type) return;
      selectedType = type;
      applyFiltersAndRender();
    },
  };
}
