import type { EventType } from '@disaster-globe/shared';

export interface DisasterTypeMeta {
  type: EventType;
  label: string;
  pluralLabel: string;
  accent: string;
}

export const DISASTER_TYPE_META: Record<EventType, DisasterTypeMeta> = {
  earthquake: {
    type: 'earthquake',
    label: 'Earthquake',
    pluralLabel: 'Earthquakes',
    accent: '#38bdf8',
  },
  cyclone: {
    type: 'cyclone',
    label: 'Tropical Cyclone',
    pluralLabel: 'Cyclones',
    accent: '#c084fc',
  },
  wildfire: {
    type: 'wildfire',
    label: 'Wildfire',
    pluralLabel: 'Wildfires',
    accent: '#fb923c',
  },
  volcano: {
    type: 'volcano',
    label: 'Volcano',
    pluralLabel: 'Volcanoes',
    accent: '#f87171',
  },
  flood: {
    type: 'flood',
    label: 'Flood',
    pluralLabel: 'Floods',
    accent: '#60a5fa',
  },
  drought: {
    type: 'drought',
    label: 'Drought',
    pluralLabel: 'Droughts',
    accent: '#fbbf24',
  },
  severe_storm: {
    type: 'severe_storm',
    label: 'Severe Storm',
    pluralLabel: 'Severe Storms',
    accent: '#a78bfa',
  },
  landslide: {
    type: 'landslide',
    label: 'Landslide',
    pluralLabel: 'Landslides',
    accent: '#d97706',
  },
  sea_lake_ice: {
    type: 'sea_lake_ice',
    label: 'Sea & Lake Ice',
    pluralLabel: 'Sea & Lake Ice',
    accent: '#67e8f9',
  },
  dust_haze: {
    type: 'dust_haze',
    label: 'Dust & Haze',
    pluralLabel: 'Dust & Haze',
    accent: '#fde047',
  },
  tsunami: {
    type: 'tsunami',
    label: 'Tsunami',
    pluralLabel: 'Tsunamis',
    accent: '#2dd4bf',
  },
  other: {
    type: 'other',
    label: 'Hazard',
    pluralLabel: 'Other Hazards',
    accent: '#94a3b8',
  },
};

export function getDisasterTypeMeta(type: EventType): DisasterTypeMeta {
  return DISASTER_TYPE_META[type] ?? DISASTER_TYPE_META.other;
}

const ICON_PATHS: Record<EventType, string> = {
  earthquake:
    '<path d="M2 12h3.5l2-6 3 12 2.5-8 2 4H22" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  cyclone:
    '<path d="M12 12a2.5 2.5 0 1 0 0-5 5.5 5.5 0 0 1 5.5 5.5c0 4-3.5 7.5-9.5 7.5M12 12a2.5 2.5 0 1 0 0 5 5.5 5.5 0 0 1-5.5-5.5C6.5 7.5 10 4 16 4" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" fill="none"/>',
  wildfire:
    '<path d="M12 2.5c1.5 3.2 4.5 5 4.5 9.2a4.5 4.5 0 1 1-9 0c0-1.6.6-3.1 1.6-4.4.4 1.3 1.4 2.1 2.2 2.1-.6-2.2-.3-4.6.7-6.9z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" fill="none"/>',
  volcano:
    '<path d="M3 20l6-11h6l6 11H3z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" fill="none"/><path d="M10 9c0-2 1-3 2-4.5 1 1.5 2 2.5 2 4.5M8 5.5C7 4.2 5.5 4 4.5 4.5M16 5.5c1-1.3 2.5-1.5 3.5-1" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" fill="none"/>',
  flood:
    '<path d="M2 13c1.5 1.4 3.5 1.4 5 0s3.5-1.4 5 0 3.5 1.4 5 0 3.5-1.4 5 0M2 18c1.5 1.4 3.5 1.4 5 0s3.5-1.4 5 0 3.5 1.4 5 0 3.5-1.4 5 0M12 3l3 4.5a3 3 0 1 1-6 0L12 3z" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  drought:
    '<circle cx="12" cy="9" r="3.5" stroke="currentColor" stroke-width="1.8" fill="none"/><path d="M12 2v1.8M5.6 5.6l1.3 1.3M18.4 5.6l-1.3 1.3M3 16h18M6 16l2 4.5M13 16l-1.5 4.5M18 16l-1 4.5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" fill="none"/>',
  severe_storm:
    '<path d="M6.5 14h11a3.5 3.5 0 0 0 .4-6.97A5 5 0 0 0 8.2 5.7 3.8 3.8 0 0 0 6.5 14z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" fill="none"/><path d="M13 14l-2.5 4.2h2.8L11 22" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  landslide:
    '<path d="M3 19L11 7l3 4 7 8H3z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" fill="none"/><circle cx="16.5" cy="7.5" r="1.4" fill="currentColor"/><circle cx="19.5" cy="11.5" r="1.2" fill="currentColor"/>',
  sea_lake_ice:
    '<path d="M12 2.5v19M4 7.2l16 9.6M20 7.2L4 16.8M9.5 4.5L12 7l2.5-2.5M9.5 19.5L12 17l2.5 2.5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
  dust_haze:
    '<path d="M3 8h11a2.5 2.5 0 1 0-2.5-2.5M3 12.5h15a2.5 2.5 0 1 1-2.5 2.5M3 17h9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" fill="none"/><circle cx="17.5" cy="17" r="1.1" fill="currentColor"/><circle cx="20.5" cy="17" r="1.1" fill="currentColor"/>',
  tsunami:
    '<path d="M2 18c3 0 5-3 7-7 2-3.8 6.5-5.5 9.5-3.2-2.2.2-3.5 1.8-3 3.7.6 2.1 2.9 3 6.5 2.5v4H2z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" fill="none"/>',
  other:
    '<path d="M12 3l9 16H3L12 3z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" fill="none"/><path d="M12 9.5v4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="12" cy="16.2" r="1" fill="currentColor"/>',
};

export function getDisasterIconSvg(type: EventType, size = 16): string {
  const path = ICON_PATHS[type] ?? ICON_PATHS.other;
  return `<svg class="disaster-icon" width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true" focusable="false">${path}</svg>`;
}
