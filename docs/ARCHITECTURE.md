# System Architecture

This document explains how data flows through **Disaster Globe**, how MongoDB collections and indexes are structured, how weather textures and manifests are laid out on disk, how 3D globe layers are stacked without z-fighting, and how the frontend sustains 60+ fps.

---

## 1. End-to-End Data Flow

1. **Disaster Ingest (Node.js / TypeScript, `server/src/ingest/`):**
   - Runs immediately on server startup and every `INGEST_INTERVAL_MS` (default 5 minutes), or one-shot via `npm run ingest:once`.
   - Three fault-isolated adapters fetch live data with exponential backoff retry (`httpRetry.ts`):
     - `usgsEarthquakes.ts` → USGS GeoJSON summary feed
     - `gdacs.ts` → GDACS GeoJSON alerts + tropical cyclone track/timeline geometry
     - `eonet.ts` → NASA EONET v3 active natural events
   - Cross-source deduplication (`dedupe.ts`) merges matching reports across USGS, GDACS, and EONET using hazard-specific space-time windows, preserving canonical provenance in `alsoReportedBy` while keeping every single-source failure isolated.
2. **Weather Forecast & Verification Pipeline (Python, `pipeline/`):**
   - `pipeline/run.py` orchestrates fault-isolated model runs (`gfs`, `ifs`, `aifs`, `gfs_ml`):
     - Byte-range GRIB2 reads via `.idx` (NOAA GFS on AWS S3) or JSON-lines `.index` (ECMWF Open Data AWS/GCS/portal mirrors), decoded in-process by `gribberish` (zero external OS binary installs).
     - Unit normalization (`temp_k`, `u10`, `v10`, `clouds_pct`, `precip_mm_h`, `pressure_pa`) and longitude/latitude canonicalization (`+90°..-90°`, `-180°..+179.5°`, `0.5°` = `361×720` grid).
     - Quantization to compact 8-bit PNGs + JSON sidecars under `server/public/weather/<model>/<runId>/`, plus 1° float16 compressed verification archives under `pipeline/archive/<model>/<runId>.npz` (45-day retention).
     - `gfs_ml` runs after `gfs`, applying `ml/models/cnn_seasia.pt` + the `14–20 m/s` high-wind storm guard over Southeast Asia (`0–30°N, 90–130°E`, `5°` raised-cosine feather) with zero additional NOAA downloads.
     - `cyclone_tracker.py` tracks active cyclone vortices across models at `0.25°`; `verify.py` and `cyclone_verify.py` score archived runs against Copernicus ERA5 (or GFS+IFS analysis consensus) and GDACS/IBTrACS, updating `verification_scores`, `cyclone_verification`, and `server/public/weather/drift_monitor.json`.
3. **API & Static Delivery (Fastify, `server/src/`):**
   - Public GET-only REST endpoints (`/api/health`, `/api/events`, `/api/events/:id`, `/api/stats`, `/api/weather/models`, `/api/weather/manifest`, `/api/verification/summary`, `/api/verification/cyclones`, `/api/verification/training-report`, `/api/verification/drift`).
   - Hardened with configurable production CORS, `@fastify/rate-limit` on `/api/*` (exempting `/api/health` and immutable static assets), strict query validation against operator injection, `{ raw: 0 }` projections on all event responses, and credential masking in logs.
   - Immutable static serving (`Cache-Control: public, max-age=31536000, immutable` + gzip) for `/weather/*` and `/geo/*`.
4. **3D Globe Client (Vite + TypeScript + Three.js / `globe.gl`, `web/src/`):**
   - Renders Earth + weather shaders + custom instanced hazard meshes + unified dock UI (`layoutManager.ts`) inside one self-contained viewport with zero external links or popups.

---

## 2. MongoDB Collections & Indexes

Defined in [server/src/db.ts](../server/src/db.ts) and [pipeline/storage.py](../pipeline/storage.py):

| Collection | Purpose | Indexes |
| --- | --- | --- |
| `events` | Canonical deduplicated global disaster events | `idx_source_sourceId_unique`: `{ source: 1, sourceId: 1 }` **(unique)**<br>`idx_geometry_2dsphere`: `{ geometry: '2dsphere' }`<br>`idx_startTime`: `{ startTime: -1 }`<br>`idx_type_updatedTime`: `{ type: 1, updatedTime: -1 }`<br>`idx_alsoReportedBy`: `{ 'alsoReportedBy.source': 1, 'alsoReportedBy.sourceId': 1 }` |
| `weather_runs` | Per-model complete weather forecast run manifests | `idx_weather_model_runTime_unique`: `{ model: 1, runTime: -1 }` **(unique)**<br>`idx_weather_runId_model`: `{ runId: 1, model: 1 }` |
| `verification_scores` | Cosine-latitude-weighted gridded forecast verification scores (`RMSE`, `bias`, `persistenceRmse`, `skillScore`) | `{ model: 1, region: 1, variable: 1, truthSource: 1, leadHour: 1 }` **(unique)** |
| `cyclone_forecasts` | Per-model tracked tropical cyclone vortex forecast trajectories | `{ eventId: 1, model: 1, runId: 1 }` **(unique)**<br>`{ initTime: -1 }` |
| `cyclone_verification` | Aggregated tropical cyclone track error statistics (mean/median km vs GDACS or IBTrACS) | `{ model: 1, truthLevel: 1, leadHour: 1 }` **(unique)** |

---

## 3. Normalized Event Schema (`@disaster-globe/shared`)

Defined in [shared/src/event.ts](../shared/src/event.ts):

```ts
export interface Event<TTime = Date> {
  id?: string;                          // MongoDB hex ObjectId on API output
  source: string;                       // 'usgs' | 'gdacs' | 'eonet'
  sourceId: string;                     // Upstream stable identifier
  type: EventType;                      // earthquake | cyclone | flood | volcano | drought | wildfire | severe_storm | landslide | sea_lake_ice | dust_haze | tsunami | other
  title: string;
  severity: 0 | 1 | 2 | 3;              // 0=Minor, 1=Light/Green, 2=Strong/Orange, 3=Major/Red
  magnitude?: number;                   // Earthquake Mw or primary numeric metric
  geometry: GeoJsonPoint;               // [lon, lat] or [lon, lat, depth]
  track?: GeoJsonLineString;            // Observed cyclone track
  forecastTrack?: GeoJsonLineString;    // Official provisional forecast track
  startTime: TTime;
  updatedTime: TTime;
  url: string;                          // Stored internally; NEVER rendered as clickable external <a>
  props?: EventProps;                   // windKnots, category, pressureHpa, alertLevel, country, depthKm, status, description, timeline, modelTracks
  alsoReportedBy?: Array<{ source: string; sourceId: string }>;
  raw?: Record<string, unknown>;        // Stored internally; ALWAYS projected out (`raw: 0`) on public API
}
```

Default API freshness windows (`GET /api/events` without explicit `since`): earthquakes 7 days, active cyclones until `status === 'ended'`, floods/wildfires/landslides 14 days, sea/lake ice 30 days, droughts 60 days, volcanoes 180 days (or active).

---

## 4. Weather File Layout & Quantization

```text
server/public/weather/
├── gfs/<runId>/
│   ├── manifest.json            # Full frame table, grid metadata, bounds
│   ├── wind_f000.png            # 720×361 RGB PNG (R=u10, G=v10, B=speed)
│   ├── wind_f000.json           # Quantization {uMin, uMax, vMin, vMax, speedMax}
│   ├── temp_f000.png            # 720×361 8-bit Grayscale PNG (°C)
│   ├── temp_f000.json           # Quantization {min, max}
│   ├── clouds_f000.{png,json}   # 0..100 %
│   ├── precip_f000.{png,json}   # mm/h
│   └── pressure_f000.{png,json} # hPa
├── ifs/<runId>/                 # 6-hourly frames
├── aifs/<runId>/                # 6-hourly frames
├── gfs_ml/<runId>/              # 3-hourly frames (ML-corrected SE Asia Temp & Wind)
├── training_report.json         # Optional copy (API falls back to ml/models/evaluation_report.json)
└── drift_monitor.json           # Rolling 14d/30d GFS-ML vs Raw GFS closeness to ERA5
```

- **Canonical Grid:** `720 × 361` (`0.5°`), `lat` `+90.0°` (top row) down to `-90.0°` (bottom row), `lon` `-180.0°` (left column) to `+179.5°` (right column).
- **8-bit Linear Quantization:** $q = \text{round}\!\left(\text{clip}\!\left(\frac{x - x_{\min}}{x_{\max} - x_{\min}}, 0, 1\right) \times 255\right)$. Decoded on both GPU shaders and CPU point-probe sampling via $x = x_{\min} + \frac{q}{255}(x_{\max} - x_{\min})$.
- **Retention:** Atomic temp-file + `os.replace` writes; `prune_old_runs` keeps the latest `keep_runs` (default 2) display directories per model while retaining 45 days of compact 1° float16 `.npz` verification archives.

---

## 5. 3D Radial Layer Stacking & UI Layout Hierarchy

All spherical layers sit on concentric radii around `globe.gl`'s base sphere (`R = 100.0`) with explicit `renderOrder` and `depthWrite: false` on translucent shells to eliminate z-fighting at all camera altitudes:

| Radius (`THREE` units) | Layer | Blending / Depth | Notes |
| :---: | --- | --- | --- |
| `100.00` | Earth basemap (`globe.gl`) | Opaque, depthWrite `true` | Night lights + topology bump + atmosphere |
| `100.30` | Scalar weather shell (`weatherOverlayLayer.ts`) | Premultiplied/normal alpha, depthWrite `false` | Single draw call supporting normal stack, Difference Mode (`A − B`), Change Over Time (`now − ref`), and smoothed Auto Contrast (`2–98%`) |
| `100.65` | GPGPU Wind Particles (`windParticlesLayer.ts`) | Additive blending, depthWrite `false` | `20k` particles advected in WebGL float ping-pong FBOs with bright minimum-luminance speed ramp (zero black artifacts) |
| `100.85`–`101.20` | Near Me radius ring & great-circle arcs (`nearMeLayer.ts`) | Additive / translucent | Client-side only; zero server traffic |
| `101.25`–`101.55` | Disaster hazards & cyclone tracks (`hazardLayerManager.ts`) | Instanced custom GLSL meshes (`renderOrder` 4–6) | Per-hazard geometry & animations, click/hover raycasting |

### Unified UI Shell (`web/src/ui/layoutManager.ts`)

`layoutManager.ts` is the sole owner of panel geometry and responsive modes (`desktop ≥ 1200 px`, `tablet 768–1199 px`, `phone-portrait < 768 px`, `phone-landscape height ≤ 500 px`), coordinating CSS custom properties (`--z-globe`, `--z-dock`, `--z-scrim`, `--z-tooltip`) and centering the bottom legend/timebar/credits stack strictly in the free horizontal corridor between the left Events dock and right tabbed Inspector dock (`Layers | Details | Lab | Near me`).

---

## 6. Performance Design Decisions

- **Draw-call budget (~19 active calls, budget ≤ 30):** Hazards are batched per hazard type into `InstancedMesh` pools; all scalar weather variables share one single-pass fragment shader sphere; wind advection runs entirely on GPU ping-pong render targets.
- **Zero render-loop allocations:** Pre-allocated `THREE.Vector3` / `Matrix4` / `Color` scratch objects inside animation and picking loops (`hazardLayerManager.ts`, `nearMeLayer.ts`, `pointProbe.ts`); zero DOM layout reads inside `requestAnimationFrame`.
- **Zero black frames during scrubbing & model switching:** `weatherTextureManager.ts` preloads surrounding frames asynchronously, protects pinned reference frames (for Change Over Time), and defers old GPU texture disposal until replacement textures bind.
- **Zero-network point probing:** Hover tooltips and Near Me 5-day local weather sparklines decode directly from already-fetched 8-bit CPU pixel buffers cached alongside the WebGL textures.
