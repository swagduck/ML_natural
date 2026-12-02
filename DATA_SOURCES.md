# Data Sources, External Assets & Attribution

This document lists every external data feed, meteorological archive, geographic dataset, and visual asset used by **Disaster Globe**, along with its verified license/terms, redistribution rules, and the exact plain-text attribution displayed inside the app (see [web/index.html](web/index.html)).

> **Note:** Our own application source code is MIT-licensed ([LICENSE](LICENSE)), but third-party datasets and derived outputs (such as `server/public/geo/cities15000.min.json` and the trained bias-correction weights under `ml/models/`) remain subject to their respective upstream data licenses below.

---

## Summary Table

| Source / Asset | Used For | License / Terms | Raw / Derived Redistribution Allowed? | In-App Attribution Text |
| --- | --- | --- | --- | --- |
| **NOAA GFS** (via AWS NODD `noaa-gfs-bdp-pds`) | 0.5°/0.25° global physics weather forecasts (`wind`, `temp`, `clouds`, `precip`, `pressure`), cyclone vortex tracking, ML inputs | U.S. Government Public Domain (NOAA Open Data Dissemination) | Yes (raw & derived) | `NOAA GFS 0.5° / 0.25° (physics-based global forecast model; U.S. Government public domain via AWS Open Data).` |
| **ECMWF Open Data — IFS & AIFS Single** | 0.25° global physics (IFS) and ML (AIFS) forecasts, cyclone vortex tracks, multi-model verification | **CC BY 4.0** + ECMWF Open Data Terms of Use | Yes (raw & derived, with CC BY 4.0 attribution + disclaimer) | `Contains modified data from ECMWF open data (IFS physics-based, AIFS machine-learning), © 2026 European Centre for Medium-Range Weather Forecasts (ECMWF), Source: www.ecmwf.int, published under Creative Commons Attribution 4.0 International (CC BY 4.0). ECMWF does not accept any liability whatsoever for any error or omission in the data, their availability, or for any loss or damage arising from their use.` |
| **Copernicus C3S ERA5** (via Google Cloud `ARCO-ERA5` & Earthmover AWS Open Data Icechunk) | Reanalysis reference truth for Model Lab verification, rolling drift monitoring, and GFS-ML bias-corrector training | **CC BY 4.0** / Licence to use Copernicus Products | Yes (derived verification statistics & trained ML weights allowed with mandatory C3S notice + EC/ECMWF disclaimer) | `Contains modified Copernicus Climate Change Service information 2026 (ERA5 hourly reanalysis accessed via Google Cloud ARCO-ERA5 and Earthmover AWS Open Data). Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.` |
| **NOAA NCEI GHCNh** (via AWS NODD `noaa-ghcnh-pds`) | Real surface weather-station observations (2m temperature, 10m wind speed) for independent Southeast Asia / Vietnam station verification and `GFS-ML v2` 2m temperature bias-correction training | U.S. Government Public Domain (NOAA/NCEI) + **WMO Resolution 40** notice for select non-U.S. meteorological records | **Derived aggregated metrics, station metadata & derived `GFS-ML v2` weights only** (raw station observations are never committed, redistributed, or served via API) | `NOAA NCEI Global Historical Climatology Network hourly (GHCNh) surface weather-station observations via AWS Open Data (U.S. Government public domain; WMO Resolution 40 applies to select international station records — only aggregated verification metrics and metadata are served, never raw observations).` |
| **USGS Earthquake Hazards Program** | Real-time global earthquake GeoJSON feeds (`all_day.geojson` / `all_week.geojson`) | U.S. Government Public Domain (credit requested) | Yes (raw & derived) | `USGS Earthquake Hazards Program (live GeoJSON feeds; U.S. Geological Survey public domain).` |
| **NASA EONET v3** | Active global natural events (wildfires, volcanoes, severe storms, floods, sea/lake ice, dust/haze) | U.S. Government / NASA Open Data | Yes (raw & derived) | `NASA EONET v3 (Earth Observatory Natural Event Tracker; NASA open data).` |
| **GDACS** (EC-JRC / UN-OCHA) | Global disaster alerts & provisional tropical cyclone tracks / impact metadata | **CC BY 4.0** / European Commission reuse policy + GDACS Terms & Disclaimer (indicative use only) | Yes (with mandatory attribution + indicative-only / non-liability disclaimer; see note below) | `Global Disaster Alert and Coordination System (GDACS — European Commission JRC and United Nations OCHA; provisional alerts and storm tracks, indicative situational awareness only, no liability accepted).` |
| **NOAA NCEI IBTrACS v04r01** | Final tropical cyclone best-track archive for cyclone track verification | U.S. Government Public Domain (citation requested) | Yes (raw & derived) | `NOAA NCEI IBTrACS v04r01 (International Best Track Archive for Climate Stewardship — final tropical cyclone best-track archive).` |
| **GeoNames `cities15000`** | Offline city search gazetteer (`server/public/geo/cities15000.min.json`, cities with population ≥ 15,000) | **CC BY 4.0** | Yes (derived trimmed JSON committed in repo with CC BY 4.0 attribution) | `Contains modified data from GeoNames cities15000 (www.geonames.org), licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). Filtered to cities with population ≥ 15,000 and trimmed for offline browser search.` |
| **Globe Basemap & Sky Textures** (`three-globe` example images via jsDelivr) | 3D Earth-at-night surface (`earth-night.jpg`), elevation bump (`earth-topology.png`), starfield backdrop (`night-sky.png`) | `three-globe` repo is **MIT**; Earth imagery derives from NASA Visible Earth / Black Marble public-domain composites; **`night-sky.png` upstream provenance is undocumented** (see flag below) | Loaded from jsDelivr CDN at runtime (not vendored in this repo) | `Globe basemap textures via three-globe (MIT) using NASA Visible Earth / Black Marble public-domain composites.` |

---

## Detailed Source Notes & Verification

### 1. NOAA Global Forecast System (GFS)
- **Access:** Official NOAA Open Data Dissemination (NODD) AWS S3 bucket (`https://noaa-gfs-bdp-pds.s3.amazonaws.com`), byte-range GRIB2 reads via `.idx` sidecars.
- **License & Redistribution:** Works of the U.S. Federal Government (NOAA/NWS) are in the public domain and unrestricted for raw or derived redistribution. NOAA requests standard credit.
- **Usage in App:** Global 0.5° weather overlays (`wind`, `temp`, `clouds`, `precip`, `pressure`), cyclone vortex tracking, verification, and input predictors for the Southeast Asia GFS-ML bias corrector.

### 2. ECMWF Open Data (IFS & AIFS Single)
- **Access:** Official ECMWF Open Data mirrors (`https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com`, `https://storage.googleapis.com/ecmwf-open-data`, and `https://data.ecmwf.int/forecasts`), 0.25° resolution, byte-range GRIB2 reads via `.index` JSON-lines sidecars.
- **License & Redistribution:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) plus ECMWF Open Data Terms of Use. Commercial and non-commercial use, modification, and redistribution are permitted when full copyright, source (`www.ecmwf.int`), CC BY 4.0 license statement, and ECMWF non-liability disclaimer are retained.
- **Usage in App:** Global weather overlays (IFS physics, AIFS Single ML), cyclone vortex tracking, and Model Lab verification.

### 3. Copernicus Climate Change Service (C3S) ERA5 Reanalysis
- **Access:**
  - Google Cloud Public Datasets **ARCO-ERA5** Zarr store (`gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`).
  - Earthmover AWS Open Data ERA5 Icechunk store (`s3://earthmover-sample-data` / public ERA5 mirror) for recent ERA5T latency coverage.
  - Optional fallback: Copernicus Climate Data Store (`cdsapi`, disabled unless user installs `cdsapi` and provides personal credentials locally).
- **License & Redistribution:** Distributed under the Copernicus / **CC BY 4.0** terms (*Licence to use Copernicus Products*). Regridded verification metrics, drift reports, and ML weights trained on ERA5 targets (`ml/models/cnn_seasia.pt`) are permitted derived products provided the mandatory attribution (`Contains modified Copernicus Climate Change Service information 2026`) and the European Commission / ECMWF non-liability disclaimer are included alongside the app and model card.
- **Caveat:** Recent days (within ~2–3 months) use **ERA5T** (initial release), which is subject to minor revisions before final ERA5 consolidation.

### 4. USGS Earthquake Hazards Program
- **Access:** Official GeoJSON summary feed (`https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson`).
- **License & Redistribution:** U.S. Government public domain. Credit to the U.S. Geological Survey is requested.

### 5. NASA EONET v3
- **Access:** Official NASA Earth Observatory Natural Event Tracker REST API (`https://eonet.gsfc.nasa.gov/api/v3/events`).
- **License & Redistribution:** NASA Open Data / U.S. Government public domain. Attribution to NASA/EONET is requested.

### 6. GDACS (Global Disaster Alert and Coordination System)
- **Access:** Official GDACS GeoJSON events API (`https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH` and geometry endpoints).
- **License & Terms:** Operated jointly by the European Commission (JRC/ECHO) and United Nations (OCHA/UNOSAT). Published under **CC BY 4.0** / European Commission reuse policy with specific GDACS terms:
  - Must credit **"Global Disaster Alert and Coordination System, GDACS"**.
  - **Indicative only:** Data is provided for situational awareness and impact estimation and must **not** be used for life-safety or critical emergency decision-making.
  - **No liability / no geopolitical endorsement:** Neither the European Commission nor the UN accepts liability for use of the data, nor endorses boundaries/place names.
  - **API hygiene:** Our server polls conservatively (default every 5 minutes) and never proxies arbitrary user requests to GDACS.
- **Compliance Status:** Raw GDACS payloads are stripped (`projection: { raw: 0 }`) from all public API responses; attribution and safety disclaimer are displayed in-app and in [README.md](README.md).

### 7. NOAA NCEI IBTrACS v04r01
- **Access:** Official NCEI CSV endpoints (`ibtracs.ACTIVE.list.v04r01.csv` and `ibtracs.last3years.list.v04r01.csv`).
- **License & Redistribution:** U.S. Government public domain (NOAA/NCEI); scholarly citation to Knapp et al. (2010/2018, IBTrACS v04r01) is requested and included in our docs.

### 8. GeoNames (`cities15000`)
- **Access:** Built offline via [scripts/build-cities.py](scripts/build-cities.py) from `https://download.geonames.org/export/dump/cities15000.zip`, producing the trimmed offline asset [server/public/geo/cities15000.min.json](server/public/geo/cities15000.min.json).
- **License & Redistribution:** **CC BY 4.0**. Redistribution of the modified/filtered JSON is allowed with explicit credit to GeoNames (`www.geonames.org`), CC BY 4.0 notice, and description of modifications (filtered to population ≥ 15,000, stripped to name/country/lat/lon/population).

### 9. NOAA NCEI GHCNh (Global Historical Climatology Network hourly)
- **Access:** Official NOAA Open Data Dissemination (NODD) AWS S3 bucket (`https://noaa-ghcnh-pds.s3.amazonaws.com`), anonymous read-only HTTPS access to per-station yearly pipe-separated (`psv`) files under `hourly/access/by-year/<YYYY>/psv/GHCNh_<ID>_<YYYY>.psv` and metadata under `hourly/doc/`. (Replaces NOAA ISD, which retired on 2025-08-24.)
- **License & Redistribution:** NOAA/NCEI dataset is U.S. Government public domain, while **WMO Resolution 40 (Cg-XII)** governs commercial redistribution of select non-U.S. national meteorological service records.
- **Compliance Status:** Raw station observation files are downloaded strictly into gitignored `ml/data/stations/` for local training/evaluation and are **never** committed to git, redistributed, or exposed via any API endpoint. Only precomputed aggregated verification statistics, station metadata, and downsampled forecast-vs-observation scatter values (without raw timestamps) are committed in `ml/models/station_evaluation.json` and `ml/models/station_m7_evaluation.json` (served by `GET /api/verification/stations` and `GET /api/verification/stations-m7`), together with the derived aggregated 2 m temperature bias-correction booster `ml/models/lgbm_m7_t2m.txt` and `ml/models/m7_model_card.json` (for research and educational use under WMO Resolution 40; zero raw observations are encoded or recoverable).

---

## Flagged Assets & Recommended Production Hardening

### Flag 1 — Globe Basemap & Starfield Textures (`web/src/main.ts`)
- **Current behavior:** [web/src/main.ts](web/src/main.ts) loads three textures at runtime from jsDelivr (`https://cdn.jsdelivr.net/npm/three-globe/example/img/`):
  1. `earth-night.jpg` (derived from NASA Visible Earth / Black Marble)
  2. `earth-topology.png` (derived from NASA SRTM / Visible Earth elevation)
  3. `night-sky.png` (starfield backdrop)
- **Why this is flagged:**
  1. While the `vasturiano/three-globe` library is MIT-licensed, its `example/img/` directory does not include per-image provenance headers or an explicit upstream license note for `night-sky.png`.
  2. Referencing an unpinned `@latest` CDN URL adds an external third-party runtime dependency (if jsDelivr is unreachable or changes example paths, globe textures fail to load).
- **Proposed Fix (for production / commercial deployments):**
  - Replace `earth-night.jpg` and `earth-topology.png` with self-hosted images downloaded directly from **NASA Visible Earth** (Black Marble 2016 / Bathymetry & Topography — explicitly U.S. Government public domain) under `web/public/textures/`.
  - Replace `night-sky.png` with either a procedural WebGL starfield shader (zero image license risk) or a verified **NASA SVS Deep Star Maps** public-domain starfield texture.
  - Because this release pass makes no visual/behavioral changes to the app, the current runtime URLs are left intact and transparently documented here.

### Flag 2 — GDACS Indicative-Only & API Volatility Terms
- **Why this is flagged:** GDACS explicitly stipulates that its feeds are indicative only, carry no SLA/liability, and may change schema without notice.
- **Mitigation already implemented:** Our GDACS adapter isolates failures cleanly (USGS and EONET continue unaffected if GDACS fails or changes format), polls at a gentle 5-minute interval, never forwards raw payloads publicly, and displays a clear non-official-warning disclaimer in the app and README.
