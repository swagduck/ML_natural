# Disaster Globe

Interactive 60 fps 3D WebGL globe for live global natural hazards, multi-model weather forecasts, and weather-station-verified Southeast Asia ML bias correction.

[![CI](https://github.com/swagduck/ML_natural/actions/workflows/ci.yml/badge.svg)](https://github.com/swagduck/ML_natural/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![Animated 20-second demo of Disaster Globe rotating across the Pacific and Southeast Asia with live earthquakes, wildfires, GPGPU wind particles, model switching across GFS, IFS, and GFS-ML, Difference Mode over Southeast Asia, and the Model Lab Station Check panel with paired confidence intervals](docs/images/demo.gif)

## What It Is

Disaster Globe is a self-contained web application and Python data/ML pipeline that visualizes real-time global natural hazards alongside five global weather forecast models inside one browser page (zero popups or external redirects, with a full English / Vietnamese language toggle). Alongside the 3D globe, an in-app **Model Lab** scores forecasts against both Copernicus ERA5 reanalysis and real **NOAA GHCNh** surface weather stations (including blocked spatial holdout for unseen stations) so every bias-correction claim can be inspected directly.

### At a Glance

- **What it shows:** Live earthquakes, tropical cyclones (with observed + multi-model vortex tracks), wildfires, volcanoes, floods, and droughts layered over 0.5° global wind particles, 2 m temperature, cloud cover, precipitation, MSLP, Difference Mode (`Model A − Model B`), Change Over Time, and a client-side **Near Me** local hazard inspector.
- **Data it uses:** USGS Earthquakes, GDACS alerts/tracks, NASA EONET v3, NOAA GFS (AWS Open Data), ECMWF Open Data (IFS & AIFS), Copernicus ERA5 (ARCO-ERA5 & Earthmover AWS), NOAA NCEI GHCNh weather stations, NOAA IBTrACS v04r01, and offline GeoNames `cities15000`.
- **Models it compares:** NOAA GFS (physics), ECMWF IFS (physics), ECMWF AIFS (ML), **GFS-ML v1** (ERA5-trained 1.77M-parameter Residual U-Net CNN over `0–30°N, 90–130°E`), and **GFS-ML v2** (station-trained LightGBM 2 m temperature bias corrector over SE Asia land within `300–500 km` of training stations; wind kept unmodified GFS after failing the pre-registered high-wind veto).
- **How it was verified:** Strict time-based splits (`2022–2024` train, `5`-day gap, `2025-H1` validation, `5`-day gap, `2025-07-01..2026-11-09` untouched 125-day test) plus **blocked `K = 5` spatial holdout (`100 km` exclusion buffer)** over unseen **NOAA GHCNh** stations (`406` T2m / `369` wind eval stations; `437` T2m / `440` wind training stations), scored with 2,000-replicate paired dual (day + spatial-block) bootstrap 95% confidence intervals.

### Headline Verification Results (Real Stations — NOAA GHCNh)

#### 1. `00Z`/`12Z` Valid Times (`07:00`/`19:00` ICT) — ERA5-Trained `GFS-ML v1` vs. NWP & Station-Calibrated Baseline

Untouched test period (`2025-07-01` – `2026-11-09`, `125` init days, `00Z`/`12Z` valid times = `07:00`/`19:00` ICT; 2 m temperature elevation-adjusted at `6.5 K/km`; lower RMSE is closer to station observations):

<!-- RESULTS:START -->
| Model | T2m Box (406 st, °C) | T2m Vietnam (32 st, °C) | Wind Box (369 st, m/s) | Wind Vietnam (7 airports, m/s) |
| --- | :---: | :---: | :---: | :---: |
| Raw GFS | `1.863` | `1.577` | `2.283` | `1.808` |
| **GFS-ML** *(Guarded CNN)* | `1.601` | `1.346` | `2.013` | `1.674` |
| ECMWF IFS | `1.600` | `1.450` | `2.034` | `1.614` |
| ECMWF AIFS | `1.493` | `1.201` | `1.891` | `1.486` |
| Station-Calibrated GFS *(2022–24 bias)* | `1.479` | `1.311` | `1.421` | `1.369` |
<!-- RESULTS:END -->

`GFS-ML` is closer to station observations than raw GFS across both the Southeast Asia box and Vietnam at validated `00Z`/`12Z` hours.
It is roughly on par with ECMWF IFS (paired 95% CIs across the full box include zero, and IFS is closer on Vietnam's 7 wind airports) and behind ECMWF AIFS across both variables and domains.
A simple per-station bias subtraction (`Station-Calibrated GFS`) beat `GFS-ML` at stations, because `GFS-ML` was trained against ERA5 — a gridded reanalysis that is not ground truth and is not independent of station data.

#### 2. All Four GFS Cycles (`00/06/12/18Z` + 3-Hourly) — Station-Trained `GFS-ML v2` on Unseen Stations (`S2`, `K = 5` + `100 km` Buffer)

Untouched `125`-date test period across **all four GFS cycles** (`1,400,060` S2 T2m / `1,229,718` S2 wind station pairs; lower RMSE is closer to station observations; pre-registered gate uses the wider of day and spatial-block 95% CIs):

<!-- M7_RESULTS:START -->
| Model (All 4 Cycles, S2 Unseen Stations) | T2m Box (406 st, °C) | T2m Vietnam (32 st, °C) | Wind Box (369 st, m/s) | Wind Vietnam (7 airports, m/s) | Gate Outcome |
| --- | :---: | :---: | :---: | :---: | --- |
| Raw GFS | `2.170` | `1.945` | `2.291` | `1.812` | Reference |
| GFS-ML v1 *(ERA5 CNN, off at 06Z/18Z)* | `2.014` | `1.804` | `2.172` | `1.753` | Baseline |
| IDW 5-NN Spatial Transfer *(>100 km)* | `2.015` | `1.885` | `1.937` | `1.793` | Baseline |
| **GFS-ML v2** *(Station-Trained LightGBM)* | **`1.820`** | **`1.692`** | `1.729` *(not integrated)* | `1.662` *(not integrated)* | **T2m: INTEGRATE** · **Wind: DO NOT INTEGRATE** |
<!-- M7_RESULTS:END -->

On unseen stations across all four cycles, `GFS-ML v2` 2 m temperature passed every pre-registered gate and veto check (closer to station observations than raw GFS, `GFS-ML v1`, and IDW 5-NN in both the SE Asia box and Vietnam, including afternoon heat `12–16` LST `2.660 → 2.130 °C` and hottest 5% temperatures `2.866 → 2.260 °C`). Station-trained 10 m wind **failed** the pre-registered gate (Vietnam S2 CI vs `v1` included zero `[-0.164, +0.096]`, and it severely degraded the strongest 5% of observed winds by `+1.167 m/s` Box / `+1.898 m/s` Vietnam), so **`gfs_ml2` keeps unmodified GFS wind**.

**Exploratory stratified check (not part of the pre-registered decision; S2 unseen stations, 2 m temperature):** `GFS-ML v2` is closer to station observations than `GFS-ML v1` overall **mainly because `v2` works at all hours (`06Z`/`18Z`, `03/09/15/21Z`, and leads `< 12 h`) where `v1` is switched off or attenuated**. Inside `v1`'s validated domain (`00Z`/`12Z` valid hours, `lead ≥ 12 h`), `v2` does **not** beat `v1` on unseen stations, and `v1` is statistically closer even on the wider dual CI at `12Z` valid hour (`19:00` ICT) in Vietnam (`+0.125 [+0.076, +0.191] °C`), on the `12Z` cycle in Vietnam (`+0.072 [+0.045, +0.097] °C`), and on `00Z`-cycle `12Z` valid hour (`+0.130 [+0.038, +0.202] °C` Box; `+0.203 [+0.097, +0.322] °C` Vietnam):

<!-- M7_STRATIFIED:START -->
| Exploratory Stratum (`S2` Unseen T2m) | Box: Raw / `v1` / `v2` (`°C`) | Box `v2 − v1` (Wider 95% CI) | Vietnam: Raw / `v1` / `v2` (`°C`) | Vietnam `v2 − v1` (Wider 95% CI) |
| --- | :---: | :---: | :---: | :---: |
| **(a) `v1` fully active (`00Z`/`12Z`, `lead ≥ 12 h`)** | `2.104` / `1.713` / `1.801` | `+0.088` `[-0.004, +0.157]` *(day `[+0.072, +0.104]`)* | `1.761` / `1.364` / `1.555` | `+0.191` `[-0.032, +0.221]` *(day `[+0.162, +0.221]`)* |
| **(b) `v1` partly or fully off (all other hours/leads)** | `2.201` / `2.143` / **`1.829`** | **`-0.314`** `[-0.348, -0.258]` | `2.024` / `1.976` / **`1.752`** | **`-0.224`** `[-0.852, -0.168]` |
<!-- M7_STRATIFIED:END -->

On the `00Z` common-sample subset inside stratum `(a)`, ECMWF IFS (`1.608 °C` Box) and ECMWF AIFS (`1.491 °C` Box / `1.190 °C` Vietnam) remain closer to station observations than `GFS-ML v2` (`1.673 °C` Box / `1.514 °C` Vietnam) — we never claim `GFS-ML v1` or `GFS-ML v2` is better or more accurate than IFS or AIFS. Both `gfs_ml` (`v1`) and `gfs_ml2` (`v2`) are kept unchanged here; later-version options to test on a fresh holdout include valid-hour routing (`v1` at `00Z`/`12Z` `lead ≥ 12 h`, `v2` elsewhere) and retraining `v2` on denser init dates (see [docs/ML_REPORT.md](docs/ML_REPORT.md#911-exploratory-stratified-analysis-gfs-ml-v2-vs-gfs-ml-v1-by-v1-activity-cycle-valid-hour-s2-unseen-stations-2-m-temperature)).

> **Not for Safety Decisions:** Disaster Globe is an **informational and educational project**, **not** an official weather forecast or warning system. Do **not** use it for life-safety, evacuation, aviation, maritime, or emergency decisions. Always follow official advisories from your national meteorological and disaster authorities.

### Known Limitations

- **`GFS-ML v2` scope (land-only T2m, unmodified wind) & `00Z`/`12Z` trade-off:** `GFS-ML v2` corrects 2 m temperature **only over SE Asia land** (`land_fraction` ramp `0.2..0.5`) within **`300–500 km`** of the `437` training stations, smoothly tapering back to raw GFS over ocean and outside the support radius. Wind is **not** modified by `GFS-ML v2`. Exploratory stratified checks show `v2` beats `v1` overall mainly because `v2` operates across all hours (`06Z`/`18Z`, 3-hourly, `<12 h`); inside `v1`'s validated `00Z`/`12Z` (`lead ≥ 12 h`) domain on unseen stations, `v2` does not beat `v1` (`v1` is statistically closer at `12Z` in Vietnam and `00Z`-cycle `12Z` in both domains).
- **Grid-cell vs. point-station representativeness:** `GFS-ML v2` corrects `0.5°` (~50 km) GFS cells toward point weather-station observations adjusted to grid-cell elevation (`6.5 K/km` removed during training; added to plain cell values at map time) and cannot resolve local microclimates.
- **`GFS-ML v1` `06Z`/`18Z` correction switched off by design:** Around `06Z`/`18Z` (`13:00`/`01:00` local ICT), the `GFS-ML v1` CNN correction tapers to `0` (`cos²(π·h/12)` diurnal weight), returning unmodified raw GFS because those valid hours were outside its training set.
- **Vietnam wind verification rests on 7 airports:** Vietnam 10 m wind test metrics use only `7` ICAO airport stations because Vietnam WMO SYNOP wind stopped populating in GHCNh after March 2026 (`32` Vietnam stations participated in 2022–2024 training); the `369`-station SE Asia box is the primary wind sample.
- **Do not use ML wind for storm hazard communication:** Station-like surface wind (sheltered anemometers) is systematically lower than open-exposure wind, `GFS-ML v1` targets smoothed `0.5°` ERA5 wind, and M7 station-trained wind degraded the strongest 5% of winds by `+1.17..+1.90 m/s` (rejected by the pre-registered veto).
- **Trained on GFS v16-era data (`2022–2024`):** Accuracy may change after upstream GFS upgrades; NOAA's coupled **GFS v17** implementation status is **planned, date unconfirmed** (NWS `PNS 26-29 Updated` on `2026-10-28` shifted the target to late 2027; no formal SCN has been issued).

## What I Learned / What the Verification Found

- **The ERA5 vs. real stations gap:** Getting substantially closer to ERA5 reanalysis did not eliminate station-level bias, because ERA5 itself has systematic warm (`+0.29..+0.53 °C`) and sheltered-wind (`+0.97 m/s`) offsets against surface stations — and assimilates synoptic station reports, so it is not independent ground truth.
- **Station checks caught an out-of-distribution `06Z`/`18Z` bug in `v1`:** Evaluating live afternoon (`13:00` ICT) and overnight (`01:00` ICT) frames exposed statistically significant Vietnam afternoon wind degradation (`+0.135 m/s`, CI `[+0.055, +0.214]`) caused by extrapolating unseen `sin_hour = ±1`, prompting the diurnal guard in `GFS-ML v1` and motivating the all-4-cycle M7 retrain.
- **Training directly on multi-cycle stations (`GFS-ML v2`) beat per-station bias and spatial transfer overall — mainly via all-hours coverage:** Using only grid-cell features (plus validation-proven `RH 2m`, #1 at `14.42%` gain) across all four GFS cycles beat both `Station-Cal GFS` on known stations (`1.509` vs `1.658 °C` Box; `1.422` vs `1.521 °C` Vietnam) and `IDW 5-NN` + `GFS-ML v1` overall on unseen stations (`1.820 °C` Box / `1.692 °C` Vietnam), fixing daytime afternoon heat (`2.660 → 2.130 °C`). Exploratory stratified checks showed that this overall edge over `v1` comes mainly from hours/leads where `v1` is switched off or attenuated (`-0.314 °C` Box / `-0.224 °C` Vietnam), whereas inside `v1`'s validated `00Z`/`12Z` (`lead ≥ 12 h`) domain on unseen stations, `v2` does not beat `v1` (`+0.088 [-0.004, +0.157] °C` Box; `+0.191 [-0.032, +0.221] °C` Vietnam; `v1` is statistically closer at `12Z` Vietnam and `00Z`-cycle `12Z`).
- **Pre-registered vetoes caught station-wind damping before shipping:** Although station-trained wind lowered average station RMSE (`2.291 → 1.729 m/s` Box), pre-registered high-wind vetoes proved it severely degraded the strongest 5% of observed winds (`+1.167 m/s` Box, `+1.898 m/s` Vietnam) and failed the Vietnam spatial-block CI vs `v1` — keeping wind out of `gfs_ml2`.
- **Dual (day + spatial-block) bootstrapping & tabular vs. sparse CNN comparison:** Using the wider of day-level and geographic spatial-block bootstraps prevented overclaiming on spatially correlated station networks, and benchmarking a GPU sparse-supervision U-Net (`483 MB` VRAM) against tabular LightGBM on the exact same `K = 5` spatial folds showed LightGBM generalized better in every variable and domain (`1.820` vs `1.934 °C` Box T2m; `1.662` vs `1.957 m/s` VN Wind).

## Table of Contents

- [Screenshots](#screenshots)
- [Features](#features)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Southeast Asia ML Bias Correction (`GFS-ML`)](#southeast-asia-ml-bias-correction-gfs-ml)
- [Testing](#testing)
- [Performance](#performance)
- [Project Structure](#project-structure)
- [Limitations](#limitations)
- [Privacy ("Near Me")](#privacy-near-me)
- [How This Was Built](#how-this-was-built)
- [Acknowledgements & License](#acknowledgements)

---

## Screenshots

| Global 3D Hazards + Weather (`GFS-ML`, Wind & Temperature) | Difference Mode (`GFS-ML − GFS` at `+24h`) |
| :---: | :---: |
| ![3D globe displaying live global earthquake rings, volcanic plumes, wildfire flames, GPGPU wind streamlines, temperature overlay, 4-model Layers dock, and forecast time slider](docs/images/globe-weather-gfs-ml.jpg) | ![Difference Mode comparing GFS-ML minus Raw GFS 2m temperature at +24h with a smooth feathered border over Southeast Asia](docs/images/difference-mode-seasia.jpg) |

| Model Lab — Rolling 14d/30d Drift Monitor & ERA5 Verification | Model Lab — SE Asia ML Training Report (95% CIs) |
| :---: | :---: |
| ![Model Lab tab showing the rolling 14-day and 30-day GFS-ML vs Raw GFS drift monitor against ERA5 over Southeast Asia](docs/images/model-lab-verification.jpg) | ![Model Lab SE Asia ML Training Report table comparing Raw GFS, Climatological Bias, LightGBM, U-Net CNN, Guarded GFS-ML, ECMWF IFS, and ECMWF AIFS against ERA5](docs/images/model-lab-training-report.jpg) |

| Near Me — Client-Side Local Hazard Ranking & 5-Day Weather |
| :---: |
| ![Events dock on the left, 3D globe with tropical cyclone tracks in the center, and Near Me dock on the right using the offline Hanoi city fixture with privacy banner and 5-day weather sparkline](docs/images/near-me-local-hazards.jpg) |

---

## Features

- **Live Global Disaster Layer (Custom GLSL Shaders):** Ingests and deduplicates events every 5 minutes from **USGS Earthquakes**, **GDACS**, and **NASA EONET v3** with distinct GPU-instanced hazard visuals (expanding seismic rings, spinning cyclone vortices with observed + multi-model forecast tracks, rising volcanic ash plumes, flickering wildfire flames, flood ripples, drought/ice markers) and full detail inspector.
- **Global Weather Layers & Time Slider:** 0.5° global grids (`0..120h`) with GPGPU ping-pong **Wind Particles**, **2 m Temperature**, **Cloud Cover**, **Precipitation Rate**, and **Mean Sea Level Pressure** overlays, smooth temporal interpolation, zero-network **Point Probe** hover tooltip, **Change Over Time** (`vs +00h / previous frame / 24h earlier`), and **Auto (2–98%) vs Fixed Contrast** scaling.
- **Multi-Model Forecast Switching & Difference Mode:** Instant switching between **NOAA GFS** (physics), **ECMWF IFS** (physics), **ECMWF AIFS** (ML), **GFS-ML v1** (physics + Southeast Asia ERA5-trained U-Net), and **GFS-ML v2** (physics + station-trained LightGBM land 2 m temperature bias corrector), plus live GPU **Difference Mode (`Model A − Model B`)**.
- **Model Lab & Drift Monitor:** Cosine-latitude-weighted forecast verification against **Copernicus ERA5** (and GFS+IFS analysis consensus), cyclone track verification against **GDACS / NOAA IBTrACS**, full **SE Asia ML Training Report** with 95% block-bootstrap confidence intervals, and a **14-day / 30-day rolling drift monitor** with warning thresholds.
- **Near Me (Privacy-First, EN / VI):** Ranks nearby hazards by distance and hazard-specific relevance radii using browser geolocation (only after clicking **Locate me**), an offline **GeoNames `cities15000`** search bar, or clicking on the globe — plus a 5-day local weather sparkline and full **English / Vietnamese** UI dictionary.
- **Responsive Non-Overlapping Layout:** Single unified `layoutManager` dock architecture verified across 7 desktop, tablet, and phone viewports (including phone landscape) with zero panel overlap.

---

## Architecture

```mermaid
flowchart LR
    subgraph Upstream["Public Upstream Data Feeds"]
        USGS["USGS Earthquakes"]
        GDACS["GDACS Alerts & Tracks"]
        EONET["NASA EONET v3"]
        GFS["NOAA GFS (AWS S3)"]
        ECMWF["ECMWF IFS & AIFS (Open Data)"]
        ERA5["Copernicus ERA5\n(ARCO-ERA5 / Earthmover)"]
        IBTrACS["NOAA IBTrACS v04r01"]
    end

    subgraph Backend["Backend & Python Weather/ML Pipeline"]
        Ingest["Node/TS Ingest Scheduler\n(dedupe + upsert, 5m)"]
        Pipe["Python Weather Pipeline\n(gribberish byte-range, regrid, quantize)"]
        MLInf["GFS-ML Inference\n(ml/models/cnn_seasia.pt + Storm Guard)"]
        Verify["Verification & Drift Monitor\n(ERA5 + IBTrACS scoring)"]
        MLTrain["Offline ML Training Loop\n(ml/build_dataset -> train_cnn -> evaluate)"]
    end

    subgraph Storage["Storage & Static Assets"]
        Mongo[("MongoDB\nevents, weather_runs,\nverification_scores,\ncyclone_forecasts")]
        Static["Static Assets\nserver/public/weather/*.png,*.json\nserver/public/geo/cities15000.min.json"]
    end

    subgraph App["API & 3D Web Client"]
        API["Fastify API Server\n(CORS, rate-limit, gzip, immutable cache)"]
        Web["Vite + TypeScript + Three.js / globe.gl\n(GPGPU wind, scalar shaders, Model Lab, Near Me)"]
    end

    USGS & GDACS & EONET --> Ingest --> Mongo
    GFS & ECMWF --> Pipe
    Pipe --> MLInf
    Pipe & MLInf --> Static
    Pipe & MLInf --> Mongo
    Pipe & ERA5 & IBTrACS --> Verify --> Mongo
    Verify --> Static
    GFS & ERA5 --> MLTrain -. "ml/models/" .-> MLInf
    Mongo & Static --> API --> Web
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for collection schemas, indexes, radial sphere stacking, quantization formulas, and render-loop design.

---

## Quick Start

### Prerequisites

- **Node.js** `22.x`–`24.x` (pinned in [.nvmrc](.nvmrc): `24`) and **npm** `>= 10`
- **Python** `3.11.x` (pinned in [.python-version](.python-version): `3.11`) — needed for the weather pipeline and ML scripts
- **MongoDB**: either **Docker** (`docker compose up -d`, recommended for local development) or a **MongoDB Atlas** cluster

### 1. Clone & Install

```bash
git clone https://github.com/swagduck/ML_natural.git
cd ML_natural

# Install Node workspace dependencies and build @disaster-globe/shared
npm run setup

# (Optional — for weather forecast downloads, verification & pytest)
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note for `GFS-ML` & `GFS-ML v2` inference:** Pre-trained weights and evaluation bundles are included under `ml/models/`: `cnn_seasia.pt` (`6.76 MB`, requires CPU-only PyTorch via `pip install torch --index-url https://download.pytorch.org/whl/cpu`) for `gfs_ml`, and `lgbm_m7_t2m.txt` (`3.10 MB`, CPU-only LightGBM via `pip install lightgbm`) for `gfs_ml2`. If a runtime library or weight file is absent, that model disables itself cleanly with a warning while GFS, IFS, and AIFS continue normally.

### 2. Configure Environment

Copy `server/.env.example` to `server/.env`:

```bash
# Linux/macOS
cp server/.env.example server/.env

# Windows PowerShell
Copy-Item server\.env.example server\.env
```

Edit `server/.env` and set `MONGODB_URI` and `MONGODB_DB=disaster_globe`:

- **Option A — Local MongoDB via Docker (no cloud account required):**
  ```bash
  docker compose up -d
  ```
  Then set `MONGODB_URI=mongodb://127.0.0.1:27017` in `server/.env`. (MongoDB is bound exclusively to `127.0.0.1:27017` with persistent named volume `mongo_data`.)
- **Option B — MongoDB Atlas:**
  Set `MONGODB_URI=mongodb+srv://<user>:<db_password>@<cluster>.mongodb.net/` with a least-privilege database user restricted to `disaster_globe` (see [SECURITY.md](SECURITY.md)).

Verify database connectivity:

```bash
npm run db:check
```

### 3. Run the App (Server + Web)

```bash
npm run dev
```

Or run them in two terminals: `npm run dev:server` (Fastify on `http://localhost:3001`) and `npm run dev:web` (Vite on `http://localhost:5173`). Open `http://localhost:5173` — live disaster events hydrate automatically on startup (first ingest completes in ~5–15 seconds).

### 4. Run Disaster Ingest Only (One-Shot)

To fetch USGS + GDACS + NASA EONET into MongoDB once and exit without running the HTTP server:

```bash
npm run ingest:once
```

### 5. Run the Weather Forecast Pipeline

The app works immediately with live disaster events even before downloading weather textures. To populate global weather layers:

```bash
# Fast smoke run (~30–60 s, ~3.5 MB disk): GFS 0..24h every 6h
npm run pipeline:run -- --models gfs --step-hours 6 --max-hour 24 --skip-verify --skip-cyclones

# Full multi-model run (GFS 3-hourly + IFS 6-hourly + AIFS 6-hourly + GFS-ML v1 + GFS-ML v2 + verification)
npm run pipeline:run -- --models gfs,ifs,aifs,gfs_ml,gfs_ml2
```

| Pipeline Mode | Typical First-Run Time | Approximate Disk Use (`server/public/weather` + `pipeline/archive`) |
| --- | --- | --- |
| Quick GFS (`0..24h`, 6h step) | ~30–60 s | ~3.5 MB |
| Full GFS (`0..120h`, 3h step) | ~1–2 min | ~28 MB per run |
| Full 5 models (`gfs,ifs,aifs,gfs_ml,gfs_ml2`, 2 retained runs) | ~5–9 min | ~220–310 MB total |

Re-runs are idempotent: already-downloaded frames are skipped automatically.

---

## Southeast Asia ML Bias Correction (`GFS-ML`)

We trained a compact 3-level Residual U-Net CNN (`1.77M` parameters, `6.76 MB` checkpoint committed under [ml/models/](ml/models/README.md)) to predict additive 2 m temperature (`°C`) and 10 m wind speed (`m/s`) residuals (`ERA5 − GFS`) over Southeast Asia (`0–30°N, 90–130°E`, `0.5°` grid), feathered smoothly into global GFS across a `5°` raised-cosine border.

- **Dataset:** `2022-01-01` to `2026-11-09` (`00Z` cycles, `4`-day stride, `6` lead hours `+12h..+120h`, `13,103,532` grid-lead samples, `201 MB` compressed on disk). Inputs: NOAA GFS `0.5°` + static elevation & land-sea mask + `3×3` local neighborhood stats (18 channels, zero truth leakage). Targets: Copernicus ERA5 (`0.25°` anti-aliased to `0.5°`) via Earthmover AWS (train) and Google Cloud ARCO-ERA5 (val/test).
- **Time-Based Splits (5-day leakage gap):**
  - **Train:** `2022-01-01` – `2024-12-24` (`273` init dates)
  - **Validation:** `2025-01-01` – `2025-06-22` (`44` init dates)
  - **Untouched Test:** `2025-07-01` – `2026-11-09` (`125` init dates, `750` lead-date fields)
- **High-Wind Storm Guard:** Tuned strictly on the validation split (`w(GFS wind) = 1` below `14 m/s`, smoothly tapering to `0` at `20 m/s`), preserving cyclone peak winds while leaving temperature corrections unchanged.

### Untouched Test-Set Results vs ERA5 (`0–30°N, 90–130°E`, `n = 125` dates)

All metrics below measure **closeness to ERA5 reanalysis** (lower RMSE is closer to ERA5; 95% block-bootstrap confidence intervals are shown vs Raw GFS):

| Model | T2m RMSE (`°C`) | T2m Δ vs Raw GFS (95% CI) | T2m Bias (`°C`) | Wind RMSE (`m/s`) | Wind Δ vs Raw GFS (95% CI) | Wind Bias (`m/s`) | Top 5% Wind (≥10 m/s) Bias |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw NOAA GFS | `1.4360` | ref | `-0.3818` | `1.6394` | ref | `+0.2380` | `-0.1458` |
| Climatological Bias Baseline | `0.9660` | `-0.4700` `[-0.495, -0.447]` | `-0.0763` | `1.5417` | `-0.0976` `[-0.109, -0.087]` | `-0.0170` | `-0.7236` |
| LightGBM | `0.8558` | `-0.5802` `[-0.610, -0.552]` | `-0.0391` | `1.2216` | `-0.4178` `[-0.447, -0.390]` | `-0.0514` | `-1.6107` |
| U-Net CNN (unguarded) | `0.7986` | `-0.6374` `[-0.668, -0.609]` | `-0.0287` | `1.1573` | `-0.4821` `[-0.510, -0.454]` | `-0.0056` | `-1.3105` |
| **GFS-ML (CNN + Storm Guard)** | **`0.7986`** | **`-0.6374`** `[-0.668, -0.609]` | **`-0.0287`** | **`1.2161`** | **`-0.4233`** `[-0.445, -0.400]` | **`+0.0076`** | **`-1.1487`** |
| ECMWF IFS *(reference, `n=125`)* | `1.0586` | `-0.3774` `[-0.393, -0.362]` | `-0.3050` | `1.2171` | `-0.4223` `[-0.460, -0.386]` | `+0.0032` | `-0.5918` |
| ECMWF AIFS *(reference, `n=125`)* | `0.6806` | `-0.7554` `[-0.780, -0.731]` | `+0.0699` | `0.9083` | `-0.7311` `[-0.778, -0.685]` | `-0.2445` | `-0.7192` |

See [docs/ML_REPORT.md](docs/ML_REPORT.md) for full regional (`se_asia`, `vietnam_land`, `land`, `sea`), lead-time (`+12h..+120h`), seasonal (`DJF/MAM/JJA/SON`), and typhoon case-study breakdowns.

### Verification Against Real Weather Stations (NOAA GHCNh, `125` Test Days)

ERA5 is a gridded reanalysis — **not** ground truth, and **not independent of surface observations** (it assimilates synoptic station reports). We therefore verified all models directly against surface weather-station observations from **NOAA NCEI GHCNh** (`0–30°N, 90–130°E`; `406` temperature stations with `32` in Vietnam; `369` wind stations where **Vietnam wind rests on only `7` ICAO airports**, because Vietnam WMO SYNOP wind stopped populating in GHCNh after March 2026). Test valid times are `00Z`/`12Z` (`07:00`/`19:00` ICT), so daily max/min temperature is not covered. Temperature is elevation-adjusted at `6.5 K/km`; 95% CIs use 2,000-replicate paired day-level block bootstrap:

| Model | T2m Vietnam (`32` st, `°C`) | T2m Box (`406` st, `°C`) | Wind Box (`369` st, `m/s`) | Wind Vietnam (`7` airports, `m/s`) |
| --- | :---: | :---: | :---: | :---: |
| Raw NOAA GFS | `1.577` | `1.863` | `2.283` | `1.808` |
| Station-Calibrated GFS *(2022–24 bias subtraction)* | **`1.311`** | **`1.479`** | **`1.421`** | **`1.369`** |
| **GFS-ML (Guarded CNN)** | **`1.346`** | **`1.601`** | **`2.013`** | **`1.674`** |
| ECMWF IFS | `1.450` | `1.600` | `2.034` | `1.614` |
| ECMWF AIFS | `1.201` | `1.493` | `1.891` | `1.486` |
| *ERA5 (Reanalysis reference — not truth, not independent of obs)* | *`1.133`* | *`1.406`* | *`1.997`* | *`1.592`* |

**Paired day-level block-bootstrap RMSE differences for `GFS-ML − Reference` (95% CI, `2,000` replicates; negative = lower station RMSE for `GFS-ML`):**

| Comparison (`GFS-ML − Ref`) | T2m Vietnam (`32` st, `°C`) | T2m Box (`406` st, `°C`) | Wind Box (`369` st, `m/s`) | Wind Vietnam (`7` airports, `m/s`) |
| --- | :---: | :---: | :---: | :---: |
| `GFS-ML − Raw GFS` | `-0.231` `[-0.264, -0.198]` | `-0.263` `[-0.281, -0.244]` | `-0.271` `[-0.294, -0.246]` | `-0.134` `[-0.166, -0.104]` |
| `GFS-ML − Station-Cal GFS` | `+0.036` `[+0.007, +0.065]` | `+0.122` `[+0.107, +0.139]` | `+0.591` `[+0.558, +0.624]` | `+0.305` `[+0.239, +0.370]` |
| `GFS-ML − ECMWF IFS` | `-0.104` `[-0.140, -0.066]` | `+0.001` `[-0.014, +0.016]` *(n.s.)* | `-0.021` `[-0.044, +0.001]` *(n.s.)* | `+0.060` `[+0.029, +0.088]` |
| `GFS-ML − ECMWF AIFS` | `+0.145` `[+0.124, +0.167]` | `+0.108` `[+0.097, +0.118]` | `+0.122` `[+0.101, +0.146]` | `+0.188` `[+0.153, +0.222]` |

- **Pre-registered decision rule:** `GFS-ML` is **closer to station observations than raw GFS** for both 2m temperature and 10m wind at validated `00Z`/`12Z` hours (both Vietnam and Box 95% CIs exclude zero below 0). We do **not** claim `GFS-ML` is better or more accurate than ECMWF IFS or ECMWF AIFS: across the full box `GFS-ML` is statistically indistinguishable from IFS on both T2m (`[-0.014, +0.016]`) and wind (`[-0.044, +0.001]`), trails IFS on Vietnam's 7 wind airports (`[+0.029, +0.088]`), and trails AIFS on both variables in both Vietnam and the box.
- **Simple per-station bias subtraction beat `GFS-ML` at stations:** Subtracting each station's 2022–2024 mean GFS error (`Station-Cal GFS`) achieved lower station RMSE than `GFS-ML` in both Vietnam and the box for T2m and wind. This happens because `GFS-ML` is trained against 0.5° ERA5 targets and inherits systematic ERA5-vs-station target offsets (warm surface offset `+0.29..+0.53 °C` and open-grid wind offset `+0.97 m/s`), whereas per-station bias subtraction removes each station's local offset directly.
- **Switched off around `06Z`/`18Z` by design:** Testing recent `06Z`/`18Z` (`13:00`/`01:00` ICT) frames uncovered afternoon wind degradation in Vietnam (`+0.135 m/s`, CI `[+0.055, +0.214]`) because `sin_hour = ±1` was unseen in training. Around `06Z`/`18Z`, the `GFS-ML` correction is therefore **switched off by design** via a smooth `cos²(π·h/12)` diurnal validity weight (full correction at validated `00Z`/`12Z`, unmodified raw GFS at `06Z`/`18Z`), and the model is labeled **"Corrected only where validated"** in the UI.
- **Wind hazard caution:** Station-like wind (sheltered surface anemometers) is systematically lower than open-exposure wind, and `GFS-ML` targets smoothed 0.5° ERA5 wind; **`GFS-ML` wind must not be used for storm hazard communication.** See [docs/ML_REPORT.md](docs/ML_REPORT.md#8-milestone-6-verification-against-real-weather-stations-noaa-ghcnh) for full details and the experimental station-trained LightGBM spatial-holdout study.

### Reproducing the ML & Station Verification Pipeline

```bash
pip install -r requirements-ml.txt
# Plus PyTorch (see requirements-ml.txt for CPU vs CUDA 12.6 wheel commands)

npm run ml:build-dataset         # Downloads GFS + ERA5 into ml/data/ (~201 MB)
npm run ml:train                 # Trains 3-level Residual U-Net CNN (~2 min on RTX 3050 GPU; slower on CPU)
npm run ml:evaluate              # Runs full ERA5 test-set evaluation, bootstrap CIs & gate check
python -m ml.stations_io         # Downloads & QCs NOAA GHCNh stations into gitignored ml/data/stations/ (~44 MB)
python -m ml.evaluate_stations   # Runs GHCNh station verification, bootstraps & operational archive check
python -m ml.download_gfs_multicycle --splits train val test op30d --include-rh2m  # Multi-cycle GFS crops (~228 MB)
python -m ml.build_station_samples_m7 --splits train val test op30d               # Builds M7 station sample tables
python -m ml.train_eval_m7 --mode eval-all                                        # Runs S1/S2 dual-CI gate & exports lgbm_m7_t2m.txt
```

---

## Testing

| Suite | Command | Runs in GitHub CI? | What It Covers |
| --- | --- | :---: | --- |
| TypeScript typecheck | `npm run typecheck` | Yes | Strict typecheck across `shared`, `server`, `web` |
| Production build | `npm run build` | Yes | Full compilation & Vite production bundle |
| Vitest (server + web) | `npm test` | Yes | Config/CORS/rate-limit/security hardening, MongoDB indexes & dedupe (via `mongodb-memory-server`), multi-model API, Change/Contrast math, Near Me relevance & city search |
| Python pytest | `python -m pytest pipeline/tests ml/tests -m "not network and not gpu"` | Yes | Cycle picker, GRIB/unit normalization, quantization round-trip, cyclone vortex tracker, ERA5 verification, drift monitor, ML leakage & storm guard, graceful `gfs_ml` fallback |
| Layout audit (Playwright) | `npm run layout:check` | Local only* | Zero panel overlap / clipping across 7 viewports (`1920×1080` down to `390×844` & `844×390`) × 9 UI states (`63` checks) |
| Near Me E2E & Privacy | `npm run test:near` | Local only* | End-to-end geolocation/city/globe picking + verifies **zero** user coordinates appear in any network request or URL |

*\*Browser-driven Playwright scripts (`layout:check` and `test:near`) require a running local server (`npm run dev`) plus Chromium/Edge and are intentionally kept as local verification commands rather than GitHub Actions CI jobs.*

---

## Performance

Measured on **Windows 11, Node.js `v24.20.0`, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** at `1440×900` (`1.5×` DPR) using the in-app Dev GPU Perf overlay (`F` key) with `1,000` synthetic disaster events + `20,000` GPGPU wind particles:

| Active Scene Configuration | Avg FPS | 1%-Low FPS | Draw Calls | Est. GPU Texture Memory |
| --- | :---: | :---: | :---: | :---: |
| `GFS-ML` + Wind Particles + 2 m Temp + 1,000 events | **120.0 fps** | **91.3 fps** | `19` | `23.0 MB` |
| Difference Mode (`GFS-ML − GFS`) + Wind + 1,000 events | **119.8 fps** | **82.8 fps** | `19` | `33.6 MB` |

Design constraints maintained across every feature: ~30 draw-call budget, zero heap allocations and zero DOM layout reads inside `requestAnimationFrame`, and immutable `Cache-Control: public, max-age=31536000, immutable` caching for forecast textures.

---

## Project Structure

```text
.
├── .github/                  # GitHub Actions CI, Dependabot, issue & PR templates
├── docs/
│   ├── ARCHITECTURE.md       # System architecture, MongoDB indexes, WebGL stack
│   ├── ML_REPORT.md          # Full SE Asia ML & GHCNh station verification report
│   └── images/               # Demo GIF, 1280×640 social preview, and README screenshots
├── ml/
│   ├── models/               # Committed GFS-ML v1 (6.76 MB) & v2 T2m (3.10 MB) weights + reports + cards
│   ├── tests/                # Offline ML unit tests (leakage, splits, storm guard, M7 features/fallback)
│   └── *.py                  # Dataset builders, LightGBM & U-Net CNN trainers, evaluators, inference
├── pipeline/
│   ├── models/               # NOAA GFS, ECMWF IFS, ECMWF AIFS, GFS-ML v1, and GFS-ML v2 adapters
│   ├── truth/                # ERA5 (ARCO-ERA5 / Earthmover) & GFS+IFS consensus truth providers
│   ├── tests/                # Offline pipeline, cyclone tracker, and verification tests
│   └── *.py                  # Multi-model orchestrator, regridder, 1° archive, verification
├── scripts/                  # dev-runner, GeoNames city builder, Playwright layout & privacy suites
├── server/
│   ├── public/geo/           # Committed offline GeoNames cities15000.min.json
│   ├── src/                  # Fastify API, security hardening, USGS/GDACS/EONET ingest + dedupe
│   └── tests/                # Vitest unit & integration suites
├── shared/                   # Shared TypeScript event & weather contracts
├── web/                      # Vite + TypeScript + Three.js / globe.gl 3D frontend
├── DATA_SOURCES.md           # Verified data licences, terms, and in-app attribution text
├── THIRD_PARTY_LICENSES.md   # Full npm production + Python dependency license audit
├── SECURITY.md               # Vulnerability reporting & deployment security checklist
├── CONTRIBUTING.md           # Contributor workflow & checks
├── docker-compose.yml        # Local MongoDB 7.0 (localhost-only)
├── requirements.txt          # Pinned Python 3.11 runtime dependencies (CPU-only)
├── requirements-ml.txt       # Pinned Python ML training dependencies (+ PyTorch notes)
└── LICENSE                   # MIT License
```

---

## Limitations

Please read these limitations plainly before interpreting any forecast or verification chart:

1. **ERA5 is a reanalysis, not ground truth, and is not independent of surface observations:** ERA5 assimilates synoptic surface station reports; all Model Lab and Training Report comparisons against ERA5 measure **closeness to ERA5**, not proof of greater accuracy against reality or against ECMWF IFS/AIFS. ERA5 also smooths intense tropical cyclone peak winds relative to higher-resolution NWP models and best-track reconnaissance.
2. **Station-verification scope & simple per-station bias baseline:** Against NOAA GHCNh stations at validated `00Z`/`12Z` hours, `GFS-ML` is closer to station observations than raw GFS, **but a simple per-station bias subtraction (`Station-Cal GFS`) beat `GFS-ML`** because `GFS-ML` inherits ERA5's systematic grid-to-station target offsets. Around `06Z`/`18Z` (`13:00`/`01:00` ICT), the `GFS-ML` correction is **switched off by design** (reverting to unmodified raw GFS). Vietnam 10 m wind verification rests on only **7 ICAO airports** (SYNOP wind paused in GHCNh after March 2026).
3. **Do not use `GFS-ML` wind for storm hazard communication:** Station-like surface wind (sheltered anemometers) is systematically lower than open-exposure wind, and MSE-trained grid models damp extremes (`-1.31 m/s` unguarded bias on top-5% ERA5 wind; `-1.15 m/s` with the `14–20 m/s` storm guard, at a `+5.08%` overall ERA5 wind RMSE trade-off). **`GFS-ML` wind must not be used for storm hazard communication.**
4. **GFS v16 training regime & model drift:** `GFS-ML` was trained strictly on NOAA GFS v16-era runs (`2022–2024`). Its bias patterns may change after major GFS upgrades — NOAA's coupled **GFS v17** upgrade is planned with an unconfirmed implementation date (NWS Public Information Statement `PNS 26-29 Updated` in Oct 2026 revised the target to late 2027; no formal SCN yet). Monitor the rolling 14d/30d drift panel in Model Lab after upstream model updates.
5. **0.5° (~50 km) point-probe grid precision & upstream feed delays:** Global display grids and the point-probe / Near Me weather sampler operate at `0.5°` (~50 km at the equator), which cannot resolve microclimates or valleys. Upstream feeds (USGS, GDACS, NASA EONET, NOAA GFS, ECMWF Open Data, ARCO-ERA5) can be delayed or temporarily unavailable; recent ARCO-ERA5 months (~2–3 months) reflect provisional **ERA5T** fields.

---

## Disclaimer

This application is an **informational and educational visualization and research project**. It is **not** an official weather forecast or disaster warning system. Forecast maps, ML bias corrections, cyclone tracks, and "Near me" relevance tiers may be delayed, inaccurate, or incomplete. **Do not rely on this project for life-safety, evacuation, aviation, maritime, or emergency decisions.** Always follow official advisories from your national meteorological/hydrological service, civil defense agency, and local emergency authorities.

---

## Privacy ("Near Me")

- Clicking **Locate me** is strictly opt-in (the browser never prompts on page load).
- Your latitude and longitude are processed **exclusively in browser memory** against the global event list already fetched from `/api/events` and the weather textures already loaded on the GPU.
- Coordinates are **never** sent to our Fastify API server, never logged, never stored in MongoDB, and never placed in query strings or URL hashes.
- Remembering your location on the device is **off by default** (`localStorage` only when checked, cleared immediately via **Forget location**).
- **How this is tested:** `npm run test:near` ([scripts/near-me-e2e.mjs](scripts/near-me-e2e.mjs)) intercepts every outgoing network request across geolocation, offline city search, and globe picking, asserting zero occurrences of user coordinates in URLs, headers, or request payloads.

---

## How This Was Built

I defined the scope, directed the work milestone by milestone, reviewed every result and ran the evaluations. Most of the code was written with an AI coding agent under my direction. Numbers in this repository come from the tests and measurements described in [docs/ML_REPORT.md](docs/ML_REPORT.md).

---

## Roadmap

- Self-host verified NASA Visible Earth (Black Marble / SRTM) textures and replace the runtime CDN starfield with a procedural WebGL starfield shader (see [DATA_SOURCES.md](DATA_SOURCES.md)).
- Evaluate later-version `GFS-ML v2` upgrades on a fresh holdout window (valid-hour routing between `v1` at `00Z`/`12Z` `lead ≥ 12 h` and `v2` elsewhere, or retraining `v2` with denser init-date stride matching `v1`).
- Expand multi-cycle (`06Z`/`18Z`) ECMWF IFS/AIFS overlap archiving and marine buoy coverage for open-ocean temperature verification.
- Automate regional bias-correction re-gating and retraining ahead of NOAA GFS v17.
- Optional headless WebGL / Playwright nightly workflow for automated visual regression checks.

---

## Acknowledgements

- **Data Providers:** NOAA National Weather Service (GFS via AWS NODD), European Centre for Medium-Range Weather Forecasts (ECMWF Open Data IFS & AIFS, CC BY 4.0), Copernicus Climate Change Service (ERA5 via Google Cloud ARCO-ERA5 and Earthmover AWS Open Data), NOAA NCEI (GHCNh surface stations and IBTrACS v04r01), U.S. Geological Survey (USGS Earthquake Hazards Program), Global Disaster Alert and Coordination System (GDACS — EC-JRC / UN-OCHA), NASA EONET v3, and GeoNames (`cities15000`, CC BY 4.0). Full attribution and terms are documented in [DATA_SOURCES.md](DATA_SOURCES.md).
- **Open-Source Libraries:** Three.js, `globe.gl`, `three-globe`, Fastify, MongoDB Node Driver, Vite, Vitest, PyTorch, LightGBM, `gribberish`, `xarray`, `zarr`, `icechunk`, `numpy`, and `scipy`. Complete license audit in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

---

## License

Source code is licensed under the [MIT License](LICENSE). External datasets, the offline GeoNames gazetteer (`server/public/geo/cities15000.min.json`), and derived ML weights (`ml/models/`) remain subject to their respective upstream data licenses listed in [DATA_SOURCES.md](DATA_SOURCES.md).
