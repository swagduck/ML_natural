# Changelog

All notable changes to **Disaster Globe** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added — Milestone 7: Station-Trained Multi-Cycle Bias Correction (`GFS-ML v2`)

- **Multi-Cycle Station-Trained LightGBM (`gfs_ml2`, 2 m Temperature Only):** Trained directly on NOAA NCEI GHCNh surface observations (`437` T2m / `440` wind training stations across Southeast Asia, including `32` in Vietnam) across all four GFS cycles (`00/06/12/18Z`) and 3-hourly valid hours (`03/09/15/21Z`) using strictly grid-cell features (`22` features for T2m including validation-proven `RH 2m`, zero station IDs or climatologies; train/serve-consistent `6.5 K/km` elevation target alignment). Committed compact CPU-only model bundle [`ml/models/lgbm_m7_t2m.txt`](ml/models/lgbm_m7_t2m.txt) (`3.10 MB`), [`ml/models/m7_model_card.json`](ml/models/m7_model_card.json), and [`ml/models/station_m7_evaluation.json`](ml/models/station_m7_evaluation.json).
- **Pre-Registered Spatial-Holdout Gate (`K = 5` Geographic Blocks + `100 km` Exclusion Buffer, Dual Day + Spatial-Block 2,000-Replicate Bootstrap 95% CIs):**
  - **2 m Temperature (`INTEGRATE`):** Passed all 6 S2 unseen-station baseline checks (Raw GFS `2.170 → 1.820 °C` Box, `1.945 → 1.692 °C` Vietnam; `GFS-ML v1` `2.014 / 1.804 °C`; IDW 5-NN `2.015 / 1.885 °C`) and all diurnal/heat/extreme vetoes (`0` vetoes triggered; afternoon `12–16` LST `2.660 → 2.130 °C`; hottest 5% `2.866 → 2.260 °C`). Also outperformed a GPU sparse-supervision U-Net benchmark on the same spatial folds and passed a 30-day all-4-cycle + 3-hourly operational check with zero valid-hour degradations.
  - **10 m Wind (`DO_NOT_INTEGRATE`):** Rejected by pre-registered rules after failing the Vietnam S2 spatial CI vs `v1` (`[-0.164, +0.096]`) and degrading the strongest 5% of observed winds (`+1.167 m/s` Box / `+1.898 m/s` Vietnam) plus Vietnam `12–18` LST wind (`+0.100 m/s`). `gfs_ml2` keeps unmodified GFS wind, and wind weights were not committed.
- **Land-Only + Support-Radius Inference & Pipeline Integration (`ml/inference_v2.py`, `pipeline/models/gfs_ml2.py`):** Applies `GFS-ML v2` T2m corrections exclusively over SE Asia land (`land_fraction` ramp `0.2..0.5`) within the verified `300–500 km` station support radius and `5°` regional border feather, with graceful fallback if `lightgbm` or weights are absent.
- **5-Model UI & Model Lab M7 Station Check (`EN` + `VI`):** Expanded the Layers dock model switcher to a 5-model `3×2` grid (`GFS`, `IFS`, `AIFS`, `GFS-ML v1`, `GFS-ML v2`) with plain-language scope notice, added `GET /api/verification/stations-m7`, and added a complete bilingual **Station-Trained Model (M7)** section in Model Lab (gate badges, S1/S2 dual-CI tables, `00Z` IFS/AIFS/ERA5 common-sample reference, Skill-vs-LST & Error-vs-Distance SVG charts, per-station S2 improvement map, 30-day check, Part C sparse U-Net comparison, and explicit caveats).
- **Automated Documentation Consistency:** Added README M7 results markers (`<!-- M7_RESULTS:START -->` .. `<!-- M7_RESULTS:END -->`) verified by offline pytest against `ml/models/station_m7_evaluation.json`.

## [1.0.0] - 2026-12-02

Initial public release of **Disaster Globe** — an interactive 3D WebGL global natural-hazard and multi-model weather forecast viewer with an offline/live verification suite and Southeast Asia ML bias correction (`GFS-ML`).

### Added

- **Live 3D Global Disaster Layer:** Custom GLSL-shader hazard visuals (expanding seismic rings, spinning tropical cyclone vortices with observed + multi-model forecast tracks, volcanic ash plumes, wildfire flames, flood ripples, drought/ice markers) fed by a 5-minute deduplicated ingest scheduler for **USGS Earthquakes**, **GDACS**, and **NASA EONET v3** backed by MongoDB.
- **Global Multi-Model Weather Pipeline & WebGL Shaders:** Python pipeline fetching `0.5°` global grids (`0..120h`) via byte-range GRIB decoding (`gribberish`) for **NOAA GFS** (physics), **ECMWF IFS** (physics), **ECMWF AIFS** (ML), and **GFS-ML**, rendered with 20,000 GPGPU ping-pong wind particles, 2 m temperature, cloud cover, precipitation rate, MSLP, zero-network Point Probe, **Difference Mode (`Model A − Model B`)**, **Change Over Time**, and **Auto (2–98%) vs Fixed Contrast**.
- **Model Lab, ERA5 Verification & Drift Monitor:** Cosine-latitude-weighted verification against **Copernicus ERA5** (`ARCO-ERA5` / Earthmover AWS) with GFS+IFS analysis consensus fallback, cyclone vortex tracking verified against GDACS and **NOAA IBTrACS v04r01**, and a rolling 14-day / 30-day `GFS-ML` vs Raw GFS drift monitor.
- **Southeast Asia ML Bias Correction (`GFS-ML`):** Compact 3-level Residual U-Net CNN (`1.77M` parameters, `6.76 MB` checkpoint loaded with `torch.load(..., weights_only=True)`) over `0–30°N, 90–130°E` with `5°` raised-cosine border feathering, strict time-based train/val/test splits (`2022–2024` / `2025-H1` / `2025-07-01..2026-11-09`, 5-day leakage gaps), a validation-tuned `14–20 m/s` high-wind storm guard, and a `cos²(π·h/12)` diurnal validity weight that switches the correction off around `06Z`/`18Z` (`13:00`/`01:00` ICT).
- **Real Weather-Station Verification (NOAA NCEI GHCNh):** Direct verification on the untouched 125-day test period (`406` temperature / `369` wind stations across Southeast Asia; `32` temperature / `7` ICAO airport wind stations in Vietnam) with 2,000-replicate paired day-level block-bootstrap 95% confidence intervals and an in-app **Model Lab — Station Check** section. At validated `00Z`/`12Z` hours, `GFS-ML` is closer to station observations than raw GFS, roughly on par with ECMWF IFS across the box (behind IFS on Vietnam's 7 wind airports), behind ECMWF AIFS, and beaten at stations by simple per-station 2022–2024 bias subtraction (`Station-Calibrated GFS`) because `GFS-ML` was trained against ERA5 reanalysis (not ground truth, not independent of surface observations).
- **Privacy-First "Near Me" & Global EN / VI Language Switch:** Client-side local hazard ranking and 5-day weather sparkline using opt-in browser geolocation, offline GeoNames `cities15000` city search, or globe clicking with zero coordinates transmitted over the network, paired with a global **English / Vietnamese** switcher and unified non-overlapping responsive dock layout (zero external links or popups inside `web/`).
- **Testing, CI & Release Documentation:** Automated Vitest (`server` + `web`), offline Python `pytest` (including README-vs-JSON consistency and relative-link checks), Playwright layout (`63` viewport × state checks) and Near Me privacy E2E suites, GitHub Actions CI (`Node`, `Python 3.11`, `gitleaks`, advisory `npm audit`), issue/PR templates, demo GIF & `1280×640` social preview, and full architecture/ML/data-source documentation.

### Security

- Explicit CORS origin allowlist, Helmet CSP headers, per-route Fastify rate limiting, strict query parameter validation, localhost-only Docker MongoDB binding (`127.0.0.1:27017`), safe PyTorch `weights_only=True` checkpoint loading, and CI secret scanning via `gitleaks`.

### Known Limitations

- Informational and educational visualization/research project only — **not** an official forecast or safety warning system.
- `GFS-ML` correction is switched off by design around `06Z`/`18Z`, station test evaluation covers `00Z`/`12Z` (`07:00`/`19:00` ICT) only, Vietnam wind verification rests on `7` airports, `GFS-ML` wind must **not** be used for storm hazard communication, and the model was trained on GFS v16-era runs (`2022–2024`; NOAA GFS v17 status: planned, date unconfirmed).
