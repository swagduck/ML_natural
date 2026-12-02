# Changelog

All notable changes to **Disaster Globe** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
