# Disaster Globe v1.0.0

First public release of **Disaster Globe**, an interactive 60 fps 3D WebGL globe combining real-time global natural hazards, four global weather forecast models, an in-app verification lab, and a Southeast Asia ML bias-correction study (`GFS-ML`).

## Highlights

- **Live Global Hazards (3D GLSL):** 5-minute deduplicated feeds from USGS Earthquakes, GDACS (with observed + multi-model tropical cyclone tracks), and NASA EONET v3 inside a single-page responsive dock with full **English / Vietnamese** switching.
- **Multi-Model Global Weather (`0..120h`):** NOAA GFS, ECMWF IFS, ECMWF AIFS, and `GFS-ML` with 20,000 GPGPU wind particles, temperature, cloud cover, precipitation, MSLP, Difference Mode (`Model A − Model B`), Change Over Time, and Auto/Fixed Contrast.
- **Privacy-First "Near Me":** Client-side local hazard ranking and 5-day weather sparkline via opt-in geolocation, offline GeoNames `cities15000` search, or globe clicking — zero user coordinates leave the browser.
- **Model Lab & Real Weather-Station Verification (NOAA GHCNh):** Verified on an untouched 125-day test period (`2025-07-01` – `2026-11-09`, `00Z`/`12Z`) across `406` temperature (`32` Vietnam) and `369` wind (`7` Vietnam airports) stations with paired day-level block-bootstrap 95% CIs (`GFS-ML` T2m RMSE `1.601 °C` Box / `1.346 °C` VN vs raw GFS `1.863 °C` / `1.577 °C`; wind `2.013 m/s` Box / `1.674 m/s` VN vs raw GFS `2.283 m/s` / `1.808 m/s`).
- **Honest Verification Result:** `GFS-ML` is closer to station observations than raw GFS at validated `00Z`/`12Z` hours; it is roughly on par with ECMWF IFS across the box (behind IFS on Vietnam's 7 wind airports) and behind ECMWF AIFS; a simple per-station 2022–2024 bias subtraction (`Station-Calibrated GFS`) beat `GFS-ML` at stations because `GFS-ML` was trained against ERA5 reanalysis (not ground truth, and not independent of station data).

## Key Limitations & Disclaimer

- **`GFS-ML` scope:** Correction is switched off by design around `06Z`/`18Z` (`13:00`/`01:00` ICT); station test valid times are `07:00`/`19:00` ICT only; Vietnam wind rests on `7` airports; trained on GFS v16-era runs (`2022–2024`; GFS v17 is planned, date unconfirmed).
- **Wind hazard caution:** Station-like surface wind is systematically lower than open-exposure wind — do **not** use `GFS-ML` wind for storm hazard communication.
- **Not for safety decisions:** Disaster Globe is an informational and educational project, not an official weather forecast or disaster warning system. Never rely on it for life-safety, evacuation, aviation, maritime, or emergency decisions; always follow official national meteorological and civil defense advisories.

See [CHANGELOG.md](../CHANGELOG.md) and [docs/ML_REPORT.md](ML_REPORT.md) for full details.
