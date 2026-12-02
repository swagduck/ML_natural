# Pull Request Draft (`m6-station-check` -> `main`)

**Title:** `Release v1.0.0: NOAA GHCNh station verification, EN/VI language switch, and public release polish`

**Base branch:** `main`  
**Compare branch:** `m6-station-check`

---

## Summary

This pull request prepares **Disaster Globe** for its `v1.0.0` public release. It combines Milestone 6 real weather-station verification (NOAA NCEI GHCNh), the global English / Vietnamese (`EN` / `VI`) UI language toggle, and the final `v1.0.0` documentation, demo media, issue templates, and consistency tests.

## What Changed

### 1. Milestone 6 — Real Weather-Station Verification (NOAA GHCNh) & Diurnal Guard
- Added resumable NOAA NCEI GHCNh station ingestion & QC (`ml/stations_io.py`) and paired day-level block-bootstrap (`2,000` replicates) evaluation (`ml/evaluate_stations.py`) over `0–30°N, 90–130°E` (`406` temperature / `369` wind stations; Vietnam subset: `32` temperature / `7` ICAO airport wind stations) across the untouched `125`-day test period (`2025-07-01` – `2026-11-09`, `00Z`/`12Z` valid hours).
- Added paired `GFS-ML − Reference` 95% CIs against **Raw GFS**, **Station-Calibrated GFS**, **ECMWF IFS**, and **ECMWF AIFS** in `ml/models/station_evaluation.json`, [docs/ML_REPORT.md](ML_REPORT.md), [README.md](../README.md), and the in-app **Model Lab — Station Check** section.
- Added a smooth `cos²(π·h/12)` diurnal validity weight in `ml/inference.py` that switches the `GFS-ML` correction **off by design** around `06Z`/`18Z` (`13:00`/`01:00` ICT) after out-of-distribution testing uncovered afternoon Vietnam wind degradation (`+0.135 m/s`, CI `[+0.055, +0.214]`).
- Added validated Fastify endpoint `GET /api/verification/stations` and EN+VI Model Lab Station Check UI + GHCNh attribution in [DATA_SOURCES.md](../DATA_SOURCES.md) and the in-app credits popover.

### 2. Global English / Vietnamese (`EN` / `VI`) Switcher
- Added a top-bar language toggle (`#nav-lang-btn`) unifying all UI strings across Events, Details, Layers, Model Lab, Near Me, time controls, legends, and tooltips with zero EN/VI mixing (`web/src/i18n.ts` + Vitest coverage).

### 3. v1.0.0 Public Release Polish
- **Demo media:** Added 20-second hardware-WebGL demo GIF ([`docs/images/demo.gif`](images/demo.gif), `4.10 MB`, `720×405` at `8 fps`) and `1280×640` GitHub social preview ([`docs/images/social-preview.png`](images/social-preview.png), `618.5 KB`).
- **README front page & drift-prevention tests:** Rewrote the top of [README.md](../README.md) with CI/MIT badges, demo GIF, `What It Is`, `At a Glance`, marker-wrapped NOAA GHCNh RMSE table (`<!-- RESULTS:START -->` .. `<!-- RESULTS:END -->`), 3-line honest summary, safety disclaimer, `Known Limitations`, `What I Learned`, and Table of Contents. Added `ml/tests/test_docs_consistency.py` to assert README tables match `ml/models/station_evaluation.json` and `ml/models/evaluation_report.json` and that all relative links/images in `README.md` and `docs/*.md` resolve.
- **Release metadata & templates:** Added [CHANGELOG.md](../CHANGELOG.md), [docs/RELEASE_NOTES_v1.0.0.md](RELEASE_NOTES_v1.0.0.md), `.github/ISSUE_TEMPLATE/{bug_report.md,feature_request.md,config.yml}`, and [docs/GITHUB_ABOUT.md](GITHUB_ABOUT.md).

## Test & Verification Results

Simulated a clean CI runner from a fresh `git clone --branch m6-station-check` in an isolated temporary directory (deleted after verification):

- **Python CI (brand-new CPU-only Python `3.11` venv with only `requirements.txt`, no PyTorch / LightGBM / gitignored data):**
  - `python -m pytest pipeline/tests ml/tests -m "not network and not gpu" -v` -> **46/46 passed** (`2.86s`), including README-vs-JSON and link-resolution checks.
- **Node CI (fresh clone):**
  - `npm ci` -> `226` packages installed, `0` vulnerabilities.
  - `npm run typecheck` -> passed (`shared`, `server`, `web`).
  - `npm run build` -> passed (Vite production bundle built in `605ms`).
  - `npm test` -> **75/75 Vitest tests passed** (`42` server + `33` web).
  - `npm audit --omit=dev --audit-level=high` -> `0` vulnerabilities.
- **Local browser suites (verified on `m6-station-check` with zero subsequent `web/` edits):**
  - `npm run layout:check` -> **63/63 passed** across 7 viewports × 9 UI states.
  - `npm run test:near` -> **12/12 passed** (zero user coordinates leaked in any network request or URL).
- **Hygiene audit across all tracked files:**
  - Zero `.env`, `ml/data`, `ml/artifacts`, `pipeline/archive`, `server/public/weather`, or raw station observations tracked.
  - Zero real credentials, personal identifiers, or local absolute paths; zero `window.open` / `target="_blank"` / external `<a href>` in `web/` runtime code.
  - Only one tracked file exceeds `5 MB`: the committed `GFS-ML` checkpoint `ml/models/cnn_seasia.pt` (`6.76 MB`, loaded with `torch.load(..., weights_only=True)`). `docs/images/demo.gif` is `4.10 MB` (`<= 4.5 MB`).

## Honest Verification Summary & Limitations

- At validated `00Z`/`12Z` hours (`07:00`/`19:00` ICT), `GFS-ML` is **closer to station observations than raw GFS** (`T2m`: `1.601 °C` Box / `1.346 °C` VN vs raw GFS `1.863 °C` / `1.577 °C`; `Wind`: `2.013 m/s` Box / `1.674 m/s` VN vs raw GFS `2.283 m/s` / `1.808 m/s`).
- We do **not** claim `GFS-ML` is better or more accurate than ECMWF IFS or ECMWF AIFS: it is roughly on par with IFS across the full box (95% CIs include zero), trails IFS on Vietnam's `7` wind airports, and trails AIFS on both variables and domains.
- A simple per-station 2022–2024 bias subtraction (`Station-Calibrated GFS`) beat `GFS-ML` at stations, because `GFS-ML` was trained against Copernicus ERA5 — a reanalysis that is not ground truth and is not independent of surface observations.
- Around `06Z`/`18Z`, `GFS-ML` correction is switched off by design (returning raw GFS); test valid times cover `07:00`/`19:00` ICT only; Vietnam wind verification rests on `7` airports; `GFS-ML` wind must **not** be used for storm hazard communication; trained on GFS v16-era runs (`2022–2024`; NOAA GFS v17 status: planned, date unconfirmed).
- **Not for safety decisions:** Informational and educational visualization/research project only, not an official weather forecast or disaster warning system.
