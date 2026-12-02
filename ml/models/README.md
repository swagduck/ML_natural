# GFS-ML Southeast Asia Production Model Bundle (`ml/models/`)

This directory contains the compact, self-contained production bias-correction bundles (`~10.8 MB` total across `GFS-ML v1` and `GFS-ML v2`) used by the `gfs_ml` and `gfs_ml2` weather models in Disaster Globe.

## Included Files

| File | Size | Purpose |
| --- | --- | --- |
| `cnn_seasia.pt` | `6.76 MB` | `GFS-ML v1`: 3-level Residual U-Net CNN weights (`1,767,218` parameters, ERA5-trained) + channel mean/std |
| `lgbm_m7_t2m.txt` | `3.10 MB` | `GFS-ML v2`: Station-trained multi-cycle LightGBM 2 m temperature residual booster (land-only, `300–500 km` support radius; wind did **not** pass the pre-registered gate and is not committed) |
| `static_fields.npz` | `0.03 MB` | Static 0.5° topography (`elevation_m`) and `land_sea_mask` over `0–30°N, 90–130°E` (`61×81` grid) |
| `cnn_card.json` | `0.01 MB` | Machine-readable model card for `GFS-ML v1` |
| `m7_model_card.json` | `0.05 MB` | Machine-readable model card for `GFS-ML v2` (feature list, `300–500 km` support radius, training station coords, gate decisions) |
| `evaluation_report.json` | `0.23 MB` | Untouched ERA5 test-set evaluation metrics, 95% block-bootstrap CIs, storm guard, and IFS/AIFS overlap |
| `station_evaluation.json` | `0.23 MB` | M6 NOAA GHCNh real-station verification report (`00Z`/`12Z` valid times) |
| `station_m7_evaluation.json` | `0.33 MB` | M7 NOAA GHCNh multi-cycle station-trained evaluation (S1/S2 dual-CI tables, 30d op check, Part C sparse U-Net) |

## Model Overview

- **Task:** Predict additive 2 m temperature (`°C`) and 10 m wind speed (`m/s`) residual corrections (`ERA5 − GFS`) over Southeast Asia (`0–30°N, 90–130°E`, `0.5°` grid) for NOAA GFS 00Z forecasts at leads `+12h..+120h`, blended smoothly into global GFS over a `5°` raised-cosine border feather.
- **Architecture:** 3-level Residual U-Net CNN (`base_ch=48`, 18 input channels, 2 residual output channels). Runs on CPU during pipeline inference in a few seconds per forecast cycle.
- **High-Wind Storm Guard (applied at inference):** Wind corrections are scaled by a raised-cosine weight `w(GFS wind speed)` equal to `1.0` below `14.0 m/s` and ramping smoothly to `0.0` at `20.0 m/s` (tuned strictly on the 44-date validation split). Temperature correction is unchanged.

## Training Splits & Data Sources

- **Train:** `2022-01-01` to `2024-12-24` (`273` init dates, 4-day stride, `1,638` fields)
- **Validation:** `2025-01-01` to `2025-06-22` (`44` init dates, `264` fields) — 5-day gap prevents `+120h` valid-time overlap
- **Untouched Test:** `2025-07-01` to `2026-11-09` (`125` init dates, `750` fields) — 5-day gap after validation
- **Inputs:** NOAA GFS `0.5°` (`00Z` cycle, U.S. Government public domain via AWS Open Data)
- **Reference Targets:** Copernicus C3S ERA5 hourly reanalysis (`0.25°` anti-aliased to `0.5°`) via Earthmover AWS Open Data (train) and Google Cloud ARCO-ERA5 (val/test).

## Key Untouched Test-Set Metrics (vs ERA5, `0–30°N, 90–130°E`, `n=125` dates)

| Model | T2m RMSE (`°C`) | T2m Bias (`°C`) | Wind RMSE (`m/s`) | Wind Bias (`m/s`) | Top 5% Wind (≥10 m/s) Bias |
| --- | --- | --- | --- | --- | --- |
| Raw NOAA GFS | `1.4360` | `-0.3818` | `1.6394` | `+0.2380` | `-0.1458` |
| Climatological Bias Baseline | `0.9660` | `-0.0763` | `1.5417` | `-0.0170` | `-0.7236` |
| LightGBM | `0.8558` | `-0.0391` | `1.2216` | `-0.0514` | `-1.6107` |
| U-Net CNN (unguarded) | `0.7986` | `-0.0287` | `1.1573` | `-0.0056` | `-1.3105` |
| **GFS-ML (CNN + Storm Guard)** | **`0.7986`** | **`-0.0287`** | **`1.2161`** | **`+0.0076`** | **`-1.1487`** |
| ECMWF IFS (reference) | `1.0586` | `-0.3050` | `1.2171` | `+0.0032` | `-0.5918` |
| ECMWF AIFS (reference) | `0.6806` | `+0.0699` | `0.9083` | `-0.2445` | `-0.7192` |

> **Honest Interpretation:** All figures above measure **closeness to ERA5**, not closeness to ground weather station observations. **ERA5 is a gridded reanalysis and is not independent of surface observations** (it assimilates synoptic station reports). Against NOAA GHCNh stations at validated `00Z`/`12Z` hours, `GFS-ML` is closer to station observations than raw GFS, but a simple per-station bias subtraction (`Station-Cal GFS`) beat `GFS-ML` due to ERA5 target offsets, and we do not claim `GFS-ML` is better or more accurate than ECMWF IFS or AIFS. Around `06Z`/`18Z` (`13:00`/`01:00` ICT), the `GFS-ML` correction is switched off by design (returning unmodified GFS), and Vietnam wind verification rests on only `7` ICAO airports. See [docs/ML_REPORT.md](../../docs/ML_REPORT.md) for full paired block-bootstrap CIs, regional/seasonal slices, storm case studies, and drift caveats.

## Known Caveats & Drift Notes

- **Do not use `GFS-ML` wind for storm hazard communication:** Station-like surface wind (sheltered anemometers) is systematically lower than open-exposure wind, and `GFS-ML` is trained against smoothed `0.5°` ERA5 wind fields. Even with the `14–20 m/s` storm guard, `GFS-ML` retains negative bias (`-1.15 m/s`) on top-5% ERA5 wind (`≥ 10 m/s`) and must **not** be used for storm hazard communication.
- **Trained on GFS v16-era data:** Accuracy may change after major NOAA GFS upgrades. Operational GFS v16 updates occurred on `2022-11-29` (NWS SCN 22-104 Updated, v16.3.0) and `2024-07-02` (NWS SCN 24-65, v16.3.16). GFS v17 (coupled C1152) is planned with target late 2027 per NWS PNS 26-29 Updated (no formal SCN yet).
- **Diurnal coverage (`06Z`/`18Z` switched off by design):** Because training used `00Z`/`12Z` valid times only (`07:00`/`19:00` ICT), inference applies a smooth `cos²(π·h/12)` diurnal weight that switches the `GFS-ML` correction off (`0.0`) at `06Z`/`18Z` (`13:00`/`01:00` ICT).
- **Graceful fallback:** If these weight files or PyTorch are absent, `pipeline.models.gfs_ml` logs a warning and disables `gfs_ml` cleanly without crashing GFS/IFS/AIFS runs.

## Required Attribution & Licence Notice

> **Contains modified Copernicus Climate Change Service information 2026** (ERA5 reanalysis accessed via Google Cloud ARCO-ERA5 and Earthmover AWS Open Data). Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

NOAA GFS inputs are U.S. Government public domain data accessed via AWS Open Data. Model training and inference code is MIT-licensed ([LICENSE](../../LICENSE)); these derived weights remain subject to Copernicus C3S / CC BY 4.0 attribution terms.
