# Southeast Asia GFS-ML Bias-Correction Report

This report documents the dataset, split methodology, baselines, model architectures, untouched test-set evaluation (with 95% block-bootstrap confidence intervals), high-wind storm guard tuning, rolling drift monitoring, and honest limitations for the **GFS-ML (SE Asia)** bias-correction model packaged in [ml/models/](../ml/models/README.md).

> **Framing Note:** Sections 1–7 evaluate **closeness to Copernicus ERA5 reanalysis**, which is a gridded assimilation product — not ground weather station observations, and **not independent of surface observations** (ERA5 assimilates synoptic station reports). Lower RMSE vs ERA5 means closer agreement with ERA5 and is **never** presented as a claim that `GFS-ML` is better or more accurate than ECMWF IFS or AIFS. Section 8 verifies all models directly against NOAA GHCNh surface stations with paired block-bootstrap 95% CIs.

---

## 1. Objective & Domain

- **Goal:** Learn additive bias corrections ($\Delta T_{2\text{m}}$, $\Delta W_{10\text{m}}$) that reduce systematic NOAA GFS forecast errors over Southeast Asia relative to ERA5, and ship the model inside the app only if it beats both **Raw GFS** and a strong **Climatological Bias** baseline on both validation and untouched test sets with statistically significant 95% block-bootstrap confidence intervals.
- **Region:** `0–30°N, 90–130°E` (`61 × 81` grid at `0.5°`), blended back into global GFS over a `5°` raised-cosine border feather so grids outside the region remain bit-for-bit identical to GFS.
- **Evaluation Sub-Domains:** Full box (`0–30°N, 90–130°E`), SE Asia core (`5–25°N, 100–115°E`), Vietnam land (`8–24°N, 102–110°E` ∩ `lsm ≥ 0.5`), Land (`lsm ≥ 0.5`), and Sea (`lsm < 0.5`).

---

## 2. Dataset & Regridding Consistency

- **Inputs:** NOAA GFS `0.5°` (`00Z` cycle, AWS Open Data `noaa-gfs-bdp-pds`), leads `+12, +24, +48, +72, +96, +120 h`.
- **Reference Targets:** Copernicus C3S ERA5 hourly reanalysis (`0.25°`) coarsened to `0.5°` with an identical separable `3×3` binomial anti-aliasing kernel across both sources:
  - **Train (`2022–2024`):** Earthmover AWS Open Data ERA5 Icechunk store.
  - **Validation & Test (`2025–2026`):** Google Cloud Public Datasets `ARCO-ERA5` Zarr store.
  - **Cross-mirror consistency check:** Verified on overlap dates (`max_abs ≤ 0.016 °C` for 2 m temperature, `≤ 0.007 m/s` for 10 m wind speed).
  - **ERA5T notice:** The most recent ~2–3 months of ARCO-ERA5 are preliminary **ERA5T** fields subject to minor consolidation updates.
- **Sampling & Size:** `4`-day init stride (near-independent synoptic regimes), `442` init dates (`2022-01-01` through `2026-11-09`), `0` missing dates, `13,103,532` total grid-lead samples (`201.2 MB` compressed on disk; `105.0 MB` GFS+ERA5 pairs + `22.5 MB` ECMWF IFS/AIFS overlap reference).

### Predictor Features (18 Channels, Zero Truth Leakage)

1. Forecast meteorology: `gfs_t2m_c`, `gfs_u10`, `gfs_v10`, `gfs_wind_speed`, `gfs_mslp_hpa`
2. Forecast timing: `lead_hour`, `sin_doy`, `cos_doy`, `sin_hour`, `cos_hour`
3. Static geography: `lat`, `lon`, `elevation_m`, `land_sea_mask`
4. Spatial context (`3×3` neighborhood): `t2m_nb3_mean`, `t2m_nb3_std`, `wind_nb3_mean`, `wind_nb3_std`

Unit test `test_feature_construction_no_truth_leakage_and_3x3_stats` verifies no target fields enter the feature tensor.

---

## 3. Strict Time-Based Splits (5-Day Gap)

Because forecasts extend to `+120 h` (5 days), a strict **5-day buffer** separates every split so no training valid time ever overlaps a validation or test valid time:

| Split | Init Date Range | Init Dates | Fields (`×6` leads) | Purpose |
| --- | --- | :---: | :---: | --- |
| **Train** | `2022-01-01` – `2024-12-24` | `273` | `1,638` | Model fitting & climatological bias lookup |
| *(gap)* | `2024-12-25` – `2024-12-31` | — | — | ≥5-day leakage gap |
| **Validation** | `2025-01-01` – `2025-06-22` | `44` | `264` | Early stopping, model selection, storm guard tuning |
| *(gap)* | `2025-06-23` – `2025-06-30` | — | — | ≥5-day leakage gap |
| **Test (Untouched)** | `2025-07-01` – `2026-11-09` | `125` | `750` | Final reporting & gate verification only |

---

## 4. Baselines & Candidate Models

1. **Raw NOAA GFS:** Unmodified GFS forecast.
2. **Climatological Bias Baseline (`clim_bias`):** Per-grid-cell, per-month, per-lead mean `(ERA5 − GFS)` fitted strictly on the training split.
3. **LightGBM (`lightgbm`):** Per-variable gradient-boosted trees on the 18 tabular features (trained in `71 s` on CPU).
4. **3-Level Residual U-Net CNN (`cnn`):** Compact spatial U-Net (`base_ch=48`, `1,767,218` parameters, dual residual output heads for `Δt2m` and `Δwind`, cosine-latitude-weighted MSE loss, AdamW `lr=1e-3`, weight decay `1e-4`, AMP fp16 on NVIDIA GeForce RTX 3050 Laptop GPU, `125.7 s` total training time, peak `475.9 MB` VRAM, best validation epoch `11/19`).
5. **GFS-ML Production (`cnn_guarded`):** The U-Net CNN plus the validation-tuned high-wind storm guard (`14–20 m/s`).

**Model Selection Gate Result:** Both LightGBM and CNN passed the gate on validation and test splits. Because the U-Net CNN outperformed LightGBM by `> 5%` on both variables (`6.7%` lower T2m RMSE, `5.3%` lower Wind RMSE vs LightGBM), the U-Net CNN was selected as the production backend (`ml/models/cnn_seasia.pt`).

---

## 5. Untouched Test-Set Results (`2025-07-01` – `2026-11-09`, `n = 125` dates)

All confidence intervals use **day-level block bootstrapping** (`1,000` resamples over the 125 test init dates).

### 5.1 2 m Temperature (`°C`, Closeness to ERA5)

| Model | Box RMSE | Box Bias | Δ vs Raw GFS (95% CI) | Δ vs Clim Bias (95% CI) | SE Asia RMSE | Vietnam Land RMSE | Land RMSE | Sea RMSE | Top 5% Hot (≥29.1 °C) RMSE / Bias |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw GFS | `1.4360` | `-0.3818` | ref | — | `1.4394` | `1.8956` | `2.0976` | `0.8058` | `1.3023` / `-0.7599` |
| Clim Bias | `0.9660` | `-0.0763` | `-0.4700` `[-0.495, -0.447]` | ref | `0.9487` | `1.1452` | `1.2436` | `0.7499` | `1.0146` / `-0.7018` |
| LightGBM | `0.8558` | `-0.0391` | `-0.5802` `[-0.610, -0.552]` | `-0.1102` `[-0.120, -0.100]` | `0.8280` | `1.0027` | `1.1259` | `0.6395` | `1.0612` / `-0.8724` |
| **GFS-ML (CNN)** | **`0.7986`** | **`-0.0287`** | **`-0.6374`** `[-0.668, -0.609]` | **`-0.1674`** `[-0.179, -0.155]` | **`0.7501`** | **`0.9156`** | **`1.0482`** | **`0.5994`** | **`0.9797` / `-0.7744`** |
| ECMWF IFS *(ref)* | `1.0586` | `-0.3050` | `-0.3774` `[-0.393, -0.362]` | — | `1.0544` | `1.3704` | `1.5027` | `0.6584` | `1.1639` / `-0.6385` |
| ECMWF AIFS *(ref)* | `0.6806` | `+0.0699` | `-0.7554` `[-0.780, -0.731]` | — | `0.6257` | `0.7564` | `0.9008` | `0.5028` | `0.7067` / `-0.3228` |

*(Temperature correction is unaffected by the wind storm guard, so `cnn` and `cnn_guarded` are identical for T2m.)*

### 5.2 10 m Wind Speed (`m/s`, Closeness to ERA5)

| Model | Box RMSE | Box Bias | Δ vs Raw GFS (95% CI) | SE Asia RMSE | Vietnam Land RMSE | Land RMSE | Sea RMSE | Top 5% Wind (≥10.0 m/s) RMSE / Bias |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw GFS | `1.6394` | `+0.2380` | ref | `1.5371` | `1.0671` | `0.9432` | `1.9427` | `2.5468` / `-0.1458` |
| Clim Bias | `1.5417` | `-0.0170` | `-0.0976` `[-0.109, -0.087]` | `1.4095` | `0.8521` | `0.7448` | `1.8650` | `2.6247` / `-0.7236` |
| LightGBM | `1.2216` | `-0.0514` | `-0.4178` `[-0.447, -0.390]` | `1.1166` | `0.6596` | `0.6004` | `1.4752` | `2.5201` / `-1.6107` |
| U-Net CNN (unguarded) | `1.1573` | `-0.0056` | `-0.4821` `[-0.510, -0.454]` | `1.0332` | `0.6181` | `0.5706` | `1.3971` | `2.2219` / `-1.3105` |
| **GFS-ML (Guarded)** | **`1.2161`** | **`+0.0076`** | **`-0.4233`** `[-0.445, -0.400]` | **`1.0628`** | **`0.6208`** | **`0.5719`** | **`1.4747`** | **`2.4676` / `-1.1487`** |
| ECMWF IFS *(ref)* | `1.2171` | `+0.0032` | `-0.4223` `[-0.460, -0.386]` | `1.1199` | `0.6998` | `0.6391` | `1.4593` | `2.1381` / `-0.5918` |
| ECMWF AIFS *(ref)* | `0.9083` | `-0.2445` | `-0.7311` `[-0.778, -0.685]` | `0.8159` | `0.5319` | `0.5170` | `1.0779` | `1.6241` / `-0.7192` |

### 5.3 Seasonal Consistency (Test Wind RMSE `m/s`, Box)

| Season | Raw GFS | Clim Bias | U-Net CNN | GFS-ML (Guarded) | ECMWF IFS | ECMWF AIFS |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DJF` (`n=132`) | `1.4311` | `1.3342` | `1.0259` | `1.0297` | `1.1297` | `0.8533` |
| `MAM` (`n=138`) | `1.4083` | `1.3054` | `0.9994` | `1.0105` | `1.0806` | `0.8392` |
| `JJA` (`n=234`) | `1.8077` | `1.6814` | `1.2593` | `1.3433` | `1.3085` | `0.9544` |
| `SON` (`n=246`) | `1.6952` | `1.6268` | `1.2039` | `1.2847` | `1.2441` | `0.9290` |

Notice how `GFS-ML (Guarded)` tracks `U-Net CNN` closely in calmer seasons (`DJF`, `MAM`) and pays its storm-guard RMSE trade-off specifically during monsoon/typhoon seasons (`JJA`, `SON`) when high-wind events (`>14 m/s`) occur.

---

## 6. High-Wind Storm Guard & Typhoon Case Study

### Why a Storm Guard Was Needed

On the untouched test set, the unguarded U-Net CNN had a **`-1.3105 m/s` bias** on the top 5% windiest points (`≥ 10.0 m/s`), because MSE training learns to shrink high-wind predictions toward the smoother ERA5 climatology — severely damping tropical cyclone cores.

### Validation-Only Tuning & Honest Test Trade-Off

We tuned a smooth raised-cosine weight $w(\text{speed})$ strictly on the 44-date validation split:
- $w = 1.0$ for GFS wind $\le 14.0\text{ m/s}$ (full ML correction),
- $w$ tapers smoothly to $0.0$ between $14.0$ and $20.0\text{ m/s}$,
- $w = 0.0$ for GFS wind $\ge 20.0\text{ m/s}$ (passes unmodified GFS peak winds through).

**Honest test-set trade-off (explicitly reported):**
- **Overall wind RMSE cost:** `1.1573 → 1.2161 m/s` (**`+5.08%`** — exceeds `1%` on the test set because 2025–2026 included more strong monsoon/typhoon wind points than the dry/transition Jan–Jun 2025 validation split!). Even with this cost, Guarded `GFS-ML` still beats Raw GFS by `-0.4233 m/s` (`95% CI [-0.445, -0.400]`) and beats Climatological Bias by `-0.3257 m/s` (`95% CI [-0.346, -0.305]`).
- **Top 5% wind (`≥ 10.0 m/s`):** Bias improves from `-1.3105` to `-1.1487 m/s` (bootstrap diff `+0.156 m/s`, `CI [+0.104, +0.217]`), while RMSE increases from `2.2219` to `2.4676 m/s` (still slightly below Raw GFS `2.5468 m/s`, because ERA5 itself under-resolves sharp typhoon cores).

### Real Storm Case Study (`2026-10-20 00Z`, `+72h` valid `2026-10-23 00Z`, peak `22.5°N, 124.0°E`)

| Model | Box Max 10 m Wind (`m/s`) | Wind at GFS Core Point (`m/s`) |
| --- | :---: | :---: |
| Raw NOAA GFS | `52.86` | `52.86` |
| U-Net CNN (unguarded) | `24.68` *(damped by >50%!)* | `23.55` |
| **GFS-ML (Guarded)** | **`52.86`** *(preserved)* | **`52.86`** |
| ERA5 Reanalysis *(smoothed 0.25°→0.5°)* | `30.31` | `10.84` *(track/phase offset)* |

This case illustrates both why the storm guard is essential (preventing the ML model from erasing a `52.9 m/s` typhoon core down to `24.7 m/s`) **and** why ERA5 penalizes sharp storm cores in RMSE when GFS has any storm-track phase offset. Because station-like surface wind is systematically lower than open-exposure wind and `GFS-ML` targets smoothed `0.5°` ERA5 fields, **`GFS-ML` wind must not be used for storm hazard communication.**

---

## 7. Operational Drift Monitor & Upstream GFS Upgrades

- **Upstream GFS changes during/after training (verified against NWS notices):**
  - `2022-11-29` (`NWS SCN 22-104 Updated`): GFS `v16.2.2 → v16.3.0`.
  - `2024-07-02` (`NWS SCN 24-65`): GFS `v16.3.16` minor update.
  - **GFS v17 (coupled C1152):** Planned, date unconfirmed (`NWS PNS 26-29 Updated` on `2026-10-28` shifted target to late 2027; no formal SCN yet).
- **Live Drift Monitor (`pipeline/verify.py` + Model Lab):** Computes rolling **14-day** and **30-day** RMSE ratios (`gfs_ml / raw_gfs`) against ERA5 over SE Asia (`5–25°N, 100–115°E`) at `+24h` and `+72h`. Flags a **Drift Warning** badge whenever any rolling ratio exceeds its test-period reference ratio by `> +0.10` (or `>= 1.0`). Monitoring is informational only — `GFS-ML` is never auto-disabled silently.

---

## 8. Milestone 6: Verification Against Real Weather Stations (NOAA GHCNh)

> **Why this check matters:** Sections 1–7 evaluated **closeness to ERA5**, which is a gridded atmospheric reanalysis — **not** ground truth, and **not independent of surface observations** because ERA5's data assimilation system ingests synoptic surface station reports. In Milestone 6 we verify all forecasts directly against surface weather-station observations over Southeast Asia (`0–30°N, 90–130°E`, Vietnam focus) using **NOAA NCEI Global Historical Climatology Network hourly (GHCNh)** from AWS Open Data (`noaa-ghcnh-pds`; replacing NOAA ISD, which retired on `2025-08-24`).

### 8.1 Station Dataset, QC & Matching Methodology
- **Source & Period:** `443` active candidate stations in `0–30°N, 90–130°E` downloaded across `2022-01-01` – `2026-11-28` into local gitignored storage (`ml/data/stations/obs/`, `43.62 MB` compact `.npz`). Raw station observations are never committed to git or served by the API.
- **Quality Control:** Rejects GHCNh flagged quality codes (`2`, `3`, `6`, `7`, and alphabetic flags) and implausible values outside `[-10, 50] °C` or `[0, 60] m/s`. Observations are matched to the nearest record within `±30 min` of each forecast valid time.
- **Inclusion Rule (locked prior to test evaluation):** `>= 70%` valid observations at `00Z`/`12Z` across the 125-day test period (`2025-07-01..2026-11-09`) AND `>= 50%` valid across `2022–2024`:
  - **2m Temperature:** **406 stations** across 18 countries/territories — **32 in Vietnam** (North `15`, Central `8`, South `9`); `233` inland, `173` coastal/island.
  - **10m Wind Speed:** **369 stations** across 17 countries/territories — **Vietnam wind rests on only 7 ICAO airport stations** (North `2`, Central `2`, South `3`, all METAR airports, because Vietnam WMO SYNOP `wind_speed` stopped populating in GHCNh after `2026-03-31`). Because Vietnam wind has `< 15` usable stations, the **whole 0–30°N, 90–130°E box (`369` stations)** is the primary wind sample, with Vietnam (`7` airports) reported as a small airport-only subset.
- **Interpolation & Elevation Adjustment:** `0.5°` gridded fields are bilinearly interpolated to each station's exact `(lat, lon)`. For 2m temperature, the main result adjusts gridded model temperature from the bilinearly interpolated ERA5 model terrain elevation to the station's physical elevation at the standard lapse rate (`6.5 K/km`); raw unadjusted results are also reported.
- **Baselines Fitted Strictly on 2022–2024 (zero test leakage):**
  - `Station Clim (2022–24)`: per-station, per-month, per-valid-hour (`00Z`/`12Z`) mean observed value.
  - `Station-Cal GFS (2022–24)`: simple per-station bias subtraction `raw_gfs − mean_train_error(station, month)` over 2022–2024 training dates.
- **Statistical Testing & Pre-Registered Decision Rule:** Paired **day-level block bootstrap** (`2,000` replicates, resampling init days rather than correlated station-rows) for RMSE differences (`model − reference`) with 95% CIs. `GFS-ML` is described as **closer to station observations than raw GFS** **only where** the 95% CI upper bound is strictly `< 0` in **both** Vietnam AND the whole box. We **never** claim `GFS-ML` is "better" or "more accurate" than ECMWF IFS or ECMWF AIFS; all comparisons against IFS and AIFS are reported strictly via paired block-bootstrap 95% CIs in Section 8.4.
- **Critical Local-Time Caveat:** All 125 test dates are `00Z` init cycles at leads `+12h, +24h, +48h, +72h, +96h, +120h`, so test valid times fall exclusively at `00Z` and `12Z` (**`07:00` and `19:00` ICT** in Vietnam). **Daily maximum and minimum temperatures are not covered by the main 125-day test**, and around `06Z`/`18Z` (`13:00`/`01:00` ICT) the live `GFS-ML` correction is **switched off by design** (Section 8.5).

### 8.2 Main Station Results — 2m Temperature (Elevation-Adjusted, `125` Test Days)

| Model | Vietnam RMSE (`°C`, 32 st) | Vietnam Bias | Vietnam Δ vs Raw GFS (95% CI) | Box RMSE (`°C`, 406 st) | Box Bias | Box Δ vs Raw GFS (95% CI) | Box Δ vs Sta-Cal (95% CI) | Inland (`233` st) | Coastal/Isl (`173` st) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw NOAA GFS | `1.577` | `-0.451` | ref | `1.863` | `-0.418` | ref | `+0.385` `[+0.367,+0.402]` | `2.069` | `1.544` |
| Station Clim (2022–24) | `2.112` | `-0.209` | `+0.535` `[+0.377,+0.700]` | `2.075` | `+0.012` | `+0.211` `[+0.081,+0.350]` | `+0.596` `[+0.471,+0.730]` | `2.313` | `1.701` |
| **Station-Cal GFS (2022–24)** | **`1.311`** | `-0.212` | **`-0.266`** `[-0.290,-0.244]` | **`1.479`** | `-0.059` | **`-0.385`** `[-0.402,-0.367]` | ref | **`1.599`** | **`1.298`** |
| Grid Clim Bias | `1.390` | `+0.233` | `-0.187` `[-0.216,-0.157]` | `1.671` | `+0.403` | `-0.192` `[-0.210,-0.174]` | `+0.193` `[+0.177,+0.210]` | `1.808` | `1.466` |
| Grid LightGBM | `1.378` | `+0.212` | `-0.199` `[-0.231,-0.168]` | `1.630` | `+0.430` | `-0.234` `[-0.254,-0.211]` | `+0.151` `[+0.130,+0.176]` | `1.744` | `1.461` |
| **GFS-ML (Guarded CNN)** | **`1.346`** | `+0.296` | **`-0.231`** `[-0.264,-0.198]` | **`1.601`** | `+0.460` | **`-0.263`** `[-0.281,-0.244]` | **`+0.122`** `[+0.107,+0.139]` | `1.714` | `1.434` |
| ECMWF IFS | `1.450` | `-0.424` | `-0.127` `[-0.164,-0.091]` | `1.600` | `-0.393` | `-0.264` `[-0.281,-0.246]` | `+0.121` `[+0.106,+0.137]` | `1.741` | `1.387` |
| ECMWF AIFS | `1.201` | `+0.205` | `-0.376` `[-0.409,-0.343]` | `1.493` | `+0.506` | `-0.370` `[-0.388,-0.351]` | `+0.015` `[+0.002,+0.029]` | `1.584` | `1.361` |
| *ERA5 (Ref., not truth, not indep. of obs)* | *`1.133`* | *`+0.288`* | *`-0.444`* *`[-0.479,-0.412]`* | *`1.406`* | *`+0.533`* | *`-0.458`* *`[-0.476,-0.440]`* | *`-0.073`* *`[-0.089,-0.056]`* | *`1.483`* | *`1.294`* |

- **Raw unadjusted 2m Temp (no 6.5 K/km lapse adjustment):** Raw GFS `2.371 °C` (Box) / `2.022 °C` (Vietnam) → `GFS-ML` **`1.887 °C`** (Box, `-0.484 °C`) / **`1.624 °C`** (Vietnam, `-0.398 °C`), while `Station-Cal GFS` achieves `1.479 °C` / `1.311 °C`.
- **Hottest 5% Temperature Extremes (`≥ 30.2 °C` VN / `≥ 30.0 °C` Box):** `GFS-ML` reduces error relative to Raw GFS (`2.427` → `1.751 °C` in Vietnam, `-0.676 °C`, CI `[-0.774, -0.595]`; `2.658` → `1.825 °C` in Box, `-0.833 °C`). For reference, `Station-Cal GFS` is `1.963 °C`, `IFS` is `2.209 °C`, and `AIFS` is `1.454 °C` in Vietnam.
- **Pre-Registered Decision Rule (2m Temp):**
  - **vs Raw GFS:** **PASSED** — `GFS-ML` is **closer to station observations than raw GFS** at `00Z`/`12Z` in both Vietnam (`-0.231 °C`, 95% CI `[-0.264, -0.198]`) and the Whole Box (`-0.263 °C`, 95% CI `[-0.281, -0.244]`).
  - **vs Station-Calibrated GFS (simple per-station bias subtraction):** **NOT MET** — a simple per-station bias subtraction (`Station-Cal GFS`) beat `GFS-ML` at stations in both Vietnam (`+0.036 °C`, 95% CI `[+0.007, +0.065]`) and the Box (`+0.122 °C`, 95% CI `[+0.107, +0.139]`). **Why:** `GFS-ML` is trained against 0.5° ERA5 targets, and ERA5 itself carries a systematic warm target offset relative to elevation-adjusted surface stations (`+0.288 °C` in Vietnam / `+0.533 °C` across the box). `GFS-ML` reproduces ERA5's warm offset (`+0.296 °C` / `+0.460 °C`), whereas simple per-station bias subtraction removes each station's local offset directly (`-0.212 °C` / `-0.059 °C`).

### 8.3 Main Station Results — 10m Wind Speed (`125` Test Days)

| Model | Box RMSE (`m/s`, 369 st) | Box Bias | Box Corr | Box Δ vs Raw GFS (95% CI) | Box Δ vs Sta-Cal (95% CI) | Vietnam RMSE (`m/s`, 7 airports) | Vietnam Δ vs Raw GFS (95% CI) | Inland (`212` st) | Coastal/Isl (`157` st) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw NOAA GFS | `2.283` | `+1.097` | `0.553` | ref | `+0.862` `[+0.833,+0.888]` | `1.808` | ref | `1.833` | `2.764` |
| Station Clim (2022–24) | `1.379` | `-0.049` | `0.723` | `-0.905` `[-0.947,-0.857]` | `-0.043` `[-0.073,-0.012]` | `1.409` | `-0.400` `[-0.482,-0.318]` | `1.070` | `1.700` |
| **Station-Cal GFS (2022–24)** | **`1.421`** | `+0.052` | `0.741` | **`-0.862`** `[-0.888,-0.833]` | ref | **`1.369`** | **`-0.440`** `[-0.490,-0.388]` | **`1.129`** | **`1.731`** |
| Grid Clim Bias | `2.114` | `+0.961` | `0.572` | `-0.169` `[-0.185,-0.152]` | `+0.693` `[+0.661,+0.722]` | `1.710` | `-0.099` `[-0.117,-0.080]` | `1.643` | `2.605` |
| Grid LightGBM | `1.955` | `+0.938` | `0.595` | `-0.328` `[-0.360,-0.296]` | `+0.534` `[+0.496,+0.569]` | `1.704` | `-0.104` `[-0.137,-0.072]` | `1.540` | `2.393` |
| CNN (Unguarded) | `1.995` | `+0.987` | `0.600` | `-0.288` `[-0.316,-0.259]` | `+0.574` `[+0.537,+0.609]` | `1.667` | `-0.142` `[-0.175,-0.110]` | `1.570` | `2.443` |
| **GFS-ML (Guarded CNN)** | **`2.013`** | `+0.993` | `0.601` | **`-0.271`** `[-0.294,-0.246]` | **`+0.591`** `[+0.558,+0.624]` | **`1.674`** | **`-0.134`** `[-0.166,-0.104]` | `1.571` | `2.474` |
| ECMWF IFS | `2.034` | `+0.900` | `0.591` | `-0.249` `[-0.278,-0.220]` | `+0.613` `[+0.575,+0.651]` | `1.614` | `-0.194` `[-0.237,-0.152]` | `1.641` | `2.455` |
| ECMWF AIFS | `1.891` | `+0.708` | `0.610` | `-0.393` `[-0.428,-0.358]` | `+0.469` `[+0.428,+0.508]` | `1.486` | `-0.322` `[-0.364,-0.280]` | `1.500` | `2.304` |
| *ERA5 (Ref., not truth, not indep. of obs)* | *`1.997`* | *`+0.974`* | *`0.625`* | *`-0.286`* *`[-0.323,-0.251]`* | *`+0.575`* *`[+0.532,+0.617]`* | *`1.592`* | *`-0.217`* *`[-0.264,-0.171]`* | *`1.568`* | *`2.447`* |

- **Pre-Registered Decision Rule (10m Wind):**
  - **vs Raw GFS:** **PASSED** — `GFS-ML` is **closer to station observations than raw GFS** at `00Z`/`12Z` in both the Whole Box (`-0.271 m/s`, 95% CI `[-0.294, -0.246]`) and Vietnam (`-0.134 m/s`, 95% CI `[-0.166, -0.104]`, noting that Vietnam wind rests on only `7` ICAO airports).
  - **vs Station-Calibrated GFS (simple per-station bias subtraction):** **NOT MET** by a wide margin (`+0.591 m/s` Box, CI `[+0.558, +0.624]`; `+0.305 m/s` Vietnam, CI `[+0.239, +0.370]`). **Why:** Every `0.25°`/`0.5°` gridded product — including ERA5 (`+0.974 m/s`), IFS (`+0.900`), AIFS (`+0.708`), and Raw GFS (`+1.097`) — sits well above sheltered land/airport anemometers. Because `GFS-ML` targets ERA5, it stops at ERA5's target offset (`+0.993 m/s`), whereas simple per-station bias subtraction removes each station's local sheltering offset directly (`+0.052 m/s`).
- **Wind Extremes, Sample Size & Storm-Hazard Caution:**
  - **Vietnam sample limitation:** Vietnam wind verification rests on only **7 ICAO airports** (`5,204` test pairs), because Vietnam WMO SYNOP wind stopped populating in GHCNh after March 2026. On the windiest 5% of observations (`≥ 5.1 m/s`), `GFS-ML` has lower RMSE than Raw GFS across the box (`4.161` → `4.045 m/s`, `-0.117 m/s`), **but higher RMSE than Raw GFS on the 7 Vietnam airports** (`2.328` → `2.710 m/s`, `+0.382 m/s`, CI `[+0.247, +0.527]`, bias `-1.46` → `-2.07 m/s`) because moderate `5–12 m/s` winds sit below the `14–20 m/s` storm guard. Similarly, in Northern Vietnam (`2` airports: Noi Bai & Cat Bi), `GFS-ML` (`1.431 m/s`) has higher RMSE than Raw GFS (`1.321 m/s`).
  - **Do not use `GFS-ML` wind for storm hazard communication:** Station-like surface wind (sheltered land/airport anemometers) is **systematically lower than open-exposure wind** (exposed coastlines, open water, and storm-core gusts). Reducing RMSE against sheltered stations or smoothed `0.5°` ERA5 targets must **not** be mistaken for reliable storm-wind guidance; **`GFS-ML` wind must not be used for storm hazard communication.**

### 8.4 Paired Block-Bootstrap Comparisons: `GFS-ML` vs ECMWF IFS & ECMWF AIFS (`2,000` Replicates)

Every comparison below reports `RMSE(GFS-ML) − RMSE(Reference)` with a 95% paired day-level block-bootstrap confidence interval across the 125 test dates (`00Z`/`12Z` valid times only). Negative values indicate lower station RMSE for `GFS-ML`; positive values indicate lower station RMSE for the reference model.

| Variable & Domain | `n` (Stations / Pairs) | `GFS-ML` RMSE | `IFS` RMSE | `GFS-ML − IFS` (95% CI) | `AIFS` RMSE | `GFS-ML − AIFS` (95% CI) | What the CI Supports |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **T2m (elev-adj), Vietnam** (`°C`) | `32` / `20,148` | `1.346` | `1.450` | **`-0.104`** `[-0.140, -0.066]` | `1.201` | **`+0.145`** `[+0.124, +0.167]` | Lower RMSE than IFS on these 32 VN stations at `00Z`/`12Z`; AIFS is closer than `GFS-ML`. |
| **T2m (elev-adj), SE Asia Box** (`°C`) | `406` / `273,613` | `1.601` | `1.600` | `+0.001` `[-0.014, +0.016]` *(n.s.)* | `1.493` | **`+0.108`** `[+0.097, +0.118]` | Indistinguishable from IFS across the box (CI includes `0`); AIFS is closer than `GFS-ML`. |
| **10m Wind, SE Asia Box** (`m/s`) | `369` / `237,017` | `2.013` | `2.034` | `-0.021` `[-0.044, +0.001]` *(n.s.)* | `1.891` | **`+0.122`** `[+0.101, +0.146]` | Indistinguishable from IFS across the box (CI includes `0`); AIFS is closer than `GFS-ML`. |
| **10m Wind, Vietnam** (`m/s`) | `7` airports / `5,204` | `1.674` | `1.614` | **`+0.060`** `[+0.029, +0.088]` | `1.486` | **`+0.188`** `[+0.153, +0.222]` | Both IFS and AIFS have statistically lower RMSE than `GFS-ML` on the 7 Vietnam airports. |

**Strict interpretation:** These CIs do **not** support claiming that `GFS-ML` is better or more accurate than ECMWF IFS or ECMWF AIFS. Across the full 406-/369-station SE Asia box, `GFS-ML` is statistically indistinguishable from IFS on both elevation-adjusted T2m (`[-0.014, +0.016] °C`) and 10m wind (`[-0.044, +0.001] m/s`), has higher RMSE than IFS on Vietnam's 7 wind airports (`[+0.029, +0.088] m/s`), and has higher RMSE than AIFS in every variable and domain. *(Raw unadjusted 2m temperature without the `6.5 K/km` lapse correction is also logged in `station_evaluation.json` — `GFS-ML − IFS`: `-0.301 °C` `[-0.333, -0.270]` VN, `-0.239 °C` `[-0.263, -0.216]` Box; `GFS-ML − AIFS`: `+0.082 °C` `[+0.065, +0.100]` VN, `+0.111 °C` `[+0.097, +0.125]` Box — largely reflecting IFS's unadjusted terrain-height mismatch before lapse adjustment.)*

### 8.5 Operational-Like Check (`00Z`/`12Z` Cycles & Unseen `06Z`/`18Z` Diurnal Hours) — Switched Off Around `06Z`/`18Z` by Design
We evaluated archived pipeline outputs (`55` runs, `2026-11-01..2026-11-28`, `00Z` & `12Z` cycles, `00Z`/`12Z` valid hours) PLUS `112` real operational `06Z`/`18Z` GFS frames (`2026-11-12..2026-11-25`, valid `13:00`/`01:00` ICT):
- **Unseen `12Z` cycle & `36h` lead at `00Z`/`12Z` valid hours:** `GFS-ML` remained closer to station observations than Raw GFS — Temp Box `2.286` → **`1.803 °C`** (`-0.483 °C`, CI `[-0.533, -0.430]`), Vietnam `2.077` → **`1.421 °C`** (`-0.656 °C`); Wind Box `2.085` → **`1.904 m/s`** (`-0.180 m/s`), Vietnam `1.761` → `1.735 m/s`.
- **Unseen diurnal valid hours `06Z` (`13:00` ICT) & `18Z` (`01:00` ICT) — BEFORE FIX:** Because channel `sin_hour` was identically `0.0` during training, extrapolating to `sin_hour = ±1.0` caused **statistically significant degradation on Vietnam afternoon (`06Z`) wind** (`Raw GFS 1.581` → **`GFS-ML 1.716 m/s`**, **`+0.135 m/s`**, 95% CI `[+0.055, +0.214]`, bias `-0.438` → `-0.714 m/s`) and injected a `+0.93 °C` warm bias shift at `18Z` (`-0.319` → `+0.610 °C` across the box).
- **Safest Fix Implemented (`ml/features.py` + `ml/inference.py`) — Switched Off Around `06Z`/`18Z` by Design:** Added smooth 12-hour raised-cosine diurnal validity weighting `w_diurnal(h) = cos²(π·h/12)`:
  - `w = 1.0` strictly at validated `00Z`/`12Z` valid hours (`07:00`/`19:00` ICT — zero change on any validated test frame).
  - `w = 0.5` at intermediate 3-hourly playback steps (`03Z/09Z/15Z/21Z`) for smooth animations.
  - `w = 0.0` (**switched off by design**, returning unmodified raw GFS) around unvalidated `06Z`/`18Z` hours (`13:00`/`01:00` ICT) and outside leads `12–120h`.
  - **AFTER FIX:** `06Z` Vietnam wind regression eliminated (`diff = 0.000 m/s`, never worse than raw GFS); `18Z` overnight warm bias shift eliminated; live `gfs_ml` frames regenerated and labeled **"Corrected only where validated"** in both Layers and Model Lab (EN + VI).

### 8.6 Experimental Station-Trained LightGBM (Part C — 20% Spatial Holdout, Not Live)
To separate **"grid-target (ERA5) ceiling"** from **"ML capacity"**, we trained an experimental LightGBM directly on station residuals (`obs − interpolated_GFS`) on 80% of stations (`2022–2024` train, `2025-H1` val) and evaluated on the 125-day test period including **20% completely unseen spatial holdout stations** (`82` temp / `73` wind; **not** integrated into the live pipeline):

| Variable | Split | Raw GFS | Station-Cal GFS | Grid GFS-ML CNN | **Station LightGBM (Exp.)** | Sta-LGBM − Grid CNN (95% CI) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **2m Temp (`°C`)** | Seen stations (Box, `324`) | `1.900` | `1.493` | `1.622` | **`1.303`** | `-0.319` `[-0.342, -0.298]` |
| **2m Temp (`°C`)** | **Unseen spatial holdout (Box, `82`)** | `1.715` | `1.423` | `1.518` | **`1.432`** | **`-0.086`** `[-0.100, -0.072]` |
| **2m Temp (`°C`)** | **Unseen spatial holdout (Vietnam, `7`)** | `1.482` | `1.325` | `1.427` | **`1.271`** | **`-0.156`** `[-0.190, -0.120]` |
| **10m Wind (`m/s`)** | Seen stations (Box, `296`) | `2.233` | `1.373` | `1.951` | **`1.093`** | `-0.858` `[-0.896, -0.820]` |
| **10m Wind (`m/s`)** | **Unseen spatial holdout (Box, `73`)** | `2.474` | `1.601` | `2.241` | **`1.822`** | **`-0.419`** `[-0.467, -0.370]` |
| **10m Wind (`m/s`)** | **Unseen spatial holdout (Vietnam, `1`)** | `2.054` | `1.152` | `1.277` | `1.353` | `+0.075` `[+0.023, +0.127]` |

**Takeaway:** Training directly against stations eliminates the ERA5-vs-station target offsets and lowers station RMSE even on unseen holdout stations (`1.432 °C` Box / `1.271 °C` Vietnam on unseen temp stations). However, point-level wind at an individual unseen airport (`n=1` in Vietnam) remains sensitive to local exposure, and station-like wind remains systematically lower than open-exposure wind so station-trained wind must likewise not be used for storm hazard communication.

---

## 9. Milestone 7 — Pre-Registered Decision Rules (Station-Trained Multi-Cycle Bias Corrector)

> **Pre-registration notice:** Committed prior to downloading or inspecting any Milestone 7 test-period multi-cycle results. All hyperparameters, optional-variable ablations, and feature selections are fixed strictly on `2022–2024` train and `2025-H1` validation splits (5-day leakage gaps); the `125`-date test period (`2025-07-01` – `2026-11-09`, all four GFS cycles `00/06/12/18Z`) is evaluated once without tuning.

### 9.1 Evaluation Scenarios & Blocked Spatial Holdout
- **S1 (Known stations, future time):** All training stations evaluated over the untouched `125`-date test period (all four cycles). Reference baseline: per-station `(station, month, local_solar_hour_bucket)` bias fitted strictly on `2022–2024`.
- **S2 (Unseen stations, future time — PRIMARY integration scenario):** Blocked `K = 5` geographic K-means spatial CV over stations. For each held-out block, training uses only stations outside the held-out block **and** outside a **`100 km` geodesic exclusion buffer** around every held-out station. Predictions on each held-out block over the `125` test dates are pooled across all 5 folds.
- **Baselines evaluated on common samples:** Raw GFS (elevation-adjusted at `6.5 K/km` for T2m), shipped `GFS-ML v1` (ERA5-trained CNN with diurnal `06Z`/`18Z` switch-off, storm guard, and feathering), **IDW spatial-transfer baseline** (inverse-distance-weighted bias of the `5` nearest training stations outside the 100 km buffer, per month and local solar hour bucket), ECMWF IFS & AIFS (where `00Z` cycle exists), and ERA5 (as reanalysis reference only — never truth).

### 9.2 Confidence Intervals & Dual Bootstrap
- For every paired RMSE difference `ΔRMSE = RMSE(M7) − RMSE(Reference)` (negative = closer to station observations for M7), we compute:
  1. **Paired day-level block bootstrap** (`2,000` replicates resampling forecast days), and
  2. **Paired spatial-block bootstrap** (`2,000` replicates resampling the `K = 5` geographic blocks) as a spatial-correlation sensitivity check.
- **Decision CI:** Always use the **wider** 95% confidence interval of `(day_bootstrap, spatial_block_bootstrap)` for every gate decision.

### 9.3 Strict Integration Gate (Applied Independently Per Variable: `t2m`, `wind`)
A candidate M7 model counts as **closer to station observations than baseline X** only if the wider 95% CI of `RMSE(M7) − RMSE(X)` lies **strictly below zero (`ci95High < 0`)** in **S2** both:
1. Pooled over the **whole Southeast Asia box** (`0–30°N, 90–130°E`), **AND**
2. Inside the **Vietnam subset** (`32` T2m stations / `7` wind airports).

To earn **`INTEGRATE`** (`gfs_ml2`) for a variable, the M7 model must pass **ALL** of the following:
- **Beat all three required baselines in S2 (Box AND Vietnam):**
  - `X₁ = Raw GFS` (elevation-adjusted for T2m)
  - `X₂ = GFS-ML v1` (shipped ERA5-trained CNN)
  - `X₃ = IDW 5-nearest spatial-transfer baseline`
- **Veto Condition 1 — No diurnal degradation vs Raw GFS:** Must **not** be statistically worse than Raw GFS (`ci95Low > 0` fails veto) in **any** of the four local-solar-hour buckets (`00–06`, `06–12`, `12–18`, `18–24` LST) — in S2 Box or Vietnam.
- **Veto Condition 2 — Afternoon heat & extremes:** Must **not** be statistically worse than Raw GFS during **afternoon heat (`12–16` local solar time)** or on the **hottest 5% of observed temperatures** (`t2m`).
- **Veto Condition 3 — Strongest winds (`wind` only):** Must **not** worsen the **strongest 5% of observed winds** vs Raw GFS.

If a variable fails any gate or veto criterion, it is **not** integrated into `gfs_ml2` (and keeps unmodified GFS if the other variable integrates); all outcomes are reported honestly regardless of result. Even if wind passes, station-trained wind remains labeled **"station-like (sheltered) wind, not for storm hazard communication"**.

---

## 10. What Remains Unproven & Next Steps

1. **Daily max/min temperature (`06Z`/`18Z` switched off by design):** Because `GFS-ML` was trained only on `00Z`/`12Z` valid times (`07:00`/`19:00` ICT) and is switched off around `06Z`/`18Z` (`13:00`/`01:00` ICT) by design, diurnal extremes remain uncorrected. Training on 6-hourly cycles/valid times (`00Z/06Z/12Z/18Z`) is the clear next upgrade.
2. **Vietnam surface wind network (`7` airports only) & storm-hazard boundary:** Vietnam wind verification rests on only `7` ICAO airports (WMO SYNOP wind paused after March 2026), `GFS-ML` increases error on moderate-strong `≥ 5.1 m/s` winds at those 7 airports, and station-like wind is systematically lower than open-exposure wind — so `GFS-ML` wind must **not** be used for storm hazard communication.
3. **ERA5 non-independence & GFS v17:** ERA5 assimilates surface observations (so it is not an independent reference) and smooths intense vortices; retraining will be required after NOAA deploys GFS v17.
4. **Per-station bias vs grid targets:** At known weather stations, a simple per-station bias subtraction (`Station-Cal GFS`) beat `GFS-ML` because ERA5 grid targets carry systematic offsets relative to point sensors. Combining grid forecasts with direct station calibration (such as Part C for temperature) is required to beat station-bias baselines.
