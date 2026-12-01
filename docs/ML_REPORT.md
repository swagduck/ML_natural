# Southeast Asia GFS-ML Bias-Correction Report

This report documents the dataset, split methodology, baselines, model architectures, untouched test-set evaluation (with 95% block-bootstrap confidence intervals), high-wind storm guard tuning, rolling drift monitoring, and honest limitations for the **GFS-ML (SE Asia)** bias-correction model packaged in [ml/models/](../ml/models/README.md).

> **Framing Note:** Every metric in this report evaluates **closeness to Copernicus ERA5 reanalysis**, which is a gridded assimilation product — not ground weather station observations. Lower RMSE vs ERA5 means closer agreement with ERA5 and is **never** presented as proof of greater accuracy against reality or against ECMWF IFS/AIFS on independent station observations.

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

This case illustrates both why the storm guard is essential (preventing the ML model from erasing a `52.9 m/s` typhoon core down to `24.7 m/s`) **and** why ERA5 penalizes sharp storm cores in RMSE when GFS has any storm-track phase offset.

---

## 7. Operational Drift Monitor & Upstream GFS Upgrades

- **Upstream GFS changes during/after training (verified against NWS notices):**
  - `2022-11-29` (`NWS SCN 22-104 Updated`): GFS `v16.2.2 → v16.3.0`.
  - `2024-07-02` (`NWS SCN 24-65`): GFS `v16.3.16` minor update.
  - **GFS v17 (coupled C1152):** Planned, date unconfirmed (`NWS PNS 26-29 Updated` on `2026-10-28` shifted target to late 2027; no formal SCN yet).
- **Live Drift Monitor (`pipeline/verify.py` + Model Lab):** Computes rolling **14-day** and **30-day** RMSE ratios (`gfs_ml / raw_gfs`) against ERA5 over SE Asia (`5–25°N, 100–115°E`) at `+24h` and `+72h`. Flags a **Drift Warning** badge whenever any rolling ratio exceeds its test-period reference ratio by `> +0.10` (or `>= 1.0`). Monitoring is informational only — `GFS-ML` is never auto-disabled silently.

---

## 8. What Is NOT Proven & Next Steps

1. **Not proven against weather stations:** Being closer to ERA5 than Raw GFS (or closer to ERA5 than IFS on T2m) does **not** prove superior accuracy against surface stations, especially over complex Vietnamese/Indochinese terrain or coastal stations.
2. **Not proven for tropical cyclone intensity:** ERA5 smooths intense vortices, so ERA5-trained correctors should never be interpreted as improving typhoon intensity forecasts.
3. **Not proven under GFS v17:** Retraining will be required once NOAA implements GFS v17 and accumulates sufficient matched history.
4. **Next steps:** Add SYNOP/ISD ground station validation, explore extreme-weighted or quantile-preserving wind losses, and retrain after GFS v17 operational deployment.
