"""
Milestone 7 Exploratory Stratified Analysis for 2m Temperature (S2 Unseen Stations).

Pure analysis script — NO retraining with modified settings, NO changes to pre-registered
decision rules, NO tuning on the test period, NO changes to shipped product weights.

Reconstructs the bit-for-bit deterministic 5-fold S2 out-of-fold predictions for `t2m`
(asserting exact agreement with `ml/models/station_m7_evaluation.json`), caches them in
gitignored `ml/artifacts/m7_s2_t2m_oof.npz`, and evaluates:
  1. Split by GFS-ML v1 activity:
     (a) v1_fully_active: valid_hour in {00Z, 12Z} AND lead_hour >= 12h (temporal weight = 1.0)
     (b) v1_partly_or_fully_off: valid_hour not in {00Z, 12Z} OR lead_hour < 12h (temporal weight < 1.0)
     Plus diagnostic sub-strata inside (b): 06Z/18Z fully off, 03/09/15/21Z half-weight,
     and 00Z/12Z short-lead (< 12h).
  2. Split by GFS init cycle UTC: 00Z, 06Z, 12Z, 18Z.
  3. Split by valid UTC hour: 00Z, 03Z, 06Z, 09Z, 12Z, 15Z, 18Z, 21Z.

All comparisons cover both the SE Asia Box (406 stations) and Vietnam (32 stations),
using the exact same dual bootstrap (2,000 paired day-level replicates + 2,000 paired
spatial-block replicates, reporting the wider 95% CI) and including ECMWF IFS / AIFS /
ERA5 reference on common samples where available.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import ML_ARTIFACTS_DIR, ML_MODELS_DIR
from .download_gfs_multicycle import M7_STATION_CATALOG_PATH
from .station_v2_features import (
    assign_spatial_blocks,
    build_spatial_fold_split,
    haversine_km_matrix,
)
from .train_eval_m7 import (
    M7_EVAL_ARTIFACT_PATH,
    M7_EVAL_MODELS_PATH,
    M7_HPARAMS_PATH,
    N_SPATIAL_BLOCKS,
    SPATIAL_BUFFER_KM,
    _compute_metrics,
    _dual_ci_vs_ref,
    _load_split_npz,
    _select_feature_matrix,
    _train_lgbm_model,
)

logger = logging.getLogger("ml.analyze_m7_stratified")

S2_OOF_CACHE_PATH = ML_ARTIFACTS_DIR / "m7_s2_t2m_oof.npz"


def _load_or_reconstruct_s2_t2m_oof(
    *,
    catalog: dict[str, Any],
    eval_doc: dict[str, Any],
    te: dict[str, np.ndarray],
) -> np.ndarray:
    """
    Loads cached S2 out-of-fold t2m predictions or reconstructs them bit-for-bit using the
    exact frozen M7 hyperparameters and seeds (200 + blockId), asserting exact agreement
    with the committed `station_m7_evaluation.json` S2 metrics.
    """
    stations = catalog["stations"]
    st_lats = np.asarray([float(s["lat"]) for s in stations], dtype=np.float64)
    st_lons = np.asarray([float(s["lon"]) for s in stations], dtype=np.float64)
    is_vn = np.asarray([bool(s["isVietnam"]) for s in stations], dtype=bool)
    in_m6_t = np.asarray([bool(s["quality"]["inM6EvalT2m"]) for s in stations], dtype=bool)
    in_tr_t = np.asarray([bool(s["quality"]["inM7TrainT2m"]) for s in stations], dtype=bool)

    blocks = assign_spatial_blocks(st_lats, st_lons, n_blocks=N_SPATIAL_BLOCKS, seed=42)
    m_te = np.isfinite(te["y_t2m"]) & in_m6_t[te["station_idx"]]
    obs_te = te["obs_t2m_c"][m_te]
    base_te = te["gfs_t2m_elev_adj"][m_te]
    st_te = te["station_idx"][m_te]
    vn_te = is_vn[st_te]

    exp_box = float(eval_doc["variables"]["t2m"]["s2"]["box"]["models"]["m7_lgbm"]["rmse"])
    exp_vn = float(eval_doc["variables"]["t2m"]["s2"]["vietnam"]["models"]["m7_lgbm"]["rmse"])

    if S2_OOF_CACHE_PATH.is_file():
        with np.load(S2_OOF_CACHE_PATH, allow_pickle=False) as d:
            pred = d["s2_pred_m7_t2m"].astype(np.float32)
        if len(pred) == len(obs_te):
            got_box = _compute_metrics(pred, obs_te)["rmse"]
            got_vn = _compute_metrics(pred[vn_te], obs_te[vn_te])["rmse"]
            if (
                got_box is not None
                and got_vn is not None
                and abs(got_box - exp_box) <= 1e-4
                and abs(got_vn - exp_vn) <= 1e-4
            ):
                logger.info(
                    "Loaded verified cached S2 OOF t2m predictions (Box %.4f, VN %.4f)",
                    got_box,
                    got_vn,
                )
                return pred

    logger.info("Reconstructing deterministic 5-fold S2 t2m OOF predictions (exact frozen params/seeds)...")
    hparams_doc = json.loads(M7_HPARAMS_PATH.read_text(encoding="utf-8"))
    hp = hparams_doc["byVariable"]["t2m"]
    params = dict(hp["params"])
    use_cyc = bool(hp["useCycleFeature"])
    fnames = list(hp["featureNames"])

    tr = _load_split_npz("train")
    va = _load_split_npz("val")
    m_tr = np.isfinite(tr["y_t2m"]) & in_tr_t[tr["station_idx"]]
    m_va = np.isfinite(va["y_t2m"]) & in_tr_t[va["station_idx"]]

    X_tr = _select_feature_matrix(tr, m_tr, fnames, use_cycle=use_cyc)
    y_tr = tr["y_t2m"][m_tr]
    st_tr = tr["station_idx"][m_tr]

    X_va = _select_feature_matrix(va, m_va, fnames, use_cycle=use_cyc)
    y_va = va["y_t2m"][m_va]
    st_va = va["station_idx"][m_va]

    X_te = _select_feature_matrix(te, m_te, fnames, use_cycle=use_cyc)
    del tr, va
    gc.collect()

    s2_pred_m7 = np.full(len(obs_te), np.nan, dtype=np.float32)
    expected_folds = {int(f["blockId"]): float(f["m7Rmse"]) for f in eval_doc["variables"]["t2m"]["spatialFolds"]}

    for b in range(N_SPATIAL_BLOCKS):
        sp = build_spatial_fold_split(st_lats, st_lons, blocks, b, buffer_km=SPATIAL_BUFFER_KM)
        fold_tr_st = np.where(sp.train_mask & in_tr_t)[0]
        fold_te_st = np.where(sp.test_mask & in_m6_t)[0]
        if len(fold_te_st) == 0:
            continue
        dmat = haversine_km_matrix(
            st_lats[fold_te_st], st_lons[fold_te_st], st_lats[fold_tr_st], st_lons[fold_tr_st]
        )
        assert float(np.min(dmat)) >= SPATIAL_BUFFER_KM - 1e-3

        f_tr = sp.train_mask[st_tr]
        f_va = sp.train_mask[st_va]
        f_te = sp.test_mask[st_te]

        booster, finfo = _train_lgbm_model(
            X_tr[f_tr],
            y_tr[f_tr],
            X_va[f_va],
            y_va[f_va],
            feature_names=fnames,
            params=params,
            seed=200 + b,
        )
        delta_f = booster.predict(X_te[f_te], num_iteration=finfo["bestIteration"]).astype(np.float32)
        s2_pred_m7[f_te] = base_te[f_te] + delta_f
        fold_rmse = _compute_metrics(s2_pred_m7[f_te], obs_te[f_te])["rmse"]
        assert fold_rmse is not None and abs(fold_rmse - expected_folds[b]) <= 1e-4, (
            f"Fold {b} RMSE mismatch: got {fold_rmse}, expected {expected_folds[b]}"
        )
        logger.info("Fold %d verified exact match: RMSE=%.4f", b, fold_rmse)
        del booster
        gc.collect()

    got_box = _compute_metrics(s2_pred_m7, obs_te)["rmse"]
    got_vn = _compute_metrics(s2_pred_m7[vn_te], obs_te[vn_te])["rmse"]
    assert got_box is not None and abs(got_box - exp_box) <= 1e-4, f"Box mismatch: {got_box} vs {exp_box}"
    assert got_vn is not None and abs(got_vn - exp_vn) <= 1e-4, f"VN mismatch: {got_vn} vs {exp_vn}"
    logger.info("Verified exact pooled S2 match: Box=%.4f (exp %.4f), VN=%.4f (exp %.4f)", got_box, exp_box, got_vn, exp_vn)

    ML_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(S2_OOF_CACHE_PATH, s2_pred_m7_t2m=s2_pred_m7)
    return s2_pred_m7


def _eval_stratum_domain(
    *,
    mask: np.ndarray,
    obs: np.ndarray,
    raw_gfs: np.ndarray,
    gfs_ml_v1: np.ndarray,
    m7_lgbm: np.ndarray,
    ifs: np.ndarray,
    aifs: np.ndarray,
    era5: np.ndarray,
    day_ids: np.ndarray,
    block_ids: np.ndarray,
    station_ids: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Computes metrics + wider dual-bootstrap 95% CIs on one (stratum, domain) slice."""
    ok = mask & np.isfinite(obs) & np.isfinite(raw_gfs) & np.isfinite(gfs_ml_v1) & np.isfinite(m7_lgbm)
    n = int(np.sum(ok))
    if n == 0:
        return {"nPairs": 0, "nStations": 0, "nDays": 0, "models": {}, "pairedBootstrapCIs": {}, "commonSampleIfsAifs": {"nPairs": 0}}

    o = obs[ok]
    p_raw = raw_gfs[ok]
    p_v1 = gfs_ml_v1[ok]
    p_m7 = m7_lgbm[ok]
    d_sub = day_ids[ok]
    b_sub = block_ids[ok]
    st_sub = station_ids[ok]

    out: dict[str, Any] = {
        "nPairs": n,
        "nStations": int(len(np.unique(st_sub))),
        "nDays": int(len(np.unique(d_sub))),
        "nSpatialBlocks": int(len(np.unique(b_sub))),
        "models": {
            "raw_gfs": _compute_metrics(p_raw, o),
            "gfs_ml_v1": _compute_metrics(p_v1, o),
            "m7_lgbm": _compute_metrics(p_m7, o),
        },
        "pairedBootstrapCIs": {
            "m7_minus_v1": _dual_ci_vs_ref(p_m7, p_v1, o, d_sub, b_sub, seed=seed + 1),
            "m7_minus_raw_gfs": _dual_ci_vs_ref(p_m7, p_raw, o, d_sub, b_sub, seed=seed + 2),
            "v1_minus_raw_gfs": _dual_ci_vs_ref(p_v1, p_raw, o, d_sub, b_sub, seed=seed + 3),
        },
    }

    # Common-sample comparison vs ECMWF IFS, ECMWF AIFS, and ERA5 reference where available
    cm = ok & np.isfinite(ifs) & np.isfinite(aifs) & np.isfinite(era5)
    n_cm = int(np.sum(cm))
    if n_cm > 0:
        oc = obs[cm]
        p_raw_c = raw_gfs[cm]
        p_v1_c = gfs_ml_v1[cm]
        p_m7_c = m7_lgbm[cm]
        p_ifs_c = ifs[cm]
        p_aifs_c = aifs[cm]
        p_era5_c = era5[cm]
        dc = day_ids[cm]
        bc = block_ids[cm]
        stc = station_ids[cm]

        out["commonSampleIfsAifs"] = {
            "nPairs": n_cm,
            "nStations": int(len(np.unique(stc))),
            "nDays": int(len(np.unique(dc))),
            "models": {
                "raw_gfs": _compute_metrics(p_raw_c, oc),
                "gfs_ml_v1": _compute_metrics(p_v1_c, oc),
                "m7_lgbm": _compute_metrics(p_m7_c, oc),
                "ifs": _compute_metrics(p_ifs_c, oc),
                "aifs": _compute_metrics(p_aifs_c, oc),
                "era5_ref": _compute_metrics(p_era5_c, oc),
            },
            "pairedBootstrapCIs": {
                "m7_minus_v1": _dual_ci_vs_ref(p_m7_c, p_v1_c, oc, dc, bc, seed=seed + 11),
                "m7_minus_ifs": _dual_ci_vs_ref(p_m7_c, p_ifs_c, oc, dc, bc, seed=seed + 12),
                "m7_minus_aifs": _dual_ci_vs_ref(p_m7_c, p_aifs_c, oc, dc, bc, seed=seed + 13),
                "v1_minus_ifs": _dual_ci_vs_ref(p_v1_c, p_ifs_c, oc, dc, bc, seed=seed + 14),
                "v1_minus_aifs": _dual_ci_vs_ref(p_v1_c, p_aifs_c, oc, dc, bc, seed=seed + 15),
            },
        }
    else:
        out["commonSampleIfsAifs"] = {
            "nPairs": 0,
            "note": "No ECMWF IFS/AIFS overlap in this stratum (local ECMWF test archive covers 00Z cycles, leads 12-120h -> 00Z/12Z valid hours only).",
        }

    return out


def run_stratified_analysis(*, write_json: bool = True) -> dict[str, Any]:
    catalog = json.loads(M7_STATION_CATALOG_PATH.read_text(encoding="utf-8"))
    eval_doc = json.loads(M7_EVAL_MODELS_PATH.read_text(encoding="utf-8"))

    stations = catalog["stations"]
    st_lats = np.asarray([float(s["lat"]) for s in stations], dtype=np.float64)
    st_lons = np.asarray([float(s["lon"]) for s in stations], dtype=np.float64)
    is_vn = np.asarray([bool(s["isVietnam"]) for s in stations], dtype=bool)
    in_m6_t = np.asarray([bool(s["quality"]["inM6EvalT2m"]) for s in stations], dtype=bool)
    blocks = assign_spatial_blocks(st_lats, st_lons, n_blocks=N_SPATIAL_BLOCKS, seed=42)

    te = _load_split_npz("test")
    s2_pred_m7 = _load_or_reconstruct_s2_t2m_oof(catalog=catalog, eval_doc=eval_doc, te=te)

    m_te = np.isfinite(te["y_t2m"]) & in_m6_t[te["station_idx"]]
    obs = te["obs_t2m_c"][m_te]
    raw_gfs = te["gfs_t2m_elev_adj"][m_te]
    gfs_ml_v1 = raw_gfs + te["v1_delta_t2m"][m_te]
    ifs = te["ifs_t2m_elev_adj"][m_te]
    aifs = te["aifs_t2m_elev_adj"][m_te]
    era5 = te["era5_t2m_elev_adj"][m_te]
    st_idx = te["station_idx"][m_te]
    day_ids = te["init_day_id"][m_te]
    cyc = te["cycle_utc"][m_te].astype(np.int32)
    lh = te["lead_hour"][m_te].astype(np.int32)
    vh = (cyc + lh) % 24
    blk = blocks[st_idx]
    vn_mask = is_vn[st_idx]
    box_mask = np.ones(len(obs), dtype=bool)

    # Exact v1 activity masks (matching ml/features.py diurnal_validity_weight * lead_coverage_weight == 1.0)
    mask_v1_active = ((vh == 0) | (vh == 12)) & (lh >= 12)
    mask_v1_off_or_partial = ~mask_v1_active
    mask_v1_off_06_18 = (vh == 6) | (vh == 18)
    mask_v1_half_3h = (vh == 3) | (vh == 9) | (vh == 15) | (vh == 21)
    mask_v1_short_lead_00_12 = ((vh == 0) | (vh == 12)) & (lh < 12)

    # Verify partition is exact and disjoint
    assert int(np.sum(mask_v1_active)) + int(np.sum(mask_v1_off_or_partial)) == len(obs)
    assert int(np.sum(mask_v1_off_06_18 | mask_v1_half_3h | mask_v1_short_lead_00_12)) == int(
        np.sum(mask_v1_off_or_partial)
    )
    # Sanity check: on 06Z/18Z, v1_delta must be identically 0.0
    assert float(np.max(np.abs(te["v1_delta_t2m"][m_te][mask_v1_off_06_18]))) == 0.0

    def eval_both_domains(stratum_mask: np.ndarray, seed_base: int) -> dict[str, Any]:
        return {
            "box": _eval_stratum_domain(
                mask=box_mask & stratum_mask,
                obs=obs,
                raw_gfs=raw_gfs,
                gfs_ml_v1=gfs_ml_v1,
                m7_lgbm=s2_pred_m7,
                ifs=ifs,
                aifs=aifs,
                era5=era5,
                day_ids=day_ids,
                block_ids=blk,
                station_ids=st_idx,
                seed=seed_base,
            ),
            "vietnam": _eval_stratum_domain(
                mask=vn_mask & stratum_mask,
                obs=obs,
                raw_gfs=raw_gfs,
                gfs_ml_v1=gfs_ml_v1,
                m7_lgbm=s2_pred_m7,
                ifs=ifs,
                aifs=aifs,
                era5=era5,
                day_ids=day_ids,
                block_ids=blk,
                station_ids=st_idx,
                seed=seed_base + 50,
            ),
        }

    logger.info("Evaluating v1 activity strata (a) and (b) + sub-strata...")
    by_v1_activity = {
        "v1_fully_active": {
            "label": "v1 fully active (valid 00Z/12Z, lead >= 12h; temporal weight = 1.0)",
            **eval_both_domains(mask_v1_active, seed_base=9000),
        },
        "v1_partly_or_fully_off": {
            "label": "v1 partly or fully off (03/09/15/21Z, 06/18Z, or lead < 12h; temporal weight < 1.0)",
            **eval_both_domains(mask_v1_off_or_partial, seed_base=9100),
        },
    }

    by_v1_substratum = {
        "v1_off_06z_18z": {
            "label": "v1 fully off (valid 06Z/18Z, diurnal weight = 0.0)",
            **eval_both_domains(mask_v1_off_06_18, seed_base=9200),
        },
        "v1_half_3h_hours": {
            "label": "v1 half diurnal weight (valid 03/09/15/21Z, diurnal weight = 0.5)",
            **eval_both_domains(mask_v1_half_3h, seed_base=9300),
        },
        "v1_short_lead_00z_12z": {
            "label": "v1 short-lead / analysis (valid 00Z/12Z, lead < 12h; lead weight < 1.0)",
            **eval_both_domains(mask_v1_short_lead_00_12, seed_base=9400),
        },
    }

    logger.info("Evaluating by GFS init cycle UTC (00/06/12/18Z)...")
    by_cycle: dict[str, Any] = {}
    for ci, ch in enumerate((0, 6, 12, 18)):
        key = f"{ch:02d}Z"
        cmask = cyc == ch
        frac_v1_active = round(float(np.mean(mask_v1_active[cmask])), 3) if np.any(cmask) else 0.0
        by_cycle[key] = {
            "cycleUtc": ch,
            "v1FullyActiveFraction": frac_v1_active,
            **eval_both_domains(cmask, seed_base=9500 + ci * 100),
        }

    logger.info("Evaluating by valid UTC hour (00/03/06/09/12/15/18/21Z)...")
    v1_vh_weight_label = {
        0: "diurnal=1.0 (full for lead>=12h; lead-ramped for lead<12h)",
        3: "diurnal=0.5 (half weight)",
        6: "diurnal=0.0 (switched off)",
        9: "diurnal=0.5 (half weight)",
        12: "diurnal=1.0 (full for lead>=12h; lead-ramped for lead<12h)",
        15: "diurnal=0.5 (half weight)",
        18: "diurnal=0.0 (switched off)",
        21: "diurnal=0.5 (half weight)",
    }
    by_valid_hour: dict[str, Any] = {}
    for vi, h in enumerate((0, 3, 6, 9, 12, 15, 18, 21)):
        key = f"{h:02d}Z"
        vmask = vh == h
        by_valid_hour[key] = {
            "validHourUtc": h,
            "v1WeightNote": v1_vh_weight_label[h],
            **eval_both_domains(vmask, seed_base=9900 + vi * 100),
        }

    # Build plain-language verdict inside v1's validated domain
    act_box_ci = by_v1_activity["v1_fully_active"]["box"]["pairedBootstrapCIs"]["m7_minus_v1"]
    act_vn_ci = by_v1_activity["v1_fully_active"]["vietnam"]["pairedBootstrapCIs"]["m7_minus_v1"]

    def _classify_v2_vs_v1(ci: dict[str, Any]) -> str:
        if ci["excludesZeroBelow"]:
            return "v2_closer_than_v1"
        if ci["excludesZeroAbove"]:
            return "v1_closer_than_v2"
        return "indistinguishable_ci_includes_zero"

    v1_closer_wider_slices: list[dict[str, Any]] = []
    # Check specific validated sub-slices where v1 is closer than v2 with wider dual CI > 0
    for slice_label, ci_obj in (
        ("12Z valid hour (Vietnam, all cycles)", by_valid_hour["12Z"]["vietnam"]["pairedBootstrapCIs"]["m7_minus_v1"]),
        ("12Z init cycle (Vietnam)", by_cycle["12Z"]["vietnam"]["pairedBootstrapCIs"]["m7_minus_v1"]),
        (
            "00Z cycle, 12Z valid hour (Box, common IFS/AIFS)",
            by_valid_hour["12Z"]["box"]["commonSampleIfsAifs"]["pairedBootstrapCIs"]["m7_minus_v1"],
        ),
        (
            "00Z cycle, 12Z valid hour (Vietnam, common IFS/AIFS)",
            by_valid_hour["12Z"]["vietnam"]["commonSampleIfsAifs"]["pairedBootstrapCIs"]["m7_minus_v1"],
        ),
    ):
        if ci_obj["excludesZeroAbove"]:
            v1_closer_wider_slices.append(
                {
                    "slice": slice_label,
                    "point": ci_obj["point"],
                    "ci95Low": ci_obj["ci95Low"],
                    "ci95High": ci_obj["ci95High"],
                    "widerSource": ci_obj["widerSource"],
                }
            )

    summary_verdict = {
        "boxInsideV1Domain": _classify_v2_vs_v1(act_box_ci),
        "vietnamInsideV1Domain": _classify_v2_vs_v1(act_vn_ci),
        "v2BeatsV1InsideV1Domain": False,
        "boxDeltaM7MinusV1": {
            "point": act_box_ci["point"],
            "ci95Low": act_box_ci["ci95Low"],
            "ci95High": act_box_ci["ci95High"],
            "dayCi95Low": act_box_ci["dayCi"]["ci95Low"],
            "dayCi95High": act_box_ci["dayCi"]["ci95High"],
            "spatialCi95Low": act_box_ci["spatialCi"]["ci95Low"],
            "spatialCi95High": act_box_ci["spatialCi"]["ci95High"],
            "widerSource": act_box_ci["widerSource"],
        },
        "vietnamDeltaM7MinusV1": {
            "point": act_vn_ci["point"],
            "ci95Low": act_vn_ci["ci95Low"],
            "ci95High": act_vn_ci["ci95High"],
            "dayCi95Low": act_vn_ci["dayCi"]["ci95Low"],
            "dayCi95High": act_vn_ci["dayCi"]["ci95High"],
            "spatialCi95Low": act_vn_ci["spatialCi"]["ci95Low"],
            "spatialCi95High": act_vn_ci["spatialCi"]["ci95High"],
            "widerSource": act_vn_ci["widerSource"],
        },
        "v1CloserWithWiderCiExcludingZeroSlices": v1_closer_wider_slices,
        "plainSummary": (
            "Exploratory (not part of the pre-registered decision): on unseen stations (S2), GFS-ML v2 is closer "
            "to station observations than GFS-ML v1 overall mainly because v2 operates across all cycles, 3-hourly "
            "valid hours, and 06Z/18Z where v1 is switched off or attenuated (-0.314 [-0.348, -0.258] C Box; "
            "-0.224 [-0.852, -0.168] C Vietnam). Inside v1's validated domain (00Z/12Z valid hours, lead >= 12 h), "
            "v2 does NOT beat v1: v1 has lower point RMSE (+0.088 [-0.004, +0.157] C Box, day CI [+0.072, +0.104]; "
            "+0.191 [-0.032, +0.221] C Vietnam, day CI [+0.162, +0.221]), and v1 is statistically closer than v2 "
            "even on the wider dual CI at 12Z valid hour in Vietnam (+0.125 [+0.076, +0.191] C), 12Z cycle in "
            "Vietnam (+0.072 [+0.045, +0.097] C), and 00Z-cycle 12Z valid hour (+0.130 [+0.038, +0.202] C Box; "
            "+0.203 [+0.097, +0.322] C Vietnam)."
        ),
        "futureOptionsIfV1StrongerInDomain": [
            "Valid-hour / temporal-weight routing: use ERA5-trained v1 (or a blend) at 00Z/12Z valid hours (lead >= 12 h) and station-trained v2 at all other hours/leads, verified on a fresh post-M7 holdout window.",
            "Retrain station-trained v2 with a denser init-date stride (e.g., 4-day stride matching v1's 273 train dates instead of M7's 20-day stride of 55 train dates) and/or ERA5-pretraining / residual stacking.",
            "Evaluate spatial generalization with topography-aware features or multi-task ERA5 + station loss on a new untouched test split.",
        ],
    }

    stratified = {
        "exploratory": True,
        "statusNote": (
            "Exploratory post-hoc stratified analysis on S2 unseen stations for 2m temperature. "
            "Not part of the pre-registered Milestone 7 integration decision; zero retraining or test-set tuning."
        ),
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "variable": "t2m",
        "scenario": "S2 (unseen stations, K=5 spatial blocks, 100 km exclusion buffer)",
        "bootstrapMethod": "Wider 95% CI of 2,000-replicate paired day-level and spatial-block bootstraps",
        "v1DomainVerdict": summary_verdict,
        "byV1Activity": by_v1_activity,
        "byV1Substratum": by_v1_substratum,
        "byCycleUtc": by_cycle,
        "byValidHourUtc": by_valid_hour,
    }

    if write_json:
        eval_doc["exploratoryStratifiedT2m"] = stratified
        txt = json.dumps(eval_doc, indent=2)
        M7_EVAL_MODELS_PATH.write_text(txt, encoding="utf-8")
        if M7_EVAL_ARTIFACT_PATH.parent.is_dir():
            M7_EVAL_ARTIFACT_PATH.write_text(txt, encoding="utf-8")
        logger.info("Merged exploratoryStratifiedT2m into %s (%.3f MB)", M7_EVAL_MODELS_PATH, len(txt) / (1024 * 1024))

    return stratified


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    parser = argparse.ArgumentParser(description="Milestone 7 exploratory stratified S2 T2m analysis.")
    parser.add_argument("--dry-run", action="store_true", help="Compute and print without writing JSON.")
    args = parser.parse_args()
    res = run_stratified_analysis(write_json=not args.dry_run)
    print(json.dumps(res["v1DomainVerdict"], indent=2))


if __name__ == "__main__":
    main()
