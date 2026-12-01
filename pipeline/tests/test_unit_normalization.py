from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from pipeline.models.ecmwf_aifs import EcmwfAifsAdapter
from pipeline.models.ecmwf_base import parse_ecmwf_index, select_ecmwf_sfc_entry
from pipeline.models.ecmwf_ifs import EcmwfIfsAdapter
from pipeline.regrid import (
    convert_gfs_prate_to_mm_h,
    derive_precip_rate_mm_h,
    normalize_cloud_cover_percent,
    normalize_lat_lon_grid,
    regrid_to_half_degree,
    regrid_to_one_degree,
)
from pipeline.storage import migrate_legacy_gfs_layout


def test_longitude_roll_for_0_360_and_noop_for_ecmwf_180_start() -> None:
    # Synthetic 4x8 grid where column value equals true longitude in [-180, 180)
    # 0..360 layout: [0, 45, 90, 135, 180(-180), 225(-135), 270(-90), 315(-45)]
    lons_0_360 = np.array([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])
    arr_0_360 = np.tile(np.array([0, 45, 90, 135, -180, -135, -90, -45], dtype=np.float32), (4, 1))
    norm_gfs = normalize_lat_lon_grid(arr_0_360, lons=lons_0_360)
    assert np.allclose(norm_gfs[0], [-180, -135, -90, -45, 0, 45, 90, 135])

    # ECMWF 0p25 layout: starts at 180.0 (-180W), wraps to 0 at center, ends at 135
    lons_ecmwf = np.array([180.0, 225.0, 270.0, 315.0, 0.0, 45.0, 90.0, 135.0])
    arr_ecmwf = np.tile(np.array([-180, -135, -90, -45, 0, 45, 90, 135], dtype=np.float32), (4, 1))
    norm_ecmwf = normalize_lat_lon_grid(arr_ecmwf, lons=lons_ecmwf)
    assert np.allclose(norm_ecmwf[0], [-180, -135, -90, -45, 0, 45, 90, 135])


def test_latitude_south_to_north_flipped_to_north_to_south() -> None:
    lats_s2n = np.array([-90.0, -30.0, 30.0, 90.0])
    arr = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=np.float32)
    out = normalize_lat_lon_grid(arr, lats=lats_s2n, source_lon_0_360=False)
    assert np.allclose(out[:, 0], [4.0, 3.0, 2.0, 1.0])


def test_cloud_cover_fraction_vs_percent_unification() -> None:
    ifs_frac = np.array([[0.0, 0.25, 0.5, 1.0, 1.05]], dtype=np.float32)
    pct_ifs = normalize_cloud_cover_percent(ifs_frac, is_fraction=True)
    assert np.allclose(pct_ifs, [[0.0, 25.0, 50.0, 100.0, 100.0]])

    aifs_pct = np.array([[-5.0, 0.0, 42.5, 100.0, 103.0]], dtype=np.float32)
    pct_aifs = normalize_cloud_cover_percent(aifs_pct, is_fraction=False)
    assert np.allclose(pct_aifs, [[0.0, 0.0, 42.5, 100.0, 100.0]])


def test_precip_accumulation_differencing_ifs_metres_and_aifs_mm() -> None:
    # Step 0 must always produce zeros
    tp0 = np.array([[0.001, 0.0]], dtype=np.float32)
    r0 = derive_precip_rate_mm_h(tp0, None, step_hours=6.0, unit="m")
    assert np.allclose(r0, 0.0)

    # IFS metres: +0.012 m over 6h = 12 mm / 6h = 2.0 mm/h; slight negative noise clamped to 0
    prev_m = np.array([[0.010, 0.020]], dtype=np.float32)
    curr_m = np.array([[0.022, 0.019]], dtype=np.float32)
    rate_ifs = derive_precip_rate_mm_h(curr_m, prev_m, step_hours=6.0, unit="m")
    assert np.allclose(rate_ifs, [[2.0, 0.0]], atol=1e-5)

    # AIFS mm (kg/m^2): +18 mm over 6h = 3.0 mm/h; never negative
    prev_mm = np.array([[5.0, 12.0]], dtype=np.float32)
    curr_mm = np.array([[23.0, 11.8]], dtype=np.float32)
    rate_aifs = derive_precip_rate_mm_h(curr_mm, prev_mm, step_hours=6.0, unit="mm")
    assert np.allclose(rate_aifs, [[3.0, 0.0]], atol=1e-5)

    # GFS PRATE kg m^-2 s^-1 -> mm/h
    gfs_rate = convert_gfs_prate_to_mm_h(np.array([[-0.0001, 0.001]], dtype=np.float32))
    assert np.allclose(gfs_rate, [[0.0, 3.6]], atol=1e-5)


def test_regrid_0p25_to_half_and_one_degree_shapes() -> None:
    src = np.linspace(250.0, 310.0, 721 * 1440, dtype=np.float32).reshape(721, 1440)
    half = regrid_to_half_degree(src, source_lon_0_360=False)
    one = regrid_to_one_degree(half)
    assert half.shape == (361, 720)
    assert one.shape == (181, 360)


def test_ecmwf_index_parse_and_cycle_fallback() -> None:
    sample_idx = "\n".join(
        [
            json.dumps({"param": "2t", "levtype": "sfc", "_offset": 100, "_length": 500, "step": "6"}),
            json.dumps({"param": "msl", "levtype": "sfc", "_offset": 600, "_length": 400, "step": "6"}),
        ]
    )
    entries = parse_ecmwf_index(sample_idx)
    assert len(entries) == 2
    msl = select_ecmwf_sfc_entry(entries, "msl")
    assert msl.offset == 600 and msl.length == 400

    # Fallback when newest 12z cycle is incomplete on both AWS and portal
    ifs = EcmwfIfsAdapter(aws_base_url="https://mock-aws", portal_base_url="https://mock-portal")
    aifs = EcmwfAifsAdapter(aws_base_url="https://mock-aws", portal_base_url="https://mock-portal")

    def checker(url: str) -> bool:
        return "20261129/06z/" in url and url.startswith("https://mock-aws")

    now = datetime(2026, 11, 29, 13, 30, tzinfo=timezone.utc)
    c_ifs = ifs.pick_latest_available_cycle(forecast_hours=[0, 6, 12], now_utc=now, check_url_fn=checker)
    c_aifs = aifs.pick_latest_available_cycle(forecast_hours=[0, 6, 12], now_utc=now, check_url_fn=checker)
    assert c_ifs.run_id == "2026-11-29T06-00-00Z"
    assert c_aifs.run_id == "2026-11-29T06-00-00Z"


def test_migrate_legacy_gfs_folder(tmp_path: Path) -> None:
    legacy = tmp_path / "2026-11-30T00-00-00Z"
    legacy.mkdir()
    manifest = {
        "runId": "2026-11-30T00-00-00Z",
        "model": "GFS",
        "frames": [
            {
                "forecastHour": 0,
                "validTime": "2026-11-30T00:00:00Z",
                "files": {
                    "temp": {
                        "texture": "/weather/2026-11-30T00-00-00Z/temp_f000.png",
                        "meta": "/weather/2026-11-30T00-00-00Z/temp_f000.json",
                    }
                },
            }
        ],
    }
    (legacy / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (legacy / "temp_f000.png").write_bytes(b"PNG")

    migrated = migrate_legacy_gfs_layout(tmp_path)
    assert migrated == ["2026-11-30T00-00-00Z"]
    assert not legacy.exists()
    new_dir = tmp_path / "gfs" / "2026-11-30T00-00-00Z"
    assert (new_dir / "temp_f000.png").is_file()
    new_manifest = json.loads((new_dir / "manifest.json").read_text(encoding="utf-8"))
    assert new_manifest["model"] == "gfs"
    assert new_manifest["frames"][0]["files"]["temp"]["texture"] == "/weather/gfs/2026-11-30T00-00-00Z/temp_f000.png"
    # Second run is a no-op
    assert migrate_legacy_gfs_layout(tmp_path) == []
