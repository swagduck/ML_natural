from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pipeline.regrid import (
    TARGET_HEIGHT,
    TARGET_WIDTH,
    build_sidecar_metadata,
    decode_scalar_u8,
    decode_wind_rgb_u8,
    encode_scalar_u8,
    encode_wind_rgb_u8,
    regrid_to_half_degree,
    scalar_u8_to_png_image,
    wind_rgb_u8_to_png_image,
)
from pipeline.storage import atomic_write_json, atomic_write_png, load_valid_sidecar, prune_old_runs


def test_scalar_quantization_round_trip_accuracy() -> None:
    rng = np.random.default_rng(42)
    # Realistic 2m temperature range (-45°C to +45°C)
    temp_grid = rng.uniform(-45.0, 45.0, size=(TARGET_HEIGHT, TARGET_WIDTH)).astype(np.float32)

    u8, quant = encode_scalar_u8(temp_grid)
    assert u8.dtype == np.uint8
    assert u8.shape == temp_grid.shape

    # Round-trip through lossless PNG encoding
    buf = BytesIO()
    scalar_u8_to_png_image(u8).save(buf, format="PNG")
    buf.seek(0)
    reloaded = np.asarray(Image.open(buf), dtype=np.uint8)

    decoded = decode_scalar_u8(reloaded, quant)
    max_step = (quant.max_val - quant.min_val) / 255.0
    max_err = float(np.max(np.abs(decoded - temp_grid)))
    # Quantization error must be within half a quantization step (+ small rounding slack)
    assert max_err <= (max_step / 2.0) + 1e-3


def test_scalar_quantization_handles_constant_grid() -> None:
    zeros = np.zeros((20, 40), dtype=np.float32)
    u8, quant = encode_scalar_u8(zeros, fixed_min=0.0)
    assert quant.max_val > quant.min_val
    decoded = decode_scalar_u8(u8, quant)
    assert np.allclose(decoded, 0.0, atol=1e-4)


def test_wind_uv_rgb_png_round_trip() -> None:
    rng = np.random.default_rng(7)
    u_grid = rng.uniform(-35.0, 40.0, size=(91, 180)).astype(np.float32)
    v_grid = rng.uniform(-30.0, 32.0, size=(91, 180)).astype(np.float32)

    rgb, quant = encode_wind_rgb_u8(u_grid, v_grid)
    assert rgb.dtype == np.uint8
    assert rgb.shape == (91, 180, 3)

    buf = BytesIO()
    wind_rgb_u8_to_png_image(rgb).save(buf, format="PNG")
    buf.seek(0)
    reloaded = np.asarray(Image.open(buf), dtype=np.uint8)

    u_dec, v_dec = decode_wind_rgb_u8(reloaded, quant)
    u_tol = (quant.u_max - quant.u_min) / 510.0 + 1e-3
    v_tol = (quant.v_max - quant.v_min) / 510.0 + 1e-3

    assert float(np.max(np.abs(u_dec - u_grid))) <= u_tol
    assert float(np.max(np.abs(v_dec - v_grid))) <= v_tol


def test_regrid_rolls_0_360_longitude_and_resamples() -> None:
    # Build synthetic 1-degree grid (181x360) where value = longitude in [0..359]
    lons = np.arange(360, dtype=np.float32)
    src = np.broadcast_to(lons[None, :], (181, 360)).copy()

    out = regrid_to_half_degree(src, source_lon_0_360=True)
    assert out.shape == (TARGET_HEIGHT, TARGET_WIDTH)
    # Column 0 corresponds to lon 180° (-180°), column 360 corresponds to lon 0°
    assert out[90, 0] == pytest.approx(180.0, abs=0.5)
    assert out[90, 360] == pytest.approx(0.0, abs=0.5)


def test_atomic_write_sidecar_and_retention_pruning(tmp_path: Path) -> None:
    run1 = tmp_path / "2026-11-28T00-00-00Z"
    run2 = tmp_path / "2026-11-29T00-00-00Z"
    run3 = tmp_path / "2026-11-30T00-00-00Z"
    for d in (run1, run2, run3):
        d.mkdir(parents=True)

    grid = np.linspace(-10.0, 30.0, TARGET_HEIGHT * TARGET_WIDTH, dtype=np.float32).reshape(
        TARGET_HEIGHT, TARGET_WIDTH
    )
    u8, q = encode_scalar_u8(grid)
    png_path = run3 / "temp_f000.png"
    json_path = run3 / "temp_f000.json"

    atomic_write_png(png_path, scalar_u8_to_png_image(u8))
    sidecar = build_sidecar_metadata(
        variable="temp",
        unit="°C",
        run_iso="2026-11-30T00:00:00Z",
        valid_iso="2026-11-30T00:00:00Z",
        forecast_hour=0,
        quant=q,
    )
    atomic_write_json(json_path, sidecar)

    loaded = load_valid_sidecar(png_path, json_path)
    assert loaded is not None
    assert loaded["quantization"]["min"] == q.min_val
    assert loaded["quantization"]["max"] == q.max_val

    deleted = prune_old_runs(tmp_path, keep_runs=2, keep_run_ids={run3.name})
    assert deleted == ["2026-11-28T00-00-00Z"]
    assert not run1.exists()
    assert run2.exists()
    assert run3.exists()
