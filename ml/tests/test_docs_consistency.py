from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
README_PATH = REPO_ROOT / "README.md"
STATION_REPORT_PATH = REPO_ROOT / "ml" / "models" / "station_evaluation.json"
STATION_M7_REPORT_PATH = REPO_ROOT / "ml" / "models" / "station_m7_evaluation.json"
ERA5_REPORT_PATH = REPO_ROOT / "ml" / "models" / "evaluation_report.json"

M7_MODEL_KEY_BY_ROW_PREFIX: list[tuple[str, str]] = [
    ("raw gfs", "raw_gfs"),
    ("gfs-ml v1", "gfs_ml_v1"),
    ("idw 5-nn", "idw_spatial"),
    ("gfs-ml v2", "m7_lgbm"),
]

MODEL_KEY_BY_ROW_PREFIX: list[tuple[str, str]] = [
    ("raw gfs", "raw_gfs"),
    ("gfs-ml", "gfs_ml"),
    ("ecmwf ifs", "ifs"),
    ("ecmwf aifs", "aifs"),
    ("station-calibrated gfs", "station_cal_gfs"),
]

ERA5_MODEL_KEY_BY_ROW_PREFIX: list[tuple[str, str]] = [
    ("raw noaa gfs", "raw_gfs"),
    ("climatological bias baseline", "clim_bias"),
    ("lightgbm", "lightgbm"),
    ("u-net cnn (unguarded)", "cnn"),
    ("gfs-ml (cnn + storm guard)", "cnn_guarded"),
    ("ecmwf ifs", "ifs"),
    ("ecmwf aifs", "aifs"),
]


def _strip_md(text: str) -> str:
    return re.sub(r"[*_`]", "", text).strip()


def _extract_number(cell: str) -> float:
    m = re.search(r"[-+]?\d+\.\d+", cell)
    assert m is not None, f"No decimal number found in table cell: {cell!r}"
    return float(m.group(0))


def _github_heading_slug(heading_text: str) -> str:
    # Approximate GitHub's GFM heading anchor algorithm cleanly
    s = re.sub(r"[`*_~]", "", heading_text).strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s+", "-", s)
    return s


def test_readme_station_results_table_matches_json_reports():
    """Parses <!-- RESULTS:START -->..<!-- RESULTS:END --> in README.md and verifies against JSON."""
    readme = README_PATH.read_text(encoding="utf-8")
    m = re.search(
        r"<!--\s*RESULTS:START\s*-->(.*?)<!--\s*RESULTS:END\s*-->",
        readme,
        flags=re.DOTALL,
    )
    assert m is not None, "README.md must contain <!-- RESULTS:START --> and <!-- RESULTS:END --> markers"

    block_lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip().startswith("|")]
    assert len(block_lines) >= 7, f"Expected header + separator + 5 model rows, got {len(block_lines)}"

    st = json.loads(STATION_REPORT_PATH.read_text(encoding="utf-8"))
    sc = st["stationCounts"]

    # Check header station counts match station_evaluation.json
    header_line = block_lines[0]
    assert f"({sc['includedT2mBox']} st" in header_line
    assert f"({sc['includedT2mVietnam']} st" in header_line
    assert f"({sc['includedWindBox']} st" in header_line
    assert f"({sc['includedWindVietnam']} airports" in header_line

    seen_models: set[str] = set()
    for row in block_lines[2:]:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 5, f"Expected 5 columns in README RESULTS row: {row}"
        label_clean = _strip_md(cells[0]).lower()
        model_key = next(
            (key for prefix, key in MODEL_KEY_BY_ROW_PREFIX if label_clean.startswith(prefix)),
            None,
        )
        assert model_key is not None, f"Unrecognized model row in README RESULTS table: {cells[0]!r}"
        seen_models.add(model_key)

        expected = (
            st["variables"]["t2m"]["overallByDomain"]["box"]["models"][model_key]["rmse"],
            st["variables"]["t2m"]["overallByDomain"]["vietnam"]["models"][model_key]["rmse"],
            st["variables"]["wind"]["overallByDomain"]["box"]["models"][model_key]["rmse"],
            st["variables"]["wind"]["overallByDomain"]["vietnam"]["models"][model_key]["rmse"],
        )
        actual = tuple(_extract_number(c) for c in cells[1:])
        for col_name, exp_v, act_v in zip(
            ("t2m_box", "t2m_vietnam", "wind_box", "wind_vietnam"), expected, actual
        ):
            assert act_v == pytest.approx(round(exp_v, 3), abs=1e-3), (
                f"README RESULTS drift for {model_key}.{col_name}: README={act_v:.3f}, JSON={exp_v:.4f}"
            )

    assert seen_models == {k for _, k in MODEL_KEY_BY_ROW_PREFIX}


def test_readme_m7_station_results_table_matches_json():
    """Parses <!-- M7_RESULTS:START -->..<!-- M7_RESULTS:END --> in README.md and verifies against M7 JSON."""
    readme = README_PATH.read_text(encoding="utf-8")
    m = re.search(
        r"<!--\s*M7_RESULTS:START\s*-->(.*?)<!--\s*M7_RESULTS:END\s*-->",
        readme,
        flags=re.DOTALL,
    )
    assert m is not None, "README.md must contain <!-- M7_RESULTS:START --> and <!-- M7_RESULTS:END --> markers"

    block_lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip().startswith("|")]
    assert len(block_lines) >= 6, f"Expected header + separator + 4 M7 model rows, got {len(block_lines)}"

    m7 = json.loads(STATION_M7_REPORT_PATH.read_text(encoding="utf-8"))
    sc = m7["stationCounts"]
    header_line = block_lines[0]
    assert f"({sc['m6EvalT2mBox']} st" in header_line
    assert f"({sc['m6EvalT2mVietnam']} st" in header_line
    assert f"({sc['m6EvalWindBox']} st" in header_line
    assert f"({sc['m6EvalWindVietnam']} airports" in header_line

    seen_models: set[str] = set()
    for row in block_lines[2:]:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 6, f"Expected 6 columns in README M7_RESULTS row: {row}"
        label_clean = _strip_md(cells[0]).lower()
        model_key = next(
            (key for prefix, key in M7_MODEL_KEY_BY_ROW_PREFIX if label_clean.startswith(prefix)),
            None,
        )
        assert model_key is not None, f"Unrecognized M7 model row in README: {cells[0]!r}"
        seen_models.add(model_key)

        expected = (
            m7["variables"]["t2m"]["s2"]["box"]["models"][model_key]["rmse"],
            m7["variables"]["t2m"]["s2"]["vietnam"]["models"][model_key]["rmse"],
            m7["variables"]["wind"]["s2"]["box"]["models"][model_key]["rmse"],
            m7["variables"]["wind"]["s2"]["vietnam"]["models"][model_key]["rmse"],
        )
        actual = tuple(_extract_number(c) for c in cells[1:5])
        for col_name, exp_v, act_v in zip(
            ("t2m_s2_box", "t2m_s2_vietnam", "wind_s2_box", "wind_s2_vietnam"), expected, actual
        ):
            assert act_v == pytest.approx(exp_v, abs=5.1e-4), (
                f"README M7_RESULTS drift for {model_key}.{col_name}: README={act_v:.3f}, JSON={exp_v:.4f}"
            )

    assert seen_models == {k for _, k in M7_MODEL_KEY_BY_ROW_PREFIX}
    assert m7["gateSummary"]["t2mDecision"] == "INTEGRATE"
    assert m7["gateSummary"]["windDecision"] == "DO_NOT_INTEGRATE"


def test_readme_m7_stratified_table_matches_json():
    """Parses <!-- M7_STRATIFIED:START -->..<!-- M7_STRATIFIED:END --> and verifies against M7 JSON."""
    readme = README_PATH.read_text(encoding="utf-8")
    m = re.search(
        r"<!--\s*M7_STRATIFIED:START\s*-->(.*?)<!--\s*M7_STRATIFIED:END\s*-->",
        readme,
        flags=re.DOTALL,
    )
    assert m is not None, "README.md must contain <!-- M7_STRATIFIED:START --> and <!-- M7_STRATIFIED:END --> markers"

    block_lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip().startswith("|")]
    assert len(block_lines) >= 4, f"Expected header + separator + 2 stratified rows, got {len(block_lines)}"

    m7 = json.loads(STATION_M7_REPORT_PATH.read_text(encoding="utf-8"))
    strat = m7["exploratoryStratifiedT2m"]
    assert strat["exploratory"] is True
    assert strat["v1DomainVerdict"]["v2BeatsV1InsideV1Domain"] is False

    stratum_by_prefix = [
        ("(a) v1 fully active", "v1_fully_active"),
        ("(b) v1 partly or fully off", "v1_partly_or_fully_off"),
    ]
    seen: set[str] = set()
    num_re = re.compile(r"[-+]?\d+\.\d+")

    for row in block_lines[2:]:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 5, f"Expected 5 columns in README M7_STRATIFIED row: {row}"
        label_clean = _strip_md(cells[0]).lower()
        skey = next((k for p, k in stratum_by_prefix if label_clean.startswith(p)), None)
        assert skey is not None, f"Unrecognized M7_STRATIFIED row: {cells[0]!r}"
        seen.add(skey)

        entry = strat["byV1Activity"][skey]
        for dom, rmse_cell, ci_cell in (("box", cells[1], cells[2]), ("vietnam", cells[3], cells[4])):
            dom_data = entry[dom]
            rmse_nums = [float(x) for x in num_re.findall(rmse_cell)]
            assert len(rmse_nums) == 3, f"Expected 3 RMSEs (raw/v1/v2) in {rmse_cell!r}"
            exp_rmses = (
                dom_data["models"]["raw_gfs"]["rmse"],
                dom_data["models"]["gfs_ml_v1"]["rmse"],
                dom_data["models"]["m7_lgbm"]["rmse"],
            )
            for mname, exp_v, act_v in zip(("raw_gfs", "gfs_ml_v1", "m7_lgbm"), exp_rmses, rmse_nums):
                assert act_v == pytest.approx(exp_v, abs=5.1e-4), (
                    f"README M7_STRATIFIED RMSE drift for {skey}.{dom}.{mname}: README={act_v:.3f}, JSON={exp_v:.4f}"
                )

            ci_nums = [float(x) for x in num_re.findall(ci_cell)]
            assert len(ci_nums) >= 3, f"Expected point + [low, high] CI in {ci_cell!r}"
            ci_json = dom_data["pairedBootstrapCIs"]["m7_minus_v1"]
            for cname, exp_v, act_v in zip(
                ("point", "ci95Low", "ci95High"),
                (ci_json["point"], ci_json["ci95Low"], ci_json["ci95High"]),
                ci_nums[:3],
            ):
                assert act_v == pytest.approx(exp_v, abs=5.1e-4), (
                    f"README M7_STRATIFIED CI drift for {skey}.{dom}.{cname}: README={act_v:.3f}, JSON={exp_v:.4f}"
                )

    assert seen == {"v1_fully_active", "v1_partly_or_fully_off"}


def test_readme_era5_table_matches_evaluation_report_json():
    """Cross-checks the ERA5 test table in README.md against ml/models/evaluation_report.json."""
    readme = README_PATH.read_text(encoding="utf-8")
    er = json.loads(ERA5_REPORT_PATH.read_text(encoding="utf-8"))

    t2m_box = er["test"]["byVariable"]["t2m"]["overallByRegion"]["box"]
    wind_box = er["test"]["byVariable"]["wind"]["overallByRegion"]["box"]

    # Locate the ERA5 untouched test table section
    idx = readme.find("### Untouched Test-Set Results vs ERA5")
    assert idx != -1, "Missing ERA5 test-set table heading in README.md"
    section = readme[idx : idx + 2500]
    table_lines = [ln.strip() for ln in section.splitlines() if ln.strip().startswith("|")]
    assert len(table_lines) >= 9

    matched: set[str] = set()
    for row in table_lines[2:]:
        cells = [c.strip() for c in row.strip("|").split("|")]
        if len(cells) < 5:
            continue
        label_clean = _strip_md(cells[0]).lower()
        key = next(
            (k for prefix, k in ERA5_MODEL_KEY_BY_ROW_PREFIX if label_clean.startswith(prefix)),
            None,
        )
        if key is None:
            continue
        matched.add(key)
        readme_t2m = _extract_number(cells[1])
        readme_wind = _extract_number(cells[4])
        assert readme_t2m == pytest.approx(t2m_box[key]["rmse"], abs=5e-4), (
            f"ERA5 T2m drift for {key}: README={readme_t2m}, JSON={t2m_box[key]['rmse']}"
        )
        assert readme_wind == pytest.approx(wind_box[key]["rmse"], abs=5e-4), (
            f"ERA5 Wind drift for {key}: README={readme_wind}, JSON={wind_box[key]['rmse']}"
        )

    assert matched == {k for _, k in ERA5_MODEL_KEY_BY_ROW_PREFIX}


def test_all_relative_links_and_images_in_readme_and_docs_resolve():
    """Verifies every relative Markdown link and image in README.md and docs/*.md points to an existing file."""
    md_files = [README_PATH] + sorted((REPO_ROOT / "docs").glob("*.md"))
    md_link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    headings_cache: dict[Path, set[str]] = {}

    def get_slugs(md_file: Path) -> set[str]:
        if md_file not in headings_cache:
            slugs: set[str] = set()
            seen_counts: dict[str, int] = {}
            in_fence = False
            for ln in md_file.read_text(encoding="utf-8").splitlines():
                if ln.strip().startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                hm = re.match(r"^#{1,6}\s+(.*)$", ln)
                if hm:
                    base = _github_heading_slug(hm.group(1))
                    if base in seen_counts:
                        seen_counts[base] += 1
                        slugs.add(f"{base}-{seen_counts[base]}")
                    else:
                        seen_counts[base] = 0
                        slugs.add(base)
            headings_cache[md_file] = slugs
        return headings_cache[md_file]

    missing: list[str] = []
    for md_path in md_files:
        in_fence = False
        for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for match in md_link_re.finditer(line):
                raw_target = match.group(1).strip().split()[0]
                if raw_target.startswith(("http://", "https://", "mailto:", "data:")):
                    continue
                if raw_target.startswith("#"):
                    anchor = raw_target[1:]
                    if anchor not in get_slugs(md_path):
                        missing.append(f"{md_path.relative_to(REPO_ROOT)}:{lineno} -> missing anchor #{anchor}")
                    continue
                file_part, _, anchor = raw_target.partition("#")
                resolved = (md_path.parent / file_part).resolve()
                if not resolved.exists():
                    missing.append(f"{md_path.relative_to(REPO_ROOT)}:{lineno} -> {raw_target} (not found)")
                    continue
                if anchor and resolved.suffix.lower() == ".md":
                    if anchor not in get_slugs(resolved):
                        missing.append(
                            f"{md_path.relative_to(REPO_ROOT)}:{lineno} -> {file_part}#{anchor} (anchor not found)"
                        )

    assert not missing, "Broken relative links/images/anchors:\n" + "\n".join(missing)
