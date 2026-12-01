#!/usr/bin/env python3
"""
Builds a compact offline city index from the official GeoNames cities15000 dump.

Data source: GeoNames (https://download.geonames.org/export/dump/cities15000.zip)
License: Creative Commons Attribution 4.0 International (CC BY 4.0)
Modifications: Filtered to cities with population >= 15,000, trimmed to
[name, countryCode, lat, lon, altName?] tuples sorted by descending population
for fast client-side prefix and accent-insensitive search.
"""

import gzip
import io
import json
import os
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

GEONAMES_URL = "https://download.geonames.org/export/dump/cities15000.zip"
OUT_PATH = Path(__file__).resolve().parents[1] / "server" / "public" / "geo" / "cities15000.min.json"

# Canonical Vietnamese endonyms / common aliases where GeoNames uses an English exonym
VN_CANONICAL_ALT = {
    "Ho Chi Minh City": "Hồ Chí Minh · Sài Gòn",
    "Hanoi": "Hà Nội",
    "Haiphong": "Hải Phòng",
    "Da Nang": "Đà Nẵng",
    "Da Lat": "Đà Lạt",
    "Dalat": "Đà Lạt",
    "Nha Trang": "Nha Trang",
    "Vung Tau": "Vũng Tàu",
    "Qui Nhon": "Quy Nhơn",
    "Ha Long": "Hạ Long",
    "Buon Ma Thuot": "Buôn Ma Thuột",
}


def fold_latin(text: str) -> str:
    s = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower().strip()


def pick_best_alt(name: str, ascii_name: str, cc: str, alternatenames: str) -> str:
    if cc == "VN" and name in VN_CANONICAL_ALT:
        val = VN_CANONICAL_ALT[name]
        return "" if val.lower() == name.lower() else val

    folded_name = fold_latin(name)
    folded_ascii = fold_latin(ascii_name)

    # For VN cities stored in ASCII without diacritics, look for a Vietnamese diacritic match
    # whose folded form matches the city name (ignoring whitespace differences like Hanoi vs Ha Noi)
    if cc == "VN" and alternatenames:
        compact_target = folded_ascii.replace(" ", "")
        for cand in alternatenames.split(","):
            c = cand.strip()
            if not c or len(c) > 42 or c.lower() == name.lower():
                continue
            if any(ord(ch) > 127 for ch in c):
                # Must be Latin + Vietnamese Extended block only
                if all(ord(ch) < 0x0250 or (0x1E00 <= ord(ch) <= 0x1EFF) for ch in c):
                    if fold_latin(c).replace(" ", "") == compact_target:
                        return c

    if ascii_name and ascii_name.lower() != name.lower() and folded_ascii != folded_name:
        return ascii_name
    return ""


def build_cities_json() -> None:
    print(f"Downloading {GEONAMES_URL} ...")
    req = urllib.request.Request(
        GEONAMES_URL,
        headers={"User-Agent": "DisasterGlobeCityBuilder/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw_zip = resp.read()
    print(f"Downloaded {len(raw_zip):,} bytes")

    rows = []
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        with zf.open("cities15000.txt") as fp:
            for raw_line in fp:
                parts = raw_line.decode("utf-8").rstrip("\n").split("\t")
                if len(parts) < 15:
                    continue
                name = parts[1].strip()
                ascii_name = parts[2].strip()
                alternatenames = parts[3]
                try:
                    lat = round(float(parts[4]), 3)
                    lon = round(float(parts[5]), 3)
                    pop = int(parts[14]) if parts[14] else 0
                except ValueError:
                    continue
                cc = parts[8].strip().upper()
                if not name or not cc or pop < 15000:
                    continue
                if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                    continue
                alt = pick_best_alt(name, ascii_name, cc, alternatenames)
                rows.append((pop, name, cc, lat, lon, alt))

    rows.sort(key=lambda r: r[0], reverse=True)

    compact = [
        [r[1], r[2], r[3], r[4], r[5]] if r[5] else [r[1], r[2], r[3], r[4]]
        for r in rows
    ]

    payload = {
        "source": "GeoNames cities15000 (modified, CC BY 4.0, www.geonames.org)",
        "count": len(compact),
        "fields": ["name", "country", "lat", "lon", "alt"],
        "cities": compact,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_PATH.with_suffix(".json.tmp")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    tmp_path.write_bytes(encoded)
    os.replace(tmp_path, OUT_PATH)

    gz_size = len(gzip.compress(encoded, compresslevel=9))
    print(f"Wrote {len(compact):,} cities to {OUT_PATH}")
    print(f"Raw JSON: {len(encoded):,} bytes ({len(encoded)/1024:.1f} KB) | Gzipped: {gz_size:,} bytes ({gz_size/1024:.1f} KB)")

    vn_sample = [c for c in compact if c[1] == "VN"][:10]
    print("Top VN cities:", vn_sample)


if __name__ == "__main__":
    build_cities_json()
