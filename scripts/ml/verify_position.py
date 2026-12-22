"""Recheck selected marks against the public WFS records, GDA2020 angles, pin distances and ground tiles."""

import argparse
import hashlib
import json
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from statistics import median

from pyproj import Geod

from .verify_property_api import get
from .verify_service_levels import ELEVATION, Surface, read
from .vicmap_position import CACHE, OUTPUT

GEO = Geod(ellps="GRS80")
DISTRICT = "data/property-register/mooroolbark/current.sqlite"


def angle(value):
    """SMES packed angle ±ddd.mmssssss, distinct from the MGA grid conversion in the importer."""
    degrees, part = divmod(round(abs(value) * 10**8), 10**8)
    minutes, seconds = divmod(part, 10**6)
    assert minutes < 60 and seconds < 600000
    return (degrees + minutes/60 + seconds/36000000) * (-1 if value < 0 else 1)


def records():
    content = OUTPUT.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    assert sha == OUTPUT.with_suffix(".sha256").read_text().strip()
    archive = json.loads(content)
    assert archive["schema"] == 2
    selected = {m["ufi"]: m for m in archive["marks"]}
    assert len(selected) == len(archive["marks"])
    identifiers = set()
    distances = []
    offset = 0
    shifted = 0
    for page in archive["pages"]:
        raw = (CACHE / f"smes_full-{offset}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == page["sha256"]
        data = json.loads(raw)
        assert data["timeStamp"] == page["fetched"]
        assert page["count"] == data["numberReturned"] == len(data["features"])
        offset += page["count"]
        for feature in data["features"]:
            p = feature["properties"]
            ufi = p["ufi"]
            assert ufi not in identifiers
            identifiers.add(ufi)
            eligible = p["status"] == "OK" and p["ahd_height"] is not None and p["scn_gda"] == "YES" and (
                p["gda2020_technique"] == "ADJUSTED" and 0 < float(p["gda2020_uncertainty"] or 0) <= .1)
            assert (ufi in selected) == eligible
            if not eligible:
                continue
            m = selected[ufi]
            assert (m["number"], m["markId"], m["name"]) == (p["nine_figure_no"], p["mark_id"], " ".join(p["name"].split()))
            assert m["smesSymbol"] == p["symbol"]
            assert p["adj_ahd"] == ("YES" if p["symbol"] == "ASCT" else "NO")
            assert m["heightAhdM"] == float(p["ahd_height"]) and m["heightTechnique"] == p["ahd_technique"]
            assert m["horizontalUncertaintyM"] == float(p["gda2020_uncertainty"])
            assert m["positionDate"] == p["gda2020_published_date"][:10]
            for key, field in (("heightOrder", "v_order"), ("heightSource", "ahd_source"), ("heightDate", "ahd_published_date")):
                value = p[field]
                assert m.get(key) == (value.strip().removesuffix("Z") if value else None)
            for key, field in (("groundToMarkM", "ground_to_mark_offset_m"), ("verticalUncertaintyM", "v_uncertainty")):
                assert m.get(key) == (None if p[field] is None else float(p[field]))
            point = (m["lon"], m["lat"])
            angles = (angle(p["gda2020_longitude_dms"]), angle(p["gda2020_latitude_dms"]))
            distances.append(GEO.inv(*angles, *point)[2])
            difference = GEO.inv(*feature["geometry"]["coordinates"], *point)[2]
            if difference > .1:
                old = (angle(p["gda94_longitude_dms"]), angle(p["gda94_latitude_dms"]))
                assert GEO.inv(*old, *feature["geometry"]["coordinates"])[2] < .1
                shifted += 1
    assert len(identifiers) == data["numberMatched"]
    assert max(distances) < .02
    print("SMES symbols in district window", Counter(m["smesSymbol"] for m in selected.values()))
    print(len(selected), "of", offset, "records. Worst GDA2020 angular check (m)", round(max(distances), 4),
          "WFS points closer to GDA94", shifted)
    return selected, sha[:24]


def verify(live):
    marks, version = records()
    result = json.loads(subprocess.check_output(["node", "scripts/test-survey-marks.mjs", "--district"]))
    with read(ELEVATION) as db:
        surface = Surface(db)
        terrain = json.loads(db.execute("SELECT value FROM metadata WHERE key='version'").fetchone()[0])
        profiles = {key for key, in db.execute("SELECT key FROM lot")}
    gaps = []
    classes = {"ASCT": "level-adjusted", "SCT": "levelled", "SST": "estimated"}
    for key, received in result["controls"].items():
        m = marks[int(key)]
        assert m["smesSymbol"] == received["smesSymbol"]
        assert classes[m["smesSymbol"]] == received["heightClass"]
        height = received["terrainAhdM"]
        level = surface((m["lon"], m["lat"]))
        if level is None:
            assert height is None
        else:
            assert abs(level-height) <= .005001
            gaps.append((abs(m["heightAhdM"]-level), m["name"]))
    print(len(gaps), "matched terrain samples of", len(result["controls"]), "marks near pins. Median absolute mark/ground",
          "separation (m)", round(median(x for x, _ in gaps), 3), "largest", sorted(gaps, reverse=True)[:2])
    with closing(sqlite3.connect(f"file:{DISTRICT}?mode=ro", uri=True)) as db:
        pins = list(db.execute("""
            SELECT pfi,r.lon,r.lat,s.geometry FROM record r JOIN official ON pfi=address_id
            LEFT JOIN property p ON json_array_length(r.property_ids)=1 AND p.id=json_extract(r.property_ids,'$[0]')
                AND p.id LIKE 'VIC:%'
            LEFT JOIN surface s ON s.id=p.surface
            WHERE active AND numbered AND inside_boundary"""))
    assert len(pins) == len(result["sites"])
    categories = Counter()
    counts = Counter()
    independent_pins = independent_pairs = 0
    for pfi, lon, lat, geometry in pins:
        pairs = []
        for ufi, m in marks.items():
            if abs(m["lat"]-lat) > .003 or abs(m["lon"]-lon) > .004:
                continue
            distance = GEO.inv(lon, lat, m["lon"], m["lat"])[2]
            if distance <= 250:
                pairs.append([ufi, round(distance, 2)])
        pairs.sort(key=lambda item: (item[1], item[0]))
        assert result["sites"][str(pfi)] == pairs, (pfi, pairs, result["sites"][str(pfi)])
        counts[len(pairs)] += 1
        categories.update({marks[u]["smesSymbol"] for u, _ in pairs})
        if geometry is None or hashlib.sha256(geometry.encode()).hexdigest() not in profiles:
            supported = sum(result["controls"][str(u)]["terrainAhdM"] is not None for u, _ in pairs)
            independent_pins += int(supported > 0)
            independent_pairs += supported
    print(len(pins), "pins,", len(pins)-counts[0], "with matches,", sum(counts.elements()), "pairs,", counts[0], "empty")
    print("Pins with at least one mark in each class", categories)
    print(independent_pairs, "supported point readings for", independent_pins, "pins without a lot profile")
    if live:
        for key in ("29790", "vicmap-addr-51341104", "vicmap-addr-51696510", "vicmap-addr-51237823", "vicmap-addr-425118297"):
            site = get(f"/properties/{key}")
            pin = site["address"]
            data = site["surveyMarks"]
            assert data["version"] == version and data["radiusM"] == 250
            expected = []
            for m in marks.values():
                d = GEO.inv(pin["lon"], pin["lat"], m["lon"], m["lat"])[2]
                if d > 250:
                    continue
                row = dict(m, distanceM=round(d, 2), heightClass=classes[m["smesSymbol"]])
                level = surface((m["lon"], m["lat"]))
                assert data["terrainVersion"] == terrain
                if site.get("elevation"):
                    assert site["elevation"]["version"] == terrain
                if level is not None:
                    row["terrainAhdM"] = round(level, 2)
                expected.append(row)
            assert data["marks"] == sorted(expected, key=lambda r: (r["distanceM"], r["ufi"]))
            print(key, len(expected), "live records checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    verify(parser.parse_args().live)
