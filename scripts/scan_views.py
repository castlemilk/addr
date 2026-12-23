"""Build the small files behind "Mooroolbark from above" and "How a home is measured".

Reads only records already in this repo: the September 2026 scan inventory, the corrected
roof of 27 Cambridge Road and the test fixtures for 24 Cambridge Road. Standard library only.

    python3 scripts/scan_views.py          write src/lib/scan/*.json
    python3 scripts/scan_views.py --check  fail if they no longer match their sources
"""

import argparse
import collections
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "src/lib/scan"
FIXTURES = ROOT / "scripts/ml/tests/fixtures"
FRAME_PIXEL_M = 0.23596770440454898  # the attached outline fixture is in image pixels


def read(path):
    return json.loads((ROOT / path).read_text())


def squares(inventory):
    """One row for each 240 m square of the frozen scan, on the zoom 17 map grid."""
    scenes = [s for s in inventory["scenes"] if s["scope"]["frozen_run"]]
    at = [tuple(map(int, s["id"].split("-")[-2:])) for s in scenes]
    west, north = min(x for x, _ in at), min(y for _, y in at)
    rows = []
    for scene, (x, y) in sorted(zip(scenes, at), key=lambda pair: pair[1]):
        kinds = scene["owned_kinds"]
        statuses = (scene["review"] or {}).get("statuses", {})
        decided = sum(statuses.get(k, 0) for k in ("confirmed", "needs_adjustment", "rejected"))
        rows.append([x - west, y - north, kinds.get("building", 0), kinds.get("tree", 0),
                     kinds.get("solar_panel", 0), int(bool(scene["review"])), decided])
    return {"scanned": "2026-09", "zoom": 17, "west": west, "north": north, "rows": rows}


def closeups(inventory):
    """The 512 pixel photos centred on one Cambridge Road home each. Counts cover the whole photo."""
    rows = []
    for s in inventory["scenes"]:
        if "CAMBRIDGE" not in s["title"] or "Kilsyth" in s["title"]:
            continue
        if not (s["id"].startswith("house") and s["image_dimensions"][0] == 512 or s["id"] == "roof_training_250-29790"):
            continue
        west, south, east, north = s["bounds"]
        width = (east - west) * math.cos(math.radians((south + north) / 2)) * 111320
        kinds = s["object_kinds"]
        statuses = s["review"]["statuses"] if s["review"] else None
        rows.append({"number": s["title"].split()[0], "metres": round(width), "found": s["objects"],
                     **{name: kinds.get(kind, 0) for name, kind in
                        (("roofs", "building"), ("trees", "tree"), ("solar", "solar_panel"), ("driveways", "driveway"))},
                     "decided": None if statuses is None else
                     sum(statuses.get(k, 0) for k in ("confirmed", "needs_adjustment", "rejected"))})
    return sorted(rows, key=lambda r: int("".join(c for c in r["number"] if c.isdigit())))


def normal(face):
    n = [0.0, 0.0, 0.0]
    for p, q in zip(face, face[1:] + face[:1]):
        n[0] += (p[1] - q[1]) * (p[2] + q[2])
        n[1] += (p[2] - q[2]) * (p[0] + q[0])
        n[2] += (p[0] - q[0]) * (p[1] + q[1])
    return n


def describe(face):
    n = normal(face)
    length = math.hypot(*n)
    up = 1 if n[2] > 0 else -1
    east, north, z = (up * v / length for v in n)
    return {"area": round(length / 2, 1), "pitch": round(math.degrees(math.acos(z)), 1),
            "faces": round(math.degrees(math.atan2(east, north))) % 360}


def lift(face, x, y):
    n, p = normal(face), face[0]
    return p[2] - (n[0] * (x - p[0]) + n[1] * (y - p[1])) / n[2]


def creases(faces):
    """Edges between two faces are ridges, hips or valleys. The rest are gutters or gable ends."""
    low = min(p[2] for face in faces for p in face)
    # Anticlockwise, so a face always lies to the left of its own edges.
    faces = [face if normal(face)[2] > 0 else face[::-1] for face in faces]
    edges = collections.defaultdict(list)
    for i, face in enumerate(faces):
        for a, b in zip(face, face[1:] + face[:1]):
            start, end = (tuple(round(v, 2) for v in p) for p in (a, b))
            edges[tuple(sorted((start, end)))].append((i, start, end))
    result = []
    for (a, b), sides in edges.items():
        if math.dist(a, b) < .05:
            continue
        level = abs(a[2] - b[2])
        if len(sides) == 1:
            kind = "eave" if level < .15 and min(a[2], b[2]) < low + .3 else "edge"
        else:
            (i, start, end), (j, *_) = sides[:2]
            mid = [(a[k] + b[k]) / 2 for k in range(3)]
            across = (start[1] - end[1], end[0] - start[0])
            size = math.hypot(*across) or 1
            dx, dy = (v / size * .3 for v in across)
            bend = (lift(faces[i], mid[0] + dx, mid[1] + dy)
                    + lift(faces[j], mid[0] - dx, mid[1] - dy) - 2 * mid[2])
            if abs(bend) < .004:
                continue
            kind = "valley" if bend > 0 else "ridge" if level < .12 else "hip"
        result.append({"kind": kind, "a": a, "b": b, "length": math.dist(a, b)})
    return result


def seen_at(line, observations):
    """The photo line within half a metre and 10 degrees of a fold, sharing over half a metre with it."""
    (ax, ay, _), (bx, by, _) = line["a"], line["b"]
    size = math.hypot(bx - ax, by - ay)
    tx, ty = (bx - ax) / size, (by - ay) / size
    best = None
    for i, o in enumerate(observations):
        if abs(o["tangent"][0] * tx + o["tangent"][1] * ty) < math.cos(math.radians(10)):
            continue
        away = max(abs((x - ax) * ty - (y - ay) * tx) for x, y in o["points"])
        along = sorted((x - ax) * tx + (y - ay) * ty for x, y in o["points"])
        shared = min(size, along[1]) - max(0, along[0])
        if away <= .5 and shared > .5 and (best is None or shared > best[1]):
            best = (i, shared)
    return best[0] if best else None


def flat(points, digits=2):
    return [[round(v, digits) for v in p] for p in points]


def drawing(faces, observations=None):
    lines = []
    for line in creases(faces):
        row = {"kind": line["kind"], "a": flat([line["a"]])[0], "b": flat([line["b"]])[0], "length": round(line["length"], 1)}
        if observations is not None and line["kind"] in ("ridge", "hip", "valley"):
            row["seen"] = seen_at(line, observations)
        lines.append(row)
    return {"faces": [{"ring": flat(f), **describe(f)} for f in faces], "lines": lines}


def roofs():
    model = read("src/components/landing/cambridge.json")
    fixture = json.loads((FIXTURES / "independent-crease-evidence.json").read_text())
    observations = fixture["observations"]
    parts = [[[x, y, z] for (x, y), z in zip(p["ring_meters"], p["z"])] for p in fixture["parts"]]
    outline = json.loads((FIXTURES / "attached-flat-outline.json").read_text())["objects"][0]
    scale = lambda ring: [[round(x * FRAME_PIXEL_M, 2), round(-y * FRAME_PIXEL_M, 2)] for x, y in ring]
    review = read("docs/mooroolbark-residential/upper-valley-returns/24-cambridge.json")
    metres = review["metresPerSourcePixel"][0]
    place = lambda points: [[round((x - 256) * metres, 2), round((256 - y) * metres, 2)] for x, y in points]
    return {
        "27": drawing([[model["points"][i] for i in f] for f in model["faces"]]),
        "24": {**drawing(parts, observations), "ring": flat(fixture["ring_meters"]),
               "seen": [{"a": flat(o["points"])[0], "b": flat(o["points"])[1], "length": round(o["length"], 1)} for o in observations]},
        "fix": {"before": place(review["before"]["points"]), "person": place(review["humanValley"])},
        "outline": {"raw": scale(outline["boundary_refinement"]["raw_ring"]), "tidy": scale(outline["ring"])},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    inventory = read("docs/annotation/mooroolbark-inventory.json")
    stale = []
    for name, value in (("squares", squares(inventory)), ("closeups", closeups(inventory)), ("roofs", roofs())):
        text, path = json.dumps(value, separators=(",", ":")) + "\n", OUT / (name + ".json")
        if check:
            if not path.exists() or path.read_text() != text:
                stale.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if stale:
        sys.exit("Out of date: " + ", ".join(stale) + ". Run python3 scripts/scan_views.py")


if __name__ == "__main__":
    main()
