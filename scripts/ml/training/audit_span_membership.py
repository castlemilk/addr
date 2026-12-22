"""After scoring only, check covers against source buildings left out of the chip index."""

import csv
import zipfile
from collections import defaultdict
from xml.etree import ElementTree

import numpy as np
from shapely import Polygon, STRtree, from_wkt, union_all
from shapely.affinity import affine_transform

from .collect_wall_sections import locate
from .freeze_cover_spans import LOCK, NAME, OUT, jobs, read, verify, write
from .reserve_cover_spans import ROOT, digest
from .swiss_valley_labels import GML_ID


def compare(mesh, requests):
    """Use all original roof faces, including non-triangular roofs and small neighbours."""
    tree = STRtree([r["shape"] for r in requests])
    areas = defaultdict(list)
    count = 0
    with zipfile.ZipFile(mesh) as archive, archive.open(archive.namelist()[0]) as stream:
        for _, building in ElementTree.iterparse(stream, events=("end",)):
            if not building.tag.endswith("}Building"):
                continue
            count += 1
            uid = building.attrib[GML_ID]
            for face in building.findall(".//{*}RoofSurface//{*}Polygon"):

                def ring(node):
                    return np.fromstring(node.text, sep=" ").reshape(-1, 3)[:, :2]

                exterior = face.find("./{*}exterior//{*}posList")
                if exterior is None:
                    continue
                geom = Polygon(
                    ring(exterior), [ring(x) for x in face.findall("./{*}interior//{*}posList")]
                )
                if geom.is_empty or geom.area < 0.001:
                    continue
                if not geom.is_valid:
                    geom = geom.buffer(0)
                for idx in tree.query(geom, predicate="intersects"):
                    areas[int(idx), uid].append(geom.intersection(requests[idx]["shape"]))
            building.clear()
    for (idx, uid), parts in areas.items():
        area = union_all(parts).area
        if area > 0.01:
            requests[idx]["intersections"][uid] = round(area, 3)
    for r in requests:
        r.pop("shape")
        r["sameM2"] = r["intersections"].get(r["uid"], 0)
        r["others"] = {
            uid: area
            for uid, area in r["intersections"].items()
            if uid != r["uid"] and area > 0.5
        }
    return {"buildings": count, "comparisons": requests}


def audit():
    verify()
    result = read(OUT / "results.json")
    if result["stamp"] != digest(LOCK):
        raise ValueError("Wrong run")
    spec = read(OUT / "reserve.json")
    if digest(OUT / "sources.json") != spec["source"]:
        raise ValueError("Invalid source")
    sources = {a["site"]: a["mesh"] for a in read(OUT / "sources.json")["tiles"] if "mesh" in a}
    drawings = read(OUT / (NAME + ".json"))
    with (OUT / "scores.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == NAME]
    requests = defaultdict(list)
    start = 0
    for j in jobs(NAME):
        src, lo, _ = locate(j)
        tx, ty = map(int, j[1].split("-"))
        for i, a in enumerate(src, start):
            uid = a["uid"]
            v = drawings[i]
            r = rows[i]
            if not uid == r["uid"] == v["uid"]:
                raise ValueError("Different roof")
            if r["reviewAction"] == "keep" and not v.get("prior"):
                continue
            # In world metres, intersect only the new area outside the supplied outline.
            q = v.get("review") or v["prior"]
            if q is None:
                continue
            part = Polygon(q["outline"]).difference(from_wkt(a["p"]))
            x, y = lo[uid] * 0.125
            shape = affine_transform(
                part, [0.125, 0, 0, -0.125, tx * 1000 + x, (ty + 1) * 1000 - y]
            )
            requests[j[3]].append(
                dict(
                    uid=uid,
                    kind=r["kind"],
                    index=i,
                    shape=shape,
                    addedM2=round(shape.area, 3),
                    intersections={},
                    strict=r["combinedAction"] == "add",
                    relaxed=r["reviewAction"] == "add",
                    false=r["review_false"] == "True",
                )
            )
        start += len(src)
    results = {}
    for site, req in requests.items():
        src = ROOT / site / "bern.citygml.zip"
        if digest(src) != sources[site]["sha256"]:
            raise ValueError("Changed archive")
        results[site] = compare(src, req)
        for a in req:
            if a["relaxed"] or a["others"]:
                print(a["uid"][3:11], a["kind"], a["addedM2"], a["sameM2"], a["others"])
    report = dict(stamp=result["stamp"], sites=results)
    path = OUT / "membership.json"
    if path.exists():
        if report != read(path):
            raise ValueError("Changed membership")
    else:
        write(path, report)


if __name__ == "__main__":
    audit()
