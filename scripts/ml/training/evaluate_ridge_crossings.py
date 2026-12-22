"""Compare the crossing refinement with frozen v12 on identical photos, outlines and labels."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import ridge_crossings as model
from .. import scene_roof_network as network
from ..evaluate_valleys import human_cases
from ..experiments.roof_benchmark.roof_graph_review import junctions
from ..scene_training import atomic_json
from . import train_line_continuity as v12
from .continuity_cases import cases
from .evaluate_roof_crests import marks, point_distances, read
from .fit_ridge_crossings import REPORT, WORK, augmented
from .measure_line_continuity import metrics
from .prepare_direct_valleys import digest


def transverse_three_arm_nodes(rows, g):
    ridges = [r for r in rows if r["kind"] == "ridge"]
    axes = {r["id"]: model.parent.unit(np.array(r["points"]))[0] for r in ridges}
    return [
        node["point"]
        for node in junctions(ridges, g)
        if node["arms"] == 3
        and any(abs(axes[i] @ axes[j]) <= 0.60 for i, j in combinations(node["foldIds"], 2))
    ]


def audit(layer, refs, g, complete, cls, cache):
    s = metrics(refs, layer["lines"], "ridge", g, complete, cls, cache)[0]
    ridges = [np.array(r["points"]) for r in layer["lines"] if r["kind"] == "ridge"]
    proper = sum(model.interior_cross(a, b, g) is not None for a, b in combinations(ridges, 2))
    nodes = transverse_three_arm_nodes(layer["lines"], g)
    surveyed = [dict(id=str(i), kind="ridge", points=p) for i, p in enumerate(refs["ridge"])]
    supported = (
        point_distances(np.array(transverse_three_arm_nodes(surveyed, g)) * g, np.array(nodes) * g)
        if nodes
        else []
    )
    return {
        k: s[k]
        for k in (
            "drawn",
            "marked",
            "markedM",
            "coveredM",
            "matched",
            "missed",
            "wrong",
            "unconfirmed",
        )
    } | dict(
        interiorCrossings=proper,
        transverseThreeArmNodes=len(nodes),
        referenceBackedThreeArmNodes=len(supported),
    )


def compare(photo, roof, g, refs, complete, cls, baseline=None):
    raw = model.parent.REGISTRATION.read_bytes()
    card = model.registered(model.REGISTRATION.read_bytes(), raw)
    _, w = model.parent.registered(raw)
    before = model.parent.predict(photo, roof, g)
    after = model.drawing(photo, roof, g, before, card, w)
    if baseline is not None and baseline != before:
        raise ValueError("Frozen v12 aerial drawing changed")
    cache = {}
    result = {}
    for tier, a, b in (
        ("automatic", before, after),
        ("review", before["reviewCrests"], after["reviewCrests"]),
    ):
        for k in ("hip", "valley"):
            if [r for r in a["lines"] if r["kind"] == k] != [
                r for r in b["lines"] if r["kind"] == k
            ]:
                raise ValueError("Unexpected change outside ridges")
        if a["apexes"] != b["apexes"]:
            raise ValueError("Unexpected change to a summit")
        dropped = b.get("crossingChecks", [])
        br = {r["line"] for r in dropped}
        if [r for r in a["lines"] if r["id"] not in br] != b["lines"]:
            raise ValueError("A retained ridge moved or changed type")
        previous = audit(a, refs, g, complete, cls, cache)
        result[tier] = dict(
            before=previous,
            after=audit(b, refs, g, complete, cls, cache) if dropped else previous,
            removed=dropped,
        )
    return result, before, after


def totals(rows):
    return {
        tier: {
            state: {k: round(sum(r[tier][state][k] for r in rows), 5) for k in rows[0][tier][state]}
            for state in ("before", "after")
        }
        for tier in ("automatic", "review")
    }


def local():
    REPORT.mkdir(parents=True, exist_ok=True)
    original = {r["object"]: r for r in read(v12.REPORT / "local.json")["roofs"]}
    rows = []
    for record, scene, obj, labels, checked, photo in human_cases(Path("data")):
        prior = original[obj["id"]]
        if (scene["image_sha256"], record["reviewSha256"], checked) != (
            prior["photo"],
            prior["human"],
            prior["complete"],
        ):
            raise ValueError("Changed signed roof")
        frame = np.asarray(scene["pixel_to_meters"])
        refs = {
            k: [
                ((np.array(p) - frame[2]) @ np.linalg.inv(frame[:2])).tolist()
                for name, p in labels
                if name == k
            ]
            for k in model.parent.KINDS
        }
        out, _, _ = compare(
            photo,
            Polygon(obj["ring"], obj.get("holes") or []),
            network.grid(scene)[1],
            refs,
            checked,
            None,
        )
        rows.append(dict(id=obj["id"], address=prior["address"], **out))
    if {r["id"] for r in rows} != set(original):
        raise ValueError("Missing signed roof")
    atomic_json(
        REPORT / "signed.json",
        dict(registration=digest(model.REGISTRATION), roofs=rows, totals=totals(rows)),
    )
    src = REPORT.parent / "cambridge-hips/original.png"
    case = read(REPORT.parent / "cambridge-hips/detector-input.json")
    archive = read(REPORT.parent / "cambridge-network/historical-marks.json")
    frozen = read(v12.REPORT / "cambridge.json")
    if {case["sourceSha256"], archive["sourceSha256"], frozen["photo"]} != {digest(src)}:
        raise ValueError("Wrong photo frame")
    with Image.open(src) as f:
        im = f.convert("RGB")
    refs = {k: marks(archive["lines"], k) for k in model.parent.KINDS}
    result, before, after = compare(
        im,
        Polygon(case["eave"]["ring"], case["eave"]["holes"]),
        case["gsd"],
        refs,
        False,
        None,
        frozen["after"],
    )
    saved = frozen["savedScene"]
    directory = Path("data/scenes") / saved["scene"]
    scene = read(directory / "latest.json")
    if scene["image_sha256"] != case["sourceFullSha256"]:
        raise ValueError("Saved scene frame changed")
    obj = next(o for o in scene["objects"] if o["id"] == saved["object"])
    x, y, *_ = case["sourceCrop"]
    full_refs = {k: (np.asarray(p).reshape(-1, 2, 2) + [x, y]).tolist() for k, p in refs.items()}
    live, _, live_out = compare(
        network.read_source(directory, scene),
        Polygon(obj["ring"], obj.get("holes") or []),
        network.grid(scene)[1],
        full_refs,
        False,
        None,
        saved["after"],
    )
    atomic_json(
        REPORT / "cambridge.json",
        dict(
            registration=digest(model.REGISTRATION),
            photo=digest(src),
            signed=False,
            source=archive["provenance"],
            gsd=case["gsd"],
            metrics=result,
            before=before,
            after=after,
            savedScene=dict(id=scene["id"], object=obj["id"], metrics=live, after=live_out),
        ),
    )
    print("archived crossbar review", result["review"], flush=True)


def area(job):
    cv2.setNumThreads(1)
    raw = model.parent.REGISTRATION.read_bytes()
    card = model.registered(model.REGISTRATION.read_bytes(), raw)
    _, w = model.parent.registered(raw)
    country = "Bern" if job[1].endswith("bern") else "Christchurch"
    results = []
    ctrl = Counter()
    for uid, img, roof, g, refs, cls in cases(job):
        out, base, _ = compare(img, roof, g, refs, cls is None, cls)
        results.append(dict(id=str(uid), region=country, **out))
        # The additional Swiss survey also supplies measured positive/negative stress tests.
        if job[1] == "independent-bern" and roof.is_valid:
            frame = model.Aerial(img, roof, g)
            for pair, label in augmented(frame, refs, w, uid, base["reviewCrests"]["lines"]):
                deleted = model.decisions([pair], card)
                ctrl["surveyed"] += 1
                ctrl["surveyedRemoved"] += int(pair[1]["id"] in deleted)
                ctrl["partial"] += int(label == 0)
                ctrl["partialRemoved"] += int(label == 0 and "inserted" in deleted)
                ctrl["falseInserted"] += int(label == 1)
                ctrl["falseRemoved"] += int(label == 1 and "inserted" in deleted)
    print(job[0], len(results), flush=True)
    return results, ctrl


def regional(workers):
    REPORT.mkdir(parents=True, exist_ok=True)
    dev = read(WORK / "development.json")
    used = {tuple(i) for split in dev.values() for i in split}
    with ProcessPoolExecutor(workers) as pool:
        for name in ("regression", "additional"):
            prior = read(v12.REPORT / (name + ".json"))
            per_roof = v12.REPORT / (name + "-roofs.json.gz")
            if digest(per_roof) != prior["perRoofSha256"]:
                raise ValueError("Historical benchmark changed")
            known = {
                (r["region"], r["id"]): r
                for r in json.loads(gzip.decompress(per_roof.read_bytes()))
            }
            results = list(pool.map(area, prior["areas"]))
            rows = [r for chunk, _ in results for r in chunk]
            ids = {(r["region"], r["id"]) for r in rows}
            if len(rows) != len(ids) or ids != set(known) or used & ids:
                raise ValueError("Changed or overlapping benchmark roofs")
            used.update(ids)
            for r in rows:
                old = known[(r["region"], r["id"])]
                for tier in ("automatic", "review"):
                    for k, v in old[tier]["ridge"]["after"].items():
                        measure = r[tier]["before"]
                        if k in measure and abs(measure[k] - v) > 1e-4:
                            raise ValueError("v12 did not reproduce")
            record = dict(
                registration=digest(model.REGISTRATION),
                roofs=len(rows),
                totals=totals(rows),
                byRegion={
                    k: totals([r for r in rows if r["region"] == k])
                    for k in ("Bern", "Christchurch")
                },
                areas=prior["areas"],
                controls=dict(sum((c for _, c in results), Counter())),
                changedRoofs=[
                    r for r in rows if r["automatic"]["removed"] or r["review"]["removed"]
                ],
            )
            atomic_json(REPORT / (name + ".json"), record)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("local", "regional"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    local() if args.action == "local" else regional(args.workers)
