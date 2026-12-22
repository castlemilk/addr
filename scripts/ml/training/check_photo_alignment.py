"""Attach an independent photo assessment to a frozen run without revising its scores.

A pass only means that this extra visual check found no reason to hold the example.
It cannot grant training eligibility or make a human review decision.
"""

import csv
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, from_wkt, union_all
from shapely.affinity import translate

from .. import roof_photo_alignment as optical
from . import freeze_cover_spans as frozen
from . import shadow_eave_reference as levels
from .reserve_cover_spans import ROOT, digest, read

OUT = Path("docs/roof-model-loops/photo-alignment")
SCRATCH = Path(".run/roof-model-loop/photo-alignment")
PARENT = "da1c9901a0d4b911f865d4496295609645ea399e9dd7315c689aae40b69f61b5"
G = frozen.data.G
MODES = ("before", "combined", "review")


def verify_parent():
    if digest(frozen.LOCK) != PARENT or read(frozen.OUT / "results.json")["stamp"] != PARENT:
        raise ValueError("Wrong attachment cohort")
    frozen.verify()


def save(path, content):
    blob = json.dumps(content, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if path.exists():
        if path.read_text() != blob:
            raise ValueError(f"Different saved assessment {path}")
        return
    path.write_text(blob)


def identity():
    return dict(
        parent=PARENT,
        photometry=digest(Path(optical.__file__)),
        driver=digest(Path(__file__)),
        sampler=digest(Path(optical.samples.__code__.co_filename)),
        source=digest(Path(levels.__file__)),
        scores=digest(frozen.OUT / "scores.csv"),
    )


def upper_level(raw, footprint):
    """Recover the source level at the same registration as the supplied intact footprint."""
    stack = levels.surface(raw, np.zeros(2), G)
    if len(stack) == 1:
        return None
    top = stack[0][2].simplify(0.12 / G)
    rest = union_all([x[2] for x in stack[1:]]).difference(stack[0][2])
    both = top.union(rest)
    off = np.asarray(footprint.bounds[:2]) - np.asarray(both.bounds[:2])
    if translate(both, *off).symmetric_difference(footprint).area * G * G > 0.01:
        raise ValueError("Survey stack is not the same registered roof")
    return translate(top, *off)


def protect(p, check, near):
    """Never present a new mapped encroachment as a corrected drawing."""
    if check["proposal"] is not None:
        shape = Polygon(check["proposal"])
        if not shape.is_valid or any(
            shape.difference(p).intersection(q).area * G**2 > 0.01 for q in near
        ):
            for edge in check["edges"]:
                edge["after"] = edge["supported"]
            return dict(
                check,
                proposal=None,
                correction=None,
                shift=[0, 0],
                after=check["before"],
                status="review",
                reason="neighbour conflict",
            )
    return check


def assessment(p, rgb, near=()):
    return protect(p, optical.assess(rgb, p, G), near)


def check_sheet(job):
    j, offset = job
    cv2.setNumThreads(1)
    group, tile, _, site, _ = j
    raw, near, folder = frozen.data.inputs(j)
    stack_path = ROOT / site / (tile + ".roofs.json")
    mesh = dict(read(stack_path))
    saved = read(frozen.OUT / (group + ".json"))
    records = []
    checks = {}
    for i, a in enumerate(raw, offset):
        uid = a["uid"]
        v = saved[i]
        if v["uid"] != uid or tile != v["tile"]:
            raise ValueError("Wrong prediction")
        first = uid not in checks
        if first:
            photo = frozen.old.baseline.photo(a, folder)
            if hashlib.sha256(photo.tobytes()).hexdigest() != a["sha"]:
                raise ValueError("Mismatched image")
            checks[uid] = (photo, {}, a["sha"])
        rgb, lookup, sha = checks[uid]
        if sha != a["sha"]:
            raise ValueError("Inconsistent capture")

        def inspect(poly, cache=lookup, rgb=rgb, neighbours=near[uid]):
            key = poly.wkb
            if key not in cache:
                cache[key] = assessment(poly, rgb, neighbours)
            return cache[key]

        p = from_wkt(a["p"])
        base = inspect(p)
        main = None
        # The source orders a complete control before its optional damaged copy.
        # This separate source audit never supplies geometry to a model drawing.
        if first:
            top = upper_level(mesh[uid], p)
            if top is not None:
                main = dict(ring=np.asarray(top.exterior.coords).tolist(), check=inspect(top))
        views = {}
        for m in MODES:
            action = v["actions"][m]
            q = None if action == "gap" else v[m] if action == "add" else v["prior"]
            views[m] = inspect(Polygon(q["outline"])) if q else base
        records.append(
            dict(
                group=group,
                index=i,
                uid=uid,
                sha=sha,
                tile=tile,
                site=site,
                input=base,
                upper=main,
                views=views,
            )
        )
    return records, digest(stack_path)


def sources():
    result = []
    for g in frozen.GROUPS:
        offset = 0
        for j in frozen.jobs(g):
            result.append((j, offset))
            offset += len(read(ROOT / (j[1] + "-inputs.json"))["items"])
        if offset != len(read(frozen.OUT / (g + ".json"))):
            raise ValueError("Unpaired trials")
    return result


def prepare():
    verify_parent()
    if (OUT / "locked.json").exists():
        raise ValueError("Check already frozen")
    receipts = {}
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for records, sha in pool.map(check_sheet, sources()):
            t = records[0]["tile"]
            print(
                t, len(records), dict(Counter(r["input"]["status"] for r in records)), flush=True
            )
            receipts[t] = sha
            rows.extend(records)
    save(OUT / "checks.json", rows)
    save(
        OUT / "locked.json", dict(identity(), meshes=receipts, checks=digest(OUT / "checks.json"))
    )


def verify():
    verify_parent()
    seal = read(OUT / "locked.json")
    meshes = {j[1]: digest(ROOT / j[3] / (j[1] + ".roofs.json")) for j, _ in sources()}
    if seal != dict(identity(), meshes=meshes, checks=digest(OUT / "checks.json")):
        raise ValueError("Changed photo check")


def rows():
    verify()
    with (frozen.OUT / "scores.csv").open() as f:
        table = list(csv.DictReader(f))
    controls = {}
    for row, score in zip(read(OUT / "checks.json"), table, strict=True):
        uid = row["uid"]
        if (row["group"], row["index"], uid, row["tile"]) != (
            score["group"],
            int(score["index"]),
            score["uid"],
            score["tile"],
        ):
            raise ValueError("Bad score pairing")
        if score["kind"] == "intact":
            if uid in controls:
                raise ValueError("Repeated control")
            controls[uid] = row
        control = controls[uid]
        if row["sha"] != control["sha"]:
            raise ValueError("Different photo")
        survey = control["input"]
        top = control["upper"]
        # A second level may disagree with the main roof despite a supported union.
        hold = survey["status"] != "supported" or (top and top["check"]["status"] != "supported")
        yield row, score, survey, top, bool(hold)


def score():
    totals = {}
    data = []
    for r, s, ref, top, hold in rows():
        g = r["group"]
        q = totals.setdefault(
            g, dict(source=Counter(), drawings=Counter(), exact=Counter(), hold=0, trialCount=0)
        )
        q["trialCount"] += 1
        final = r["views"]["combined"]
        if s["kind"] == "intact":
            q["source"][ref["status"]] += 1
            q["hold"] += int(hold)
        q["drawings"][final["status"]] += 1
        if float(s["combined_iou"]) >= 1 - 1e-8:
            q["exact"][final["status"]] += 1
        data.append(
            dict(
                uid=r["uid"],
                kind=s["kind"],
                group=g,
                index=r["index"],
                tile=r["tile"],
                sha=r["sha"],
                surveyIou=s["combined_iou"],
                photo=final["status"],
                source=ref["status"],
                main=top["check"]["status"] if top else ref["status"],
                sourceHold=hold,
                reason=final["reason"],
                flaggedEdges=" ".join(
                    str(i + 1) for i, e in enumerate(final["edges"]) if e["mismatch"]
                ),
                edgeM=(final.get("correction") or {}).get("normalM", ""),
                proposedPixels=json.dumps(final["proposal"], separators=(",", ":"))
                if final["proposal"]
                else "",
                dxM=final["shift"][0] if final["status"] == "offset" else "",
                dyM=final["shift"][1] if final["status"] == "offset" else "",
                sides=final.get("before", {}).get("sides"),
                suggestedSides=final.get("after", {}).get("sides"),
            )
        )
    path = OUT / "queue.csv"
    if path.exists():
        with path.open() as f:
            for a, b in zip(csv.DictReader(f), data, strict=True):
                if a != {k: str(v) if v is not None else "" for k, v in b.items()}:
                    raise ValueError("Changed review queue")
    else:
        with path.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    save(OUT / "totals.json", totals)
    print(json.dumps(totals))


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        prepare()
    elif sys.argv[1:]:
        raise SystemExit("Expected freeze or no arguments for replay")
    score()
