"""Replay frozen wing ridge weights on human drawings, the regional benchmark and additional survey areas."""

import argparse
import gzip
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_ridge_spans as model
from .. import scene_roof_network as network
from ..evaluate_valleys import human_cases
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import confirm_crest_edits as confirmation
from . import edit_crest_weights as prior
from . import valley_review_confirmation as sources
from .edit_wing_ridges import REPORT, WORK, parent_engine
from .evaluate_roof_crests import marks, metric_coords, read, score, summarize
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs, roof_cases


def review_evidence(refs, lines, g, complete, classify):
    ridges = [r for r in lines if r["kind"] == "ridge"]
    added = [i for i, r in enumerate(ridges) if r.get("source") == "learnedWingRidge"]
    pairs = line_match_pairs(
        metric_coords(refs["ridge"], g), metric_coords([r["points"] for r in ridges], g)
    )
    used = {i for _, i in pairs}
    extra = [ridges[i]["points"] for i in added if i not in used]
    out = Counter(drawn=len(added), matched=len(added) - len(extra), unmatched=len(extra))
    if complete:
        out["outsideSurveyTolerance"] = len(extra)
    elif classify is not None:
        labels = classify(extra)
        for name, k in (
            ("laserRidge", 1),
            ("laserHip", 2),
            ("laserValley", 3),
            ("laserPlane", 0),
            ("insufficientHeight", -1),
        ):
            out[name] = int(np.count_nonzero(labels == k))
    else:
        alternatives = refs.get("hip", []) + refs.get("valley", [])
        out["matchesAnotherHumanType"] = len(
            line_match_pairs(metric_coords(alternatives, g), metric_coords(extra, g))
        )
        out["needsHumanCheck"] = len(extra) - out["matchesAnotherHumanType"]
    return dict(out)


def measure(photo, roof, g, refs, complete, classify, *, control=False):
    card, weights = model.registered(model.REGISTRATION.read_bytes())
    base = model.parent.predict(photo, roof, g)
    evidence = model.evidence(photo, roof, g, parent_engine(), base)
    ranked = model.scored(evidence, weights)
    drawing = model.projected(photo, roof, g, base, ranked, card, weights)

    def ridge(lines):
        return {"ridge": score(refs, lines, [], g, complete, classify)["ridge"]}

    results = {}
    for tier, previous, edited in (
        ("automatic", base, drawing),
        ("review", base["reviewCrests"], drawing["reviewCrests"]),
    ):
        if previous["apexes"] != edited["apexes"] or [
            r for r in previous["lines"] if r["kind"] != "ridge"
        ] != [r for r in edited["lines"] if r["kind"] != "ridge"]:
            raise ValueError("A protected hip, valley or summit changed")
        if len({r["id"] for r in edited["lines"]}) != len(edited["lines"]):
            raise ValueError("Duplicated line ID")
        results[tier] = dict(previous=ridge(previous["lines"]), edited=ridge(edited["lines"]))
    results["reviewProposals"] = review_evidence(
        refs, drawing["reviewCrests"]["lines"], g, complete, classify
    )
    if control:
        # Isolate the 28 changed image coefficients. Everything else, including bias and
        # geometry, is identical in the two arms of this sensitivity check.
        parent_params = model.parent.deployed(model.parent.REGISTRATION.read_bytes())[1]
        orig = {**weights, "weight": weights["weight"].copy()}
        orig["weight"][:28] = parent_params["head"][0]
        restored = model.projected(photo, roof, g, base, model.scored(evidence, orig), card, orig)
        results["reviewFilterControl"] = dict(
            previous=ridge(restored["reviewCrests"]["lines"]), edited=results["review"]["edited"]
        )
    return results, base, drawing


def stats(rows):
    out = {
        tier: summarize([r[tier] for r in rows if tier in r])
        for tier in ("automatic", "review", "reviewFilterControl")
        if any(tier in r for r in rows)
    }
    count = Counter()
    for row in rows:
        count.update(row["reviewProposals"])
    return {**out, "reviewProposals": dict(count)}


def area(job):
    region, key, held = job
    cv2.setNumThreads(1)
    cases = (
        confirmation.cases(region, key)
        if held
        else (
            (uid, im, poly, g, refs, fn)
            for uid, im, poly, g, refs, _, fn in roof_cases(
                (key, "v7-bern" if region == "Bern" else "v7-nz")
            )
        )
    )
    out = []
    for uid, photo, roof, g, refs, classify in cases:
        import hashlib

        ctrl = int.from_bytes(hashlib.sha256(str(uid).encode()).digest()[:4], "big") % 8 == 0
        result, _, _ = measure(photo, roof, g, refs, region == "Bern", classify, control=ctrl)
        out.append(dict(region=region, area=key, id=str(uid), **result))
    print(region, key, len(out), flush=True)
    return out


def header():
    return dict(
        checkpointSha256=read(model.REGISTRATION)["checkpointSha256"],
        registrationSha256=digest(model.REGISTRATION),
    )


def regional(workers):
    fixed = [
        ("Bern" if tag.endswith("bern") else "Christchurch", key, False)
        for key, tag in jobs("test")
    ]
    additional = [
        (region, area, True)
        for region, p, group, stop in (
            ("Bern", sources.SEALED_SWISS, "tiles", 3),
            ("Christchurch", sources.SEALED_LINZ, "windows", 4),
        )
        for area in sorted(read(p)[group])[2:stop]
    ]
    with ProcessPoolExecutor(workers) as pool:
        groups = list(pool.map(area, fixed + additional))
    official = json.loads(gzip.decompress((prior.REPORT / "per-roof.json.gz").read_bytes()))
    before = {(r["country"], r["id"]): r for r in official}
    known = set(map(tuple, read(WORK / "development-ids.json")))
    known.update(("Bern", uid) for uid in read(WORK / "position.json")["surveyedTrainingRoofs"])
    # Exclude also the development and confirmation roofs of the inherited encoder.
    for split in ("train", "validation"):
        for f in (prior.WORK / split).glob("*.npz"):
            with np.load(f, allow_pickle=False) as z:
                known.update(
                    ("Bern" if f.stem.endswith("-bern") else "Christchurch", str(i))
                    for i in z["ids"]
                )
    used_confirmation = set(
        tuple(key.split("/", 1)) for key in read(prior.REPORT / "confirmation.json")["ids"]
    )
    fixed_ids = set()
    for cohort, rows, areas in (
        ("regression", sum(groups[: len(fixed)], []), fixed),
        ("fresh", sum(groups[len(fixed) :], []), additional),
    ):
        ids = {(r["region"], r["id"]) for r in rows}
        if len(ids) != len(rows) or not ids or ids & (known | used_confirmation | fixed_ids):
            raise ValueError("Duplicate or previously seen evaluation roof")
        if cohort == "regression":
            if ids != set(before):
                raise ValueError("Regional benchmark changed")
            for r in rows:
                b = before[(r["region"], r["id"])]
                for new, old in (("automatic", "edited"), ("review", "review")):
                    if r[new]["previous"]["ridge"] != b[old]["ridge"]:
                        raise ValueError("V10 baseline did not reproduce")
        fixed_ids.update(ids)
        REPORT.mkdir(parents=True, exist_ok=True)
        data = REPORT / (cohort + "-roofs.json.gz")
        tmp = data.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0))
        os.replace(tmp, data)
        atomic_json(
            REPORT / (cohort + ".json"),
            dict(
                **header(),
                roofs=len(rows),
                areas=[j[:2] for j in areas],
                byRegion={
                    k: stats([r for r in rows if r["region"] == k])
                    for k in ("Bern", "Christchurch")
                },
                totals=stats(rows),
                perRoofSha256=digest(data),
            ),
        )
    print("Frozen and fresh held-out comparisons complete", flush=True)


def local():
    REPORT.mkdir(parents=True, exist_ok=True)
    historic = {r["object"]: r for r in read(prior.REPORT / "local.json")["roofs"]}
    rows = []
    for record, scene, obj, labels, checked, photo in human_cases(Path("data")):
        old = historic[obj["id"]]
        if (scene["image_sha256"], record["reviewSha256"], checked) != (
            old["fullPhoto"],
            old["human"],
            old["complete"],
        ):
            raise ValueError("Signed local reference or source image changed")
        frame = np.array(scene["pixel_to_meters"])
        inv = np.linalg.inv(frame[:2])
        refs = {
            k: [((np.array(p) - frame[2]) @ inv).tolist() for kind, p in labels if kind == k]
            for k in ("ridge", "valley", "hip")
        }
        refs["apex"] = None
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        g = network.grid(scene)[1]
        out, _, _ = measure(photo, roof, g, refs, checked, None, control=True)
        if out["automatic"]["previous"]["ridge"] != old["edited"]["ridge"]:
            raise ValueError("Signed roof baseline changed")
        rows.append(
            dict(
                address=old["address"],
                scene=scene["id"],
                object=obj["id"],
                complete=checked,
                photo=old["fullPhoto"],
                human=old["human"],
                **out,
            )
        )
    if len(rows) != len(historic):
        raise ValueError("Missing signed human roof")
    atomic_json(REPORT / "local.json", dict(**header(), roofs=rows, totals=stats(rows)))
    folder = prior.REPORT.parent
    source = folder / "cambridge-hips/original.png"
    case = read(folder / "cambridge-hips/detector-input.json")
    truth = read(folder / "cambridge-network/historical-marks.json")
    if digest(source) != case["sourceSha256"] or digest(source) != truth["sourceSha256"]:
        raise ValueError("Mismatched Cambridge aerial frame")
    refs = {k: marks(truth["lines"], k) for k in ("ridge", "valley", "hip")}
    refs["apex"] = None
    roof = Polygon(case["eave"]["ring"], case["eave"]["holes"])
    g = case["gsd"]
    with Image.open(source) as f:
        photo = f.convert("RGB")
    out, base, drawing = measure(photo, roof, g, refs, False, None, control=True)
    old = read(prior.REPORT / "cambridge.json")
    for tier, key in (("automatic", "edited"), ("review", "review")):
        if out[tier]["previous"]["ridge"] != old[key]["ridge"]:
            raise ValueError("Cambridge baseline changed")
    # Diagnose reach separately from selection. All-candidate coverage is never an accuracy score.
    all_old = model.parent.proposals(photo, roof, g)[0]
    bank = model.evidence(photo, roof, g, parent_engine(), base)
    all_new = bank[0] if bank else []
    ridge = [r for r in truth["lines"] if r["kind"] == "ridge"]
    comparisons = {
        "v10": base,
        "v11": drawing,
        "v10Review": base["reviewCrests"],
        "v11Review": drawing["reviewCrests"],
    }
    measured = metric_coords(refs["ridge"], g)
    individual = []
    for i, r in enumerate(ridge):
        per = {
            "id": r["id"],
            "lengthM": round(float(np.linalg.norm(np.diff(measured[i], axis=0))), 3),
        }
        for name, d in comparisons.items():
            hints = metric_coords(marks(d["lines"], "ridge"), g)
            per[name] = round(coverage([measured[i]], hints)["human"]["matchedM"], 3)
        individual.append(per)
    limits = {}
    for name, bank in (("v10", all_old), ("v11", all_new)):
        metric = metric_coords(bank, g)
        limits[name] = dict(
            candidates=len(bank),
            coveredM=coverage(measured, metric)["human"]["matchedM"],
            matched=len(line_match_pairs(measured, metric)),
        )
    matched = {
        name: [
            ridge[i]["id"]
            for i, _ in line_match_pairs(measured, metric_coords(marks(d["lines"], "ridge"), g))
        ]
        for name, d in comparisons.items()
    }
    atomic_json(
        REPORT / "cambridge.json",
        dict(
            **header(),
            photo=digest(source),
            drawingProvenance=truth["provenance"],
            **out,
            before=base,
            after=drawing,
            reach=limits,
            humanRidgeLengths=individual,
            matchedStrokes=matched,
        ),
    )
    print("Six signed roofs and the archived Cambridge crop scored", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope", choices=("local", "regional"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.scope == "local":
        local()
    else:
        regional(a.workers)
