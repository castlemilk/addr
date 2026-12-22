"""Replay the two full drawings on signed local roofs and the physically disjoint regional tests."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_parallel_folds as model
from .. import scene_roof_network as scenes
from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from .evaluate_roof_crests import marks, read
from .evaluate_valley_network import layers
from .fit_parallel_folds import controls
from .fit_valley_network import WORK as DEV
from .fit_valley_network import case_keys
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import BASE, REPORT, areas, compressed, records, saved
from .score_parallel_folds import scored, table_counts


def release():
    return model.registered(model.REGISTRATION.read_bytes(), model.parent.REGISTRATION.read_bytes())


def inspect_edits(prior, new):
    dropped = {r["withdrawn"] for r in new["parallelResolutions"]}
    if (
        len(dropped) != len(new["parallelResolutions"])
        or dropped & {r["kept"] for r in new["parallelResolutions"]}
        or not dropped <= {r["id"] for r in prior["lines"] if r.get("source") in model.SOURCES}
        or new["lines"] != [r for r in prior["lines"] if r["id"] not in dropped]
        or prior["apexes"] != new["apexes"]
    ):
        raise ValueError("Drawn folds differ from the recorded parallel decisions")


def grade(before, after, refs, roof, g, complete, classify):
    cache = {}
    out = {}
    for t, old in layers(before).items():
        new = layers(after)[t]
        inspect_edits(old, new)
        initial = scored(refs, old["lines"], roof, g, complete, classify, cache)
        final = scored(refs, new["lines"], roof, g, complete, classify, cache)
        out[t] = {
            k: dict(
                before=initial[k][0],
                after=final[k][0],
                lost=sorted(initial[k][1] - final[k][1]),
                gained=sorted(final[k][1] - initial[k][1]),
            )
            for k in model.KINDS
        }
        out[t]["withdrawals"] = new["parallelResolutions"]
        out[t]["closePairs"] = {
            s: sum(1 for _ in model.bands(layer, g))
            for s, layer in (("before", old), ("after", new))
        }
    return out


def verify_valleys(current, earlier):
    for t in ("automatic", "review"):
        for k, v in earlier[t]["after"].items():
            b = current[t]["valley"]["before"]
            if k in b and abs(v - b[k]) > 0.00011:
                raise ValueError(f"Previous {t} valley score {k} changed")


def summary(rows):
    totals = table_counts(rows)
    for t, which in totals.items():
        which["closePairs"] = {
            s: sum(r[t]["closePairs"][s] for r in rows) for s in ("before", "after")
        }
        decisions = [a for r in rows for a in r[t]["withdrawals"]]
        which["withdrawnByEvidence"] = dict(Counter(a["evidence"] for a in decisions))
        which["lostMatches"] = {k: sum(len(r[t][k]["lost"]) for r in rows) for k in model.KINDS}
        which["gainedMatches"] = {k: sum(len(r[t][k]["gained"]) for r in rows) for k in model.KINDS}
    return totals


def local():
    card, weights = release()
    signed = read(BASE / "human-edits.json")
    if signed["registration"] != digest(model.parent.REGISTRATION):
        raise ValueError("Previous signed release changed")
    oldrows = {r["object"]: r for r in signed["roofs"]}
    rows = []
    for record, scene, obj, labels, complete, photo in human_cases(Path("data")):
        old = oldrows[obj["id"]]
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        g = scenes.grid(scene)[1]
        before = model.parent.predict(photo, roof, g)
        if (scene["image_sha256"], record["reviewSha256"], before) != (
            old["source"],
            old["signed"],
            old["after"],
        ):
            raise ValueError("Human drawing, photo or previous model changed")
        refs = {
            k: [
                (np.c_[p, [1, 1]] @ np.asarray(scene["meters_to_pixel"])).tolist()
                for tag, p in labels
                if tag == k
            ]
            for k in model.KINDS
        }
        after = model.refine(photo, roof, g, before, card, weights)
        result = grade(before, after, refs, roof, g, complete, None)
        verify_valleys(result, old)
        rows.append(
            dict(
                address=old["address"],
                scene=scene["id"],
                object=obj["id"],
                source=old["source"],
                signed=old["signed"],
                complete=complete,
                gsd=g,
                refs=refs,
                before=before,
                after=after,
                **result,
            )
        )
    if len(rows) != len(oldrows):
        raise ValueError("Missing signed roof")
    atomic_json(
        REPORT / "human-edits.json",
        dict(registration=digest(model.REGISTRATION), roofs=rows, totals=summary(rows)),
    )
    old = read(BASE / "cambridge.json")
    ctx = read(BASE.parent / "cambridge-hips/detector-input.json")
    src = BASE.parent / "cambridge-hips/original.png"
    archive = read(BASE.parent / "cambridge-network/historical-marks.json")
    if digest(src) != old["source"] or archive["sourceSha256"] != old["source"]:
        raise ValueError("Archived Cambridge photo changed")
    roof = Polygon(ctx["eave"]["ring"], ctx["eave"]["holes"])
    g = ctx["gsd"]
    refs = {k: marks(archive["lines"], k) for k in model.KINDS}
    with Image.open(src) as im:
        photo = im.convert("RGB")
        before = model.parent.predict(photo, roof, g)
        if before != old["after"]:
            raise ValueError("Archived previous drawing changed")
        after = model.refine(photo, roof, g, before, card, weights)
    result = grade(before, after, refs, roof, g, False, None)
    verify_valleys(result, old)
    atomic_json(
        REPORT / "cambridge.json",
        dict(
            registration=digest(model.REGISTRATION),
            source=old["source"],
            provenance=old["provenance"],
            refs=refs,
            before=before,
            after=after,
            **result,
        ),
    )
    print(
        "Signed results",
        [(r["address"], r["review"]["closePairs"], len(r["review"]["withdrawals"])) for r in rows],
        flush=True,
    )


def region(arg):
    cv2.setNumThreads(1)
    split, job = arg
    card, weights = release()
    result = []
    for uid, photo, roof, g, refs, clf, old in records(split, job):
        new = model.refine(photo, roof, g, old, card, weights)
        n, damaged = 0, 0
        if clf is None:
            frame = model.Aerial(photo, roof, g)
            graph, pairs, real = controls(frame, refs)
            check = model.resolve(graph, pairs, model.rate(pairs, weights), card["policy"])
            lost = {d["withdrawn"] for d in check["parallelResolutions"]}
            gone = {i for i, r in enumerate(graph["lines"]) if r["id"] in lost}
            n = len(real)
            damaged = sum(i in gone or j in gone for i, j in real)
        city, identity = case_keys(job, [uid])[0]
        result.append(
            dict(
                id=identity,
                region=city,
                area=job,
                split=split,
                surveyNeighbours=n,
                damagedNeighbours=damaged,
                **grade(old, new, refs, roof, g, clf is None, clf),
            )
        )
    print(split, job[0], len(result), flush=True)
    return result


def regional(workers):
    sha = digest(model.REGISTRATION)
    prev = read(BASE / "held-out.json")
    source = BASE / "held-out-roofs.json.gz"
    if prev["registration"] != digest(model.parent.REGISTRATION) or prev["perRoofSha256"] != digest(
        source
    ):
        raise ValueError("Regional reference or baseline changed")
    old = {(r["region"], r["id"]): r for r in saved(source)}
    dev = {tuple(k) for v in read(DEV / "dev-ids.json").values() for k in v}
    jobs = [(s, j) for s in prev["sets"] for j in areas(s)]
    with ProcessPoolExecutor(workers) as p:
        rows = [r for a in p.map(region, jobs) for r in a]
    for r in rows:
        key = (r["region"], r["id"])
        earlier = old.pop(key)
        if key in dev or earlier["split"] != r["split"] or earlier["area"] != r["area"]:
            raise ValueError("Test roof repeated or changed")
        verify_valleys(r, earlier)
    if old or sha != digest(model.REGISTRATION):
        raise ValueError("Incomplete replay or model changed")
    ledger = REPORT / "held-out-roofs.json.gz"
    compressed(ledger, rows)
    result = dict(
        registration=sha,
        roofs=len(rows),
        previousLedger=prev["perRoofSha256"],
        ledger=digest(ledger),
        totals=summary(rows),
        surveyedNeighbours=sum(r["surveyNeighbours"] for r in rows),
        damagedNeighbours=sum(r["damagedNeighbours"] for r in rows),
    )
    for key in ("region", "split"):
        result[key] = {
            v: summary([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})
        }
    atomic_json(REPORT / "held-out.json", result)
    print(
        "Held-out review",
        result["totals"]["review"]["closePairs"],
        "survey neighbour pairs",
        result["surveyedNeighbours"],
        "lost",
        result["damagedNeighbours"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("local", "regional"))
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    REPORT.mkdir(exist_ok=True, parents=True)
    if args.action == "local":
        local()
    else:
        regional(args.workers)
