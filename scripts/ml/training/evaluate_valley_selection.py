"""Seal the automatic drawings, then score the signed local edits and independent Swiss surveys."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import canopy_eave_continuation
from .. import first_valley_junctions as first
from .. import roof_valley_selection as model
from . import first_valley_sources as data
from . import score_wider_valleys as judge
from .first_valley_replay import evaluation
from .flat_square_layouts import surveyed
from .train_valley_selection import OUT, WORK
from .validate_first_valley import BELL, GREEN, inference_fingerprints
from .validate_valley_geographies import compact, digest, read, write

FROZEN = WORK / "drawings"


def fingerprint():
    return {
        **inference_fingerprints(),
        **{
            Path(f).name: digest(Path(f))
            for f in (
                model.__file__,
                canopy_eave_continuation.__file__,
                model.MODEL.with_suffix(".json"),
            )
        },
    }


def draw(job, *, successor=None, folder=FROZEN):
    r, partition = job
    uid = r["id"]
    g = r["metresPerPixel"]
    prior = read(data.WORK / "graphs" / partition / (uid + ".json"))
    photo = Path(r["image"]["path"])
    if prior["photo"] != r["image"]["sha256"] or digest(photo) != prior["photo"]:
        raise ValueError("Frame changed on " + uid)
    parent = prior["graph"]
    roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    with Image.open(photo) as source:
        im = source.convert("RGB")
        bank = None
        if partition == "test" and first.eligible(parent, roof, g):
            with (
                np.load(data.WORK / "bank/test" / (uid + ".npz")) as d,
                np.load(data.WORK / "midspan/test" / (uid + ".npz")) as mid,
            ):
                bank = {**dict(d), **dict(mid)}
        if partition == "confirmation" and first.eligible(parent, roof, g):
            bank = first.observations(im, first.active(roof, parent), g)
        if bank is not None:
            card, *heads = first.registered()
            prev = first.drawing(parent, first.active(roof, parent), g, bank, card, heads)
        else:
            prev = parent
        before = compact(prev)
        if partition == "test":
            frozen = read(data.WORK / "predictions" / (uid + ".json"))
            if frozen["photo"] != prior["photo"] or before != frozen["after"]:
                raise ValueError("Parent replay differs on " + uid)
        final = model.drawing(parent, im, roof, g, bank)
        after = compact(final)
        if before["lines"] != after["lines"][: len(before["lines"])]:
            raise ValueError("Earlier lines changed on " + uid)
        if successor:
            archived = read(FROZEN / (uid + ".json"))
            if archived["sha"] != prior["photo"] or archived["after"] != after:
                raise ValueError("Valley selection replay changed on " + uid)
            before = after
            diagnostics = {}
            final = successor(final, im, roof, g, diagnostics=diagnostics)
            after = compact(final)
    boundary = final.get("canopyEave")
    if boundary:
        old = first.active(roof, parent)
        revised = Polygon(boundary["ring"], boundary["holes"])
        from shapely.geometry import Point

        boundary = dict(
            boundary,
            inferredPastOldM=round(Point(boundary["apex"]).distance(old) * g, 4),
            oldAreaM2=round(old.area * g * g, 3),
            newAreaM2=round(revised.area * g * g, 3),
        )
    payload = dict(
        id=uid,
        sha=prior["photo"],
        partition=partition,
        g=g,
        region=r["region"],
        before=before,
        after=after,
        decision=final.get("firstValleyJunction", {}),
        changes=final.get("valleySelection", {}).get("added", []),
        boundary=boundary,
    )
    if successor:
        result = final.get("valleyForks", {})
        payload.update(
            changes=result.get("added", []),
            replaced=result.get("replaced", []),
            diagnostics=diagnostics,
        )
    file = folder / (uid + ".json")
    write(file, payload)
    return uid, digest(file)


def run():
    FROZEN.mkdir(exist_ok=True, parents=True)
    panel = [(r, "test") for r, _ in evaluation()]
    confirmation = read(data.WORK / "confirmation/roster.json")
    tasks = panel + [(r, "confirmation") for r in confirmation]
    if len({r["id"] for r, _ in tasks}) != len(tasks):
        raise ValueError("Duplicate frame")
    oldseal = read(data.WORK / "predictions/seal.json")
    for r, _ in panel:
        uid = r["id"]
        if digest(data.WORK / "predictions" / (uid + ".json")) != oldseal["drawings"][uid]:
            raise ValueError("Changed archived baseline")
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        files = dict(pool.map(draw, tasks, chunksize=3))
    write(FROZEN / "seal.json", dict(code=fingerprint(), drawings=files))
    print("Frozen", len(files), "drawings", flush=True)


def score(
    *,
    folder=FROZEN,
    output=OUT,
    baseline=data.OUT,
    mode="selectedvalleys",
    verify=fingerprint,
    supplement=None,
):
    seal = read(folder / "seal.json")
    if seal["code"] != verify():
        raise ValueError("Inference changed after freeze")
    parent = baseline / "cases.jsonl.gz"
    comparison = read(baseline / "comparison.json")
    if digest(parent) != comparison["casesSha256"]:
        raise ValueError("Reference archive changed")
    with gzip.open(parent, "rt") as f:
        public = {c["id"]: c for c in map(json.loads, f)}
    signed = judge.local_answers()
    rows = []
    groups = defaultdict(list)
    for uid, sha in seal["drawings"].items():
        file = folder / (uid + ".json")
        if digest(file) != sha:
            raise ValueError("Changed frozen drawing")
        pred = read(file)
        g = pred["g"]
        if uid in public:
            c = public[uid]
            if c["sha"] != pred["sha"]:
                raise ValueError("Different reference photo")
            answers, complete = signed.get(
                uid,
                (dict(valley=(np.asarray(c["reference"]) * g).tolist(), ridge=[], hip=[]), True),
            )
            case = dict(c)
        else:
            answers, _, _, _ = surveyed(
                dict(id=uid, g=g), data.WORK / "confirmation" / pred["region"]
            )
            complete = True
            case = dict(id=uid, group="confirmation")
        for arm in ("before", "after"):
            armdata = pred[arm].copy()
            armdata.pop("eave", None)
            lines = judge.metric_lines([v for v in armdata["lines"] if v["kind"] == "valley"], g)
            armdata["score"] = judge.score(answers, lines, complete)
            case[arm] = armdata
        if uid in public and case["before"] != public[uid]["after"]:
            raise ValueError("Changed scored baseline")
        dec = pred["decision"]
        case.update(
            changes=pred["changes"],
            boundary=pred["boundary"],
            suggestions=dec.get("review", []),
            nomination=dec.get("nomination"),
            crestPair=dec.get("crestPair"),
        )
        nomination = case["nomination"]
        case["withNomination"] = dict(
            score=judge.score(
                answers,
                lines + judge.metric_lines([nomination], g) if nomination else lines,
                complete,
            )
        )
        case["additionalReviewMatches"] = (
            case["withNomination"]["score"]["matches"] - case["after"]["score"]["matches"]
        )
        groups[case["group"]].append(case)
        if supplement:
            supplement(case, pred, answers, complete, groups)
        if uid in public:
            rows.append(case)
        if uid in (GREEN, BELL, "edit-" + GREEN):
            groups[uid].append(case)
    metrics = {}
    for k, rr in groups.items():
        group = dict(
            roofs=len(rr),
            changed=sum(bool(c["changes"]) for c in rr),
            boundaries=sum(bool(c["boundary"]) for c in rr),
        )
        for a in ("before", "after"):
            agg = Counter()
            for c in rr:
                agg.update({k: v for k, v in c[a]["score"].items() if k != "matchIndices"})
            group[a] = {k: round(v, 4) for k, v in agg.items()}
        metrics[k] = group
        print(k, group, flush=True)
    old_confirm = (
        comparison["groups"]["confirmation"]["after"]
        if "confirmation" in comparison["groups"]
        else read(baseline / "confirmation.json")["after"]
    )
    if any(abs(metrics["confirmation"]["before"][k] - v) > 0.001 for k, v in old_confirm.items()):
        raise ValueError("Independent baseline changed")
    raw = "".join(json.dumps(c, allow_nan=False, separators=(",", ":")) + "\n" for c in rows)
    (output / "cases.jsonl.gz").write_bytes(gzip.compress(raw.encode(), mtime=0))
    judge.write_register(rows, destination=output, mode=mode)
    write(
        output / "comparison.json",
        dict(
            groups=metrics,
            seal=digest(folder / "seal.json"),
            casesSha256=digest(output / "cases.jsonl.gz"),
            model=seal["code"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("draw", "score"))
    cv2.setNumThreads(1)
    if p.parse_args().stage == "draw":
        run()
    else:
        score()
