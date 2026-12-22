"""Freeze first-valley drawings before opening the signed local edits and survey answers."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import union_all
from shapely.geometry import Polygon

from .. import first_valley_junctions as model
from . import first_valley_sources as data
from . import score_wider_valleys as judge
from .first_valley_replay import evaluation
from .terrace_rim_learning import reference_pairs
from .train_paired_valley_junctions import initialise_runtime
from .train_wing_valley_spans import endpoint_gaps
from .validate_valley_geographies import compact, digest, read, write

BELL = "ID_F6D55056-DF12-4816-9B86-657AD1321AC4"
GREEN = "4fa078ff5ac6a8d4"
BANK = data.WORK / "bank/test"
FROZEN = data.WORK / "predictions"


def inference_fingerprints():
    from .. import adjacent_crest_valleys, parallel_roof_bays, valleys_between_crests
    from .validate_valley_geographies import fingerprints

    return {
        **fingerprints(),
        **{
            Path(module.__file__).name: digest(Path(module.__file__))
            for module in (
                model,
                adjacent_crest_valleys,
                parallel_roof_bays,
                valleys_between_crests,
            )
        },
    }


def inputs(task):
    row, parent = task
    uid = row["id"]
    stored = read(data.WORK / "graphs/test" / (uid + ".json"))
    if stored["photo"] != row["image"]["sha256"] or compact(stored["graph"]) != parent:
        raise ValueError("Baseline replay differs for " + uid)
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    return row, stored["graph"], roof, row["metresPerPixel"]


def extract(task):
    row, graph, roof, g = inputs(task)
    if not model.eligible(graph, roof, g):
        return False
    f = Path(row["image"]["path"])
    if digest(f) != row["image"]["sha256"]:
        raise ValueError("Native aerial changed")
    with Image.open(f) as im:
        bank = model.observations(im.convert("RGB"), model.active(roof, graph), g)
    np.savez_compressed(BANK / (row["id"] + ".npz"), **bank)
    return True


def predict(task):
    row, graph, roof, g = inputs(task)
    old = compact(graph)
    uid = row["id"]
    drawn = graph
    if model.eligible(graph, roof, g):
        card, *heads = model.registered()
        with (
            np.load(BANK / (uid + ".npz")) as bank,
            np.load(data.WORK / "midspan/test" / (uid + ".npz")) as mid,
        ):
            drawn = model.drawing(
                graph, model.active(roof, graph), g, {**dict(bank), **dict(mid)}, card, heads
            )
    new = compact(drawn)
    if new["lines"][: len(old["lines"])] != old["lines"] or any(
        drawn.get(k) != graph.get(k)
        for k in ("apexes", "terraceSteps", "roofAttachments", "eaveKeypoints")
    ):
        raise ValueError("Existing physical lines or corners changed on " + uid)
    if old["faces"] != new["faces"]:

        def envelope(q):
            return union_all([Polygon(x["ring"], x.get("holes", [])) for x in q["roofFaces"]])

        if envelope(graph).symmetric_difference(envelope(drawn)).area * g * g > 0.04:
            raise ValueError("Roof extent changed on " + uid)
    write(
        FROZEN / (uid + ".json"),
        dict(
            id=uid,
            photo=row["image"]["sha256"],
            after=new,
            decision=drawn.get("firstValleyJunction", {}),
        ),
    )
    return len(new["lines"]) - len(old["lines"])


def run(stage, workers):
    rs = evaluation()
    folder = BANK if stage == "bank" else FROZEN
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=initialise_runtime) as pool:
        counts = list(pool.map(extract if stage == "bank" else predict, rs))
    print(stage, len(rs), sum(counts), flush=True)
    if stage == "draw":
        write(
            FROZEN / "seal.json",
            dict(
                code=inference_fingerprints(),
                model=digest(model.MODEL.with_suffix(".json")),
                weights=digest(model.MODEL.with_suffix(".npz")),
                drawings={r["id"]: digest(FROZEN / (r["id"] + ".json")) for r, _ in rs},
            ),
        )


def candidate_audit(uid, refs, decision, g):
    file = BANK / (uid + ".npz")
    if not file.exists():
        return []
    card, *heads = model.registered()
    with np.load(file) as bank, np.load(data.WORK / "midspan/test" / (uid + ".npz")) as mid:
        paths, conf, through = model.ranked({**dict(bank), **dict(mid)}, *heads[:-1])
    refs = np.asarray(refs, dtype=float).reshape(-1, 2, 2)
    matches = reference_pairs(paths, refs)
    gaps = endpoint_gaps(paths, refs)
    audit = []
    for j in range(len(refs)):
        indices = np.flatnonzero(matches[:, j])
        record = dict(
            candidateCount=len(indices), lengthM=float(np.linalg.norm(refs[j, 0] - refs[j, 1]))
        )
        if len(indices):
            i = indices[np.argmax(conf[indices])]
            cut = card["policy"][model.POLICIES[int(through[i])]]
            passed = any(
                conf[k] >= card["policy"][model.POLICIES[int(through[k])]] for k in indices
            )
            record.update(
                bestScore=float(conf[i]),
                drawingThreshold=cut,
                aboveThreshold=bool(passed),
                largestEndpointErrorM=float(gaps[i, j]),
                through=bool(through[i]),
                points=(paths[i] / g).tolist(),
            )
        audit.append(record)
    return audit


def totals(cases):
    result = dict(
        roofs=len(cases),
        changed=sum(bool(c["changes"]) for c in cases),
        reviewOnly=sum(bool(c["suggestions"]) for c in cases),
        valleyBearing=sum(bool(c["reference"]) for c in cases),
    )
    for arm in ("before", "after", "withNomination"):
        agg = Counter()
        for c in cases:
            agg.update({k: v for k, v in c[arm]["score"].items() if k != "matchIndices"})
        result[arm] = {k: round(v, 4) for k, v in agg.items()}
    return result


def score():
    rs = evaluation()
    seal = read(FROZEN / "seal.json")
    if seal["model"] != digest(model.MODEL.with_suffix(".json")) or seal["weights"] != digest(
        model.MODEL.with_suffix(".npz")
    ):
        raise ValueError("Registered model changed")
    if seal["code"] != inference_fingerprints():
        raise ValueError("Inference changed after the freeze")
    predictions = {}
    for r, _ in rs:
        uid = r["id"]
        path = FROZEN / (uid + ".json")
        if digest(path) != seal["drawings"][uid]:
            raise ValueError("Unsealed drawing")
        predictions[uid] = read(path)
    # Both local photos are views of the same signed edit. Keep them in separate totals.
    previous = judge.OUT / "cases.jsonl.gz"
    if digest(previous) != read(judge.OUT / "comparison.json")["casesSha256"]:
        raise ValueError("Reference archive changed")
    with gzip.open(previous, "rt") as f:
        public = {c["id"]: c for c in map(json.loads, f) if c["id"] in predictions}
    signed = judge.local_answers()
    out = []
    for row, old in rs:
        uid = row["id"]
        c = public[uid]
        p = predictions[uid]
        g = c["g"]
        if p["photo"] != c["sha"] or {k: v for k, v in old.items() if k != "eave"} != {
            k: v for k, v in c["after"].items() if k != "score"
        }:
            raise ValueError("Baseline comparison differs")
        refs, complete = (
            signed[uid]
            if uid in signed
            else (dict(valley=(np.asarray(c["reference"]) * g).tolist(), ridge=[], hip=[]), True)
        )
        new = p["after"].copy()
        new.pop("eave", None)
        lines = judge.metric_lines([q for q in new["lines"] if q["kind"] == "valley"], g)
        new["score"] = judge.score(refs, lines, complete)
        decision = p["decision"]
        changes = decision.get("added", [])
        review = decision.get("review", [])
        extra = (
            judge.score(refs, lines + judge.metric_lines(review, g), complete)["matches"]
            - new["score"]["matches"]
        )
        updated = dict(
            c,
            before=c["after"],
            after=new,
            changes=changes,
            suggestions=review,
            candidates=decision.get("candidates", 0),
            pairedCheckRan=bool(decision),
            additionalReviewMatches=extra,
        )
        nomination = decision.get("nomination")
        updated["nomination"] = nomination
        updated["crestPair"] = decision.get("crestPair")
        proposed = [*lines, *judge.metric_lines([nomination], g)] if nomination else lines
        updated["withNomination"] = {"score": judge.score(refs, proposed, complete)}
        if uid in (GREEN, BELL):
            updated["candidateAudit"] = candidate_audit(uid, refs["valley"], decision, g)
        if (
            set(updated["before"]["score"]["matchIndices"]) - set(new["score"]["matchIndices"])
            or new["score"]["coveredM"] + 0.001 < updated["before"]["score"]["coveredM"]
        ):
            raise ValueError("Existing valley match or length lost")
        out.append(updated)
    regions = defaultdict(list)
    for c in out:
        regions[c["group"]].append(c)
        if c["group"] == "survey":
            regions[c["region"]].append(c)
        if c["id"] in (GREEN, BELL, "edit-" + GREEN):
            regions[c["id"]].append(c)
    data.OUT.mkdir(parents=True, exist_ok=True)
    packed = b"".join(
        (json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n").encode() for c in out
    )
    (data.OUT / "cases.jsonl.gz").write_bytes(gzip.compress(packed, mtime=0))
    report = dict(
        groups={k: totals(v) for k, v in regions.items()},
        calibration=read(model.MODEL.with_suffix(".json")),
        predictionSeal=digest(FROZEN / "seal.json"),
        casesSha256=digest(data.OUT / "cases.jsonl.gz"),
    )
    write(data.OUT / "comparison.json", report)
    judge.write_register(out, destination=data.OUT, mode="firstvalley")
    for k in ("survey", "signed-fold-test", "signed-original", GREEN, BELL):
        print(k, json.dumps(report["groups"][k]), flush=True)
    for c in out:
        if c["id"] in (GREEN, BELL):
            print(c["name"], json.dumps(c["candidateAudit"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("bank", "draw", "score"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    initialise_runtime()
    if a.stage == "score":
        score()
    else:
        run(a.stage, a.workers)
