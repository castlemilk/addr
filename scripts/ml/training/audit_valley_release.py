"""Audit missing final strokes after scoring. Check again after the face clip."""

import csv
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .evaluate_valley_release import (
    FRESH,
    NOVEL,
    OUT,
    digest,
    fingerprint,
    initialise_runtime,
    model,
    old,
    read,
    write,
)
from .evaluate_valley_release import (
    source as graph_for,
)
from .terrace_rim_learning import reference_pairs


def inspect(job):
    row, refs, missing, sig, part, matched = job
    uid = row["id"]
    source = (old.FRESH if part == "previous" else FRESH) / "graphs" / (uid + ".json")
    if digest(source) != sig or digest(Path(row["image"]["path"])) != row["image"]["sha256"]:
        raise ValueError("Source changed")
    with Image.open(row["image"]["path"]) as im:
        image = im.convert("RGB")
    graph, shape, g = graph_for(part, row, image)
    ok = model.eligible(graph, shape, g)
    parent = model.base.active({**graph, "interiorValleys": None}, shape, g)
    if parent:
        p, x, n = model.base.observe(image, shape, g)
    else:
        p, x, n = model.base.first.EMPTY, None, 0
    targets = np.asarray(refs) * g
    hits = reference_pairs(p, targets)
    card, w = model.registered()
    if n and ok:
        probs, opt = model.evidence(image, g, p, x, w)
        candidates = model.placements(graph, shape, g, p, x, probs, opt)
        available = reference_pairs([q["line"] for q in candidates], targets)
        approved = {q["index"] for _, q in model.ranked(candidates, w, card["cut"])}
    else:
        candidates = []
    out = []
    for j in missing:
        indices = np.flatnonzero(hits[:, j])
        reason = "outside drawing branch"
        if parent:
            reason = "no candidate" if not len(indices) else "protected or mixed"
        best = None
        if len(indices) and ok and n:
            best = int(indices[np.argmax(probs[indices, 1])])
            reason = "placement blocked"
            for i in indices:
                placed = model.place(graph, shape, g, p[i], probs[i, 1])
                if placed is None:
                    continue
                path = np.asarray(placed["lines"][-1]["points"]) * g
                if reference_pairs([path], targets)[0, j]:
                    reason = "weak evidence"
                    break
                reason = "clipped short"
        fitting = [q for i, q in enumerate(candidates) if available[i, j]]
        if fitting:
            reason = "ranked below cut"
            if not any(model.grounded(q) for q in fitting):
                reason = "uncertain stop"
            if any(q["index"] in approved for q in fitting):
                reason = "competing placement"
        out.append(
            dict(
                id=uid,
                branch=graph.get("roofForm", {}).get("family", ""),
                reference=j + 1,
                metres=round(float(np.linalg.norm(targets[j, 1] - targets[j, 0])), 3),
                candidates=len(indices),
                strongest=round(float(probs[best, 1]), 4) if best is not None else "",
                fitted=len(fitting),
                result="matched" if j in matched else reason,
                review="http://127.0.0.1:3008/scenes/photo-review/wider-roof-validation?model=valleyrelease#"
                + uid,
            )
        )
    return out


def audit():
    report = read(OUT / "comparison.json")
    if (
        digest(OUT / "cases.jsonl.gz") != report["casesSha256"]
        or digest(NOVEL / "seal.json") != report["freshSeal"]
        or read(NOVEL / "seal.json")["code"] != fingerprint()
    ):
        raise ValueError("Score the sealed predictions first")
    fresh = {r["id"]: r for r in read(FRESH / "roster.json")}
    inputs = read(FRESH / "graphs/seal.json")["drawings"]
    original = {r["id"]: r for r in read(old.FRESH / "roster.json")}
    original_inputs = read(old.FRESH / "graphs/seal.json")["drawings"]
    targets = []
    jobs = []
    with gzip.open(OUT / "cases.jsonl.gz") as f:
        for case in map(json.loads, f):
            if case.get("previous") and case["newCandidates"]:
                uid = case["id"]
                targets.append(
                    (
                        original[uid],
                        case["reference"],
                        case["newCandidates"],
                        original_inputs[uid],
                        "previous",
                        case["recovered"],
                    )
                )
            if not case.get("fresh") or case["after"]["score"]["misses"] == 0:
                continue
            uid = case["id"]
            missing = sorted(
                set(range(len(case["reference"]))) - set(case["after"]["score"]["matchIndices"])
            )
            jobs.append((fresh[uid], case["reference"], missing, inputs[uid], "fresh", []))
    with ProcessPoolExecutor(4, initializer=initialise_runtime) as pool:
        rows = [r for group in pool.map(inspect, jobs, chunksize=5) for r in group]
        prior = [r for group in pool.map(inspect, targets, chunksize=3) for r in group]
    if (
        len(prior) != 17
        or sum(q["result"] == "matched" for q in prior)
        != report["recoveries"]["placement available"]["matched"]
    ):
        raise ValueError("Target audit mismatch")
    with (OUT / "target-17.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(prior[0]))
        w.writeheader()
        w.writerows(sorted(prior, key=lambda r: -r["metres"]))
    print("Previous targets", Counter(r["result"] for r in prior))
    if len(rows) != report["groups"]["fresh"]["after"]["misses"]:
        raise ValueError("Incomplete diagnostic")
    with (OUT / "fresh-misses.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: -r["metres"]))
    result = dict(
        roofs=len(jobs),
        misses=len(rows),
        categories=Counter(q["result"] for q in rows),
        fittedPresent=sum(q["fitted"] > 0 for q in rows),
        candidatePresent=sum(q["candidates"] > 0 for q in rows),
    )
    write(OUT / "fresh-misses.json", result)
    print(result)


if __name__ == "__main__":
    audit()
