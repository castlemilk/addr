"""After scoring, separate absent proposals from rejected joint interpretations."""

import csv
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .evaluate_valley_layouts import (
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
from .terrace_rim_learning import reference_pairs


def inspect(job):
    row, refs, missing, sig = job
    uid = row["id"]
    source = FRESH / "graphs" / (uid + ".json")
    if digest(source) != sig or digest(Path(row["image"]["path"])) != row["image"]["sha256"]:
        raise ValueError("Source changed")
    g = row["metresPerPixel"]
    graph = read(source)["graph"]
    roof = Polygon(row["eave"]["ring"], row["eave"].get("holes", []))
    shape = old.model.base.first.active(roof, graph)
    ok = model.eligible(graph, shape, g)
    parent = old.model.base.active({**graph, "interiorValleys": None}, shape, g)
    with Image.open(row["image"]["path"]) as im:
        if parent:
            p, x, n = old.model.base.observe(im.convert("RGB"), shape, g)
        else:
            p, x, n = old.model.base.first.EMPTY, None, 0
    targets = np.asarray(refs) * g
    hits = reference_pairs(p, targets)
    probs = model.predict(old.model.context(p, x), model.registered()[1]) if n and ok else None
    out = []
    for j in missing:
        indices = np.flatnonzero(hits[:, j])
        reason = "outside drawing branch"
        if parent:
            reason = "no candidate" if not len(indices) else "protected or mixed"
        best = None
        if len(indices) and ok:
            best = int(indices[np.argmax(probs[indices, 1])])
            legal = any(
                old.model.attach(graph, p[i], shape, g, float(probs[i, 1])) is not None
                for i in indices
            )
            reason = "placement available" if legal else "placement blocked"
        out.append(
            dict(
                id=uid,
                branch=graph.get("roofForm", {}).get("family", ""),
                reference=j + 1,
                metres=round(float(np.linalg.norm(targets[j, 1] - targets[j, 0])), 3),
                candidates=len(indices),
                strongest=round(float(probs[best, 1]), 4) if best is not None else "",
                result=reason,
                review="http://127.0.0.1:3008/scenes/photo-review/wider-roof-validation?model=valleylayouts#"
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
    jobs = []
    with gzip.open(OUT / "cases.jsonl.gz") as f:
        for case in map(json.loads, f):
            if not case.get("fresh") or case["after"]["score"]["misses"] == 0:
                continue
            uid = case["id"]
            missing = sorted(
                set(range(len(case["reference"]))) - set(case["after"]["score"]["matchIndices"])
            )
            jobs.append((fresh[uid], case["reference"], missing, inputs[uid]))
    with ProcessPoolExecutor(4, initializer=initialise_runtime) as pool:
        rows = [r for group in pool.map(inspect, jobs, chunksize=5) for r in group]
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
        candidatePresent=sum(q["candidates"] > 0 for q in rows),
    )
    write(OUT / "fresh-misses.json", result)
    print(result)


if __name__ == "__main__":
    audit()
