"""Audit both candidate banks only after the before/after predictions are sealed."""

import csv
import gzip
import json
from collections import Counter

import numpy as np
from shapely.geometry import Polygon

from . import evaluate_branch_planes as study
from .terrace_rim_learning import reference_pairs
from .validate_valley_geographies import digest, read, write


def run():
    folder = study.OUT
    path = folder / "cases.jsonl.gz"
    report = read(folder / "comparison.json")
    if digest(path) != report["casesSha256"] or report["model"] != study.fingerprint():
        raise ValueError("Stale experiment")
    with (folder / "missed-69.csv").open() as f:
        targets = {(r["id"], int(r["reference"]) - 1): r["baseline"] for r in csv.DictReader(f)}
    splits = study.splits()
    inputs = {r["id"]: r for part in ("screen", "fresh") for r in splits[part]}
    items = []
    model = study.model
    with gzip.open(path) as f:
        for c in map(json.loads, f):
            uid = c["id"]
            if uid not in inputs:
                continue
            g = c["g"]
            new = set(c["after"]["score"]["matchIndices"])
            before = set(c["before"]["score"]["matchIndices"])
            refs = np.asarray(c["reference"]) * g
            todo = [
                i
                for i in range(len(refs))
                if (uid, i) in targets or (c["fresh"] and (i not in before or i not in new))
            ]
            if not todo:
                continue
            row = inputs[uid]
            root = study.FRESH if c["fresh"] else study.old.final.FRESH
            graph = read(root / "graphs" / (uid + ".json"))["graph"]
            shape = model.planes.base.first.active(
                Polygon(row["eave"]["ring"], row["eave"]["holes"]), graph
            )
            fit = c["info"].get("alignment")
            offset = np.asarray(fit["offset"] if fit else (0.0, 0.0))
            photo = study.image(row)
            ctx = model.core.context(photo, shape, g, offset, c["before"]["family"] == "mixed")
            p, s = model.core.candidates(ctx) if ctx else ([], [])
            arms = p[:, [[0, 1], [0, 2]]].reshape(-1, 2, 2) if len(p) else []
            raw = reference_pairs(s, refs).sum(0)
            shared = reference_pairs(arms, refs).sum(0)
            previous = []
            if c["fresh"]:
                parent = model.parent
                first = parent.core.bank(photo, shape, g, offset)
                second = parent.wings.bank(photo, shape, g, offset)
                a = reference_pairs(first[2] if first else [], refs).sum(0)
                b = reference_pairs(
                    second[0][:, [[0, 1], [0, 2]]].reshape(-1, 2, 2) if second else [], refs
                ).sum(0)
                previous = a + b
            for i in todo:
                old_hit = (
                    bool(previous[i]) if c["fresh"] else targets[(uid, i)].startswith("individual")
                )
                result = (
                    "recovered"
                    if i in new
                    else "lost"
                    if i in before
                    else "undrawn"
                    if raw[i] + shared[i] + old_hit
                    else "absent"
                )
                items.append(
                    dict(
                        group="fresh" if c["fresh"] else "previous",
                        id=uid,
                        reference=i + 1,
                        markedM=round(float(np.linalg.norm(refs[i, 1] - refs[i, 0])), 3),
                        family=c["before"]["family"],
                        previousCandidate=old_hit,
                        interiorSingles=int(raw[i]),
                        interiorArms=int(shared[i]),
                        result=result,
                        mode=(c["info"].get("branch") or {}).get("mode", ""),
                        review="http://127.0.0.1:3008/scenes/photo-review/wider-roof-validation?model=branchplanes#"
                        + uid,
                    )
                )
    with (folder / "candidate-audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    totals = {}
    for part in ("previous", "fresh"):
        rr = [r for r in items if r["group"] == part]
        gap = [r for r in rr if not r["previousCandidate"] and r["result"] != "lost"]
        totals[part] = dict(
            result=Counter(r["result"] for r in rr),
            missingBefore=len(gap),
            newIndividual=sum(r["interiorSingles"] + r["interiorArms"] > 0 for r in gap),
            recovered=sum(r["result"] == "recovered" for r in gap),
            byFamily=Counter(r["family"] for r in gap),
        )
    print(totals)
    write(folder / "audit.json", totals)


if __name__ == "__main__":
    run()
