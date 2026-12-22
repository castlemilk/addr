"""Trace missing branches through each frozen decision, with the answer key only at scoring."""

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
    model = study.model
    prev = study.old
    folder = study.OUT
    path = folder / "cases.jsonl.gz"
    report = read(folder / "comparison.json")
    if digest(path) != report["casesSha256"] or report["model"] != study.fingerprint():
        raise ValueError("Stale experiment")
    with (folder / "candidate-audit.csv").open() as f:
        target = {(r["id"], int(r["reference"]) - 1): r for r in csv.DictReader(f)}
    splits = study.splits()
    rows = {r["id"]: r for part in ("screen", "fresh") for r in splits[part]}
    output = []
    with gzip.open(path) as f:
        for case in map(json.loads, f):
            uid = case["id"]
            idx = {i: target[(uid, i)] for i in range(len(case["reference"])) if (uid, i) in target}
            if not idx:
                continue
            r = rows[uid]
            root = study.FRESH if case["fresh"] else prev.final.FRESH
            b = read(root / "graphs" / (uid + ".json"))["graph"]
            shape = model.planes.base.first.active(
                Polygon(r["eave"]["ring"], r["eave"]["holes"]), b
            )
            g = case["g"]
            photo = study.image(r)
            for rev in (
                prev.old.old.old.old.model,
                prev.old.old.old.model,
                prev.old.old.model,
                prev.old.model,
                prev.old.roles,
                prev.model,
            ):
                b = rev.revise(b, photo, shape, g)
            if study.compact(b) != read(study.FROZEN / (uid + ".json"))["before"]:
                raise ValueError(uid)
            ref = np.array(case["reference"]) * g
            q = model.propose(b, photo, shape, g, model.weights()[1])
            opt = model.choices(b, shape, g, q)
            matches = reference_pairs(
                [np.array(line["points"]) * g for mode, _, line, _ in opt if mode != "existing"],
                ref,
            )
            for i, row in idx.items():
                high = None
                if q:
                    for kind in ("s", "p"):
                        if not q[kind]:
                            continue
                        a = np.array([p for value, p in q[kind]])
                        paths = a if kind == "s" else a[:, [[0, 1], [0, 2]]].reshape(-1, 2, 2)
                        hit = reference_pairs(paths, ref[i : i + 1]).reshape(len(a), -1).any(1)
                        if hit.any():
                            j = int(np.argmax(hit))
                            v = q[kind][j][0]
                            if high is None or v > high[0]:
                                high = (v, kind, j + 1)
                if row["result"] == "recovered":
                    state = "drawn"
                elif not int(row["interiorArms"]) + int(row["interiorSingles"]):
                    state = (
                        "earlier banks only"
                        if row["previousCandidate"] == "True"
                        else "no matching branch"
                    )
                elif not q:
                    state = "protected or ineligible graph"
                elif matches[:, i].any():
                    state = "final selection"
                elif not high:
                    state = "outside shortlist"
                elif (high[1] == "s" and (high[0] < 0.52 or high[2] > 8)) or (
                    high[1] == "p" and (high[0] < 0.005 or high[2] > 6)
                ):
                    state = "rank or score"
                else:
                    state = "geometry or missing anchor"
                output.append(
                    dict(
                        **row,
                        stage=state,
                        score=round(high[0], 5) if high else "",
                        bank=high[1] if high else "",
                        rank=high[2] if high else "",
                    )
                )
    with (folder / "decisions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    totals = {
        k: Counter(
            r["stage"] for r in output if r["group"] == k and r["previousCandidate"] == "False"
        )
        for k in ("previous", "fresh")
    }
    write(folder / "decisions.json", totals)
    print(totals)


if __name__ == "__main__":
    run()
