"""Diagnostics after the inference seal. No bank can read these outputs."""

import csv
import gzip
import json
from collections import Counter

import numpy as np
from shapely.geometry import Polygon

from . import evaluate_shadow_planes as study
from .terrace_rim_learning import reference_pairs
from .validate_valley_geographies import digest, read


def run():
    folder = study.OUT
    archive = folder / "cases.jsonl.gz"
    if digest(archive) != read(folder / "comparison.json")["casesSha256"]:
        raise ValueError("Case set changed")
    with (folder / "conflicts-15.csv").open() as f:
        targets = {(r["id"], int(r["reference"]) - 1) for r in csv.DictReader(f)}
    rows = study.splits()
    inputs = {r["id"]: r for k in ("prior400", "confirmation") for r in rows[k]}
    report = []
    with gzip.open(archive) as f:
        for case in map(json.loads, f):
            uid = case["id"]
            if uid not in inputs:
                continue
            refs = np.asarray(case["reference"]) * case["g"]
            current = set(case["after"]["score"]["matchIndices"])
            todo = [
                i
                for i in range(len(refs))
                if (uid, i) in targets or (case["confirmation"] and i not in current)
            ]
            if not todo:
                continue
            r = inputs[uid]
            photo = study.image(r)
            g = case["g"]
            if case["confirmation"]:
                graph = read(study.final.FRESH / "graphs" / (uid + ".json"))["graph"]
                shape = study.model.planes.base.first.active(
                    Polygon(r["eave"]["ring"], r["eave"]["holes"]), graph
                )
            else:
                _, shape, _ = study.old.old.old.old.source("fresh", r, photo)
            fit = case["info"].get("alignment")
            delta = np.asarray(fit["offset"] if fit else (0, 0))
            first = study.model.core.bank(photo, shape, g, delta)
            second = study.wings.bank(photo, shape, g, delta)
            plans = first[2] if first else []
            arms = second[0][:, [[0, 1], [0, 2]]].reshape(-1, 2, 2) if second else []
            v = reference_pairs(plans, refs).sum(0)
            w = reference_pairs(arms, refs).sum(0)
            for i in todo:
                report.append(
                    dict(
                        group="confirmation" if case["confirmation"] else "conflicts",
                        id=uid,
                        reference=i + 1,
                        markedM=round(np.linalg.norm(refs[i, 1] - refs[i, 0]), 3),
                        family=case["before"]["family"],
                        planeCandidates=int(v[i]),
                        pairedArms=int(w[i]),
                        result="recovered"
                        if i in current
                        else "individual match only"
                        if v[i] + w[i]
                        else "no match in new banks",
                    )
                )
    with (folder / "candidate-audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print(Counter((r["group"], r["result"]) for r in report))


if __name__ == "__main__":
    run()
