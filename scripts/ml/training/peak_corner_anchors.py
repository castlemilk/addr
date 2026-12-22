"""One-factor alignment replay on the sealed trial. Keep the shape of each eave likelihood peak."""

import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from . import judge_corner_anchors as judge
from . import run_corner_anchors as run
from .judge_whole_eaves import measure
from .run_corner_anchors import OUT, WORK, digest, graph, io, read, save

OUTPUT = WORK / "peak.json"
LOCK = OUT / "peak-lock.json"
REPORT = OUT / "peak.json"
original = graph.support


def support(scores, n, span):
    # Scale the whole response before the frozen vote cap. Retain the original weak-side weights.
    peak = cv2.GaussianBlur(scores.astype("f"), (11, 1), 1.7).max(1, keepdims=True)
    return original(scores * (0.66 / np.maximum(0.66, peak)), n, span)


def predict():
    if run.signature() != read(run.LOCK)["files"]:
        raise ValueError("inconsistent source")
    # This single process replay injects one change without mutating the archived pipeline.
    with patch.object(graph, "support", support):
        return run.predict()


def evaluate():
    prev = read(judge.DETAIL)
    table = {(r["kind"], r["code"]): (k, r) for k, v in prev.items() for r in v}
    # Pair by order as the challenge repeats each code across perturbations.
    indexes = {k: iter(v) for k, v in prev.items()}
    changes = []
    for row in read(OUTPUT):
        group = table[(row["kind"], row["code"])][0]
        record = next(indexes[group])
        if any(record[k] != row[k] for k in ("kind", "code")):
            raise ValueError("Pair")
        p, q = [io.poly(row["shapes"][s]) for s in ["before", "after"]]
        y = io.poly(record["truth"])
        val = measure(p, q, y, row["g"])
        val.update(
            edges=judge.count(q), lostCorners=judge.corners.loss(p, q, y, row["g"])["lost"]
        )
        if val != record["values"]["after"]:
            changes.append(
                dict(
                    code=row["code"],
                    number=record["number"],
                    group=group,
                    peak=val,
                    trial=record["values"]["after"],
                )
            )
        record["values"]["peak"] = val
    if any(next(rows, None) is not None for rows in indexes.values()):
        raise ValueError("Short")
    return dict(
        groups={k: judge.summarize(rows)["peak"] for k, rows in prev.items()}, changes=changes
    )


def main():
    if not LOCK.exists():
        save(OUTPUT, predict())
        save(LOCK, {str(p): digest(p) for p in (run.LOCK, Path(__file__), OUTPUT, judge.DETAIL)})
    else:
        if read(OUTPUT) != json.loads(json.dumps(predict())):
            raise ValueError("Output changed")
    if any(digest(f) != h for f, h in read(LOCK).items()):
        raise ValueError("Lock")
    d = evaluate()
    if not REPORT.exists():
        save(REPORT, d)
    if read(REPORT) != d:
        raise ValueError("Results changed")
    for k, v in d["groups"].items():
        print(k, v["misses"], v["falseAdd"], v["falseCut"], v["iou"])


if __name__ == "__main__":
    main()
