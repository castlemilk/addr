"""Seal the joint decoder separately from the one-edge trial before opening human edits."""

import json
from pathlib import Path

import cv2
import joblib

from . import cycle_corner_anchors as cycle
from . import fit_cycle_corner_anchors as fit
from . import isolate_corner_anchors as audit
from . import judge_corner_anchors as judge
from . import run_corner_anchors as run
from .judge_whole_eaves import measure
from .run_corner_anchors import OUT, WORK, digest, io, model, read, save

OUTPUT = WORK / "cycle.json"
LOCK = OUT / "cycle-lock.json"
REPORT = OUT / "cycle.json"


def predict():
    cv2.setNumThreads(1)
    record = read(fit.LOCK)
    if (
        any(digest(k) != v for k, v in record["files"].items())
        or run.signature() != read(run.LOCK)["files"]
        or read(run.LOCK)["output"] != digest(run.PRED)
    ):
        raise ValueError("Model drift")
    if read(audit.LOCK)[str(audit.OUTPUT)] != digest(audit.OUTPUT):
        raise ValueError("Draft drift")
    cut = record["selected"]["cut"]
    models = (joblib.load(fit.MODEL), run.parameters()[0][1])
    isolates = {x["code"]: x for x in read(audit.OUTPUT)}
    out = []

    def append(key, s, g, p, d, v, info, other):
        out.append(
            dict(
                code=key,
                kind=s,
                g=g,
                strength=v,
                log=info,
                shapes={
                    k: io.dump(z)
                    for k, z in dict(
                        before=p, open=d, automatic=d if v >= cut else p, review=other
                    ).items()
                },
            )
        )

    for row in read(run.PRED):
        if row["kind"] != "local":
            continue
        k = row["code"]
        g = row["g"]
        p = io.poly(row["shapes"]["before"])
        rgb, raw = run.fit.load(row["photo"]["path"], row["photo"]["sha256"])
        data = model.evidence(rgb, p, raw)
        d, v, info = cycle.fit_polygon(data, p, g, *models)
        review = d
        if k in isolates and isolates[k]["links"]:
            base = io.poly(isolates[k]["shape"])
            review, _, _ = cycle.fit_polygon(data, base, g, *models)
        append(k, "local", g, p, d, v, info, review)
    for k, s, p, q, g, _, v, info in fit.examples("check", models):
        append(k, s, g, p, q, v, info, q)
    return out


def evaluate():
    from shapely.geometry import shape

    targets = {
        s["code"]: (k, s)
        for k, rows in read(judge.DETAIL).items()
        if k in ["accepted", "edited"]
        for s in rows
    }
    annotations = read(run.fit.MARKS)["rows"]
    buckets = {}
    for r in read(OUTPUT):
        k = r["code"]
        if r["kind"] == "local":
            group, item = targets.pop(k)
            n = item["number"]
            y = io.poly(item["truth"])
        else:
            group = (
                "intact"
                if r["kind"] == "intact"
                else "multiple"
                if r["kind"].startswith("joint")
                else "challenge"
            )
            if annotations[k]["role"] != "check":
                raise ValueError("Split")
            y = shape(annotations[k]["full"])
            n = k
        p = io.poly(r["shapes"]["before"])
        values = {}
        for a, f in r["shapes"].items():
            q = io.poly(f)
            metrics = measure(p, q, y, r["g"])
            metrics.update(
                edges=judge.count(q), lostCorners=judge.corners.loss(p, q, y, r["g"])["lost"]
            )
            values[a] = metrics
        buckets.setdefault(group, []).append(dict(number=n, values=values, code=k))
    if targets:
        raise ValueError("Incomplete replay")
    return dict(
        groups={k: judge.summarize(rows) for k, rows in buckets.items()},
        changed=[
            s
            for k in ["edited", "accepted"]
            for s in buckets[k]
            if any(v["changed"] for v in s["values"].values())
        ],
    )


def main():
    if not LOCK.exists():
        save(OUTPUT, predict())
        save(
            LOCK,
            {str(f): digest(f) for f in [Path(__file__), fit.LOCK, run.PRED, OUTPUT, audit.LOCK]},
        )
    elif read(OUTPUT) != json.loads(json.dumps(predict())):
        raise ValueError("drift")
    if any(digest(f) != v for f, v in read(LOCK).items()):
        raise ValueError("changed")
    data = evaluate()
    if not REPORT.exists():
        save(REPORT, data)
    if data != read(REPORT):
        raise ValueError("judge")
    for k, v in data["groups"].items():
        print(k, [(a, w["misses"], w["falseAdd"], w["falseCut"], w["iou"]) for a, w in v.items()])


if __name__ == "__main__":
    main()
