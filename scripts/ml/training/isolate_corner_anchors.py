"""Inspect independent corner constraints. Does not modify the benchmark decisions."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from . import judge_corner_anchors as scoring
from . import nodes_corner_anchors as nodes
from . import tips_corner_anchors as tips
from .judge_whole_eaves import measure
from .run_corner_anchors import LOCK as ORIGINAL
from .run_corner_anchors import OUT, PRED, WORK, digest, io, read, save

OUTPUT = WORK / "isolate.json"
LOCK = OUT / "isolate-lock.json"
REPORT = OUT / "isolate.json"


def choose(p, free, g, events):
    # Exponential search is limited to small conflict sets.
    if len(events) > 8:
        return p, [], []
    best = (0, 0)
    chosen = (p, [], [])
    for size in range(1, len(events) + 1):
        for group in combinations(events, size):
            q, links = tips.fit(p, free, g, group)
            if not links or len({i for i, _ in links}) != len(links):
                continue
            rank = (len(links), -(free ^ q).area)
            if rank > best:
                best = rank
                chosen = (q, links, [e["i"] for e in group])
    return chosen


def predict():
    if read(ORIGINAL)["output"] != digest(PRED):
        raise ValueError("Changed proposals")
    out = []
    for r in read(PRED):
        if r["kind"] != "local":
            continue
        events = r["audit"]["pins"]
        if not events:
            continue
        p, draft = [io.poly(r["shapes"][k]) for k in ["before", "free"]]
        q, links, used = choose(p, draft, r["g"], events)
        out.append(dict(code=r["code"], shape=io.dump(q), links=links, used=used))
    return out


def evaluate():
    targets = {x["code"]: x["lost"] for x in read(nodes.REPORT)}
    detail = read(scoring.DETAIL)
    pred = {x["code"]: x for x in read(PRED) if x["kind"] == "local"}
    options = {x["code"]: x for x in read(OUTPUT)}
    audit = []
    summary = {}
    for group in ("edited", "accepted"):
        for item in detail[group]:
            k = item["code"]
            z = pred[k]
            g = z["g"]
            p = io.poly(z["shapes"]["before"])
            y = io.poly(item["truth"])
            q = io.poly(options[k]["shape"]) if k in options else p
            values = measure(p, q, y, g)
            values.update(
                edges=nodes.count(q), lostCorners=scoring.corners.loss(p, q, y, g)["lost"]
            )
            item["values"]["isolated"] = values
            if k in options:
                v = nodes.model.spans(q)[0]
                turns = v[abs(nodes.angle(v)) > 15]
                audit.append(
                    dict(
                        number=item["number"],
                        code=k,
                        values=values,
                        distances=[
                            float(np.linalg.norm(turns - x, axis=1).min() * g) for x in targets[k]
                        ],
                        border=[Point(x).distance(q.boundary) * g for x in targets[k]],
                    )
                )
        summary[group] = scoring.summarize(detail[group])["isolated"]
    return dict(audit=audit, summary=summary)


def main():
    if not LOCK.exists():
        save(OUTPUT, predict())
        save(
            LOCK,
            {
                str(f): digest(f)
                for f in (
                    Path(__file__),
                    Path(tips.__file__),
                    OUTPUT,
                    ORIGINAL,
                    PRED,
                    tips.LOCK,
                    nodes.LOCK,
                    nodes.REPORT,
                )
            },
        )
    if any(digest(f) != h for f, h in read(LOCK).items()) or read(OUTPUT) != json.loads(
        json.dumps(predict())
    ):
        raise ValueError("changed")
    d = evaluate()
    if not REPORT.exists():
        save(REPORT, d)
    if read(REPORT) != d:
        raise ValueError("scoring")
    for r in d["audit"]:
        v = r["values"]
        print(
            r["number"],
            v["iou"],
            v["maxM"],
            v["edges"],
            v["falseAdd"],
            v["falseCut"],
            np.round(r["distances"], 3),
        )


if __name__ == "__main__":
    main()
