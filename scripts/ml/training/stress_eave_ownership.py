"""Offline local input sensitivity after the final lock. Keep the photos and neighbours fixed."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import isolate_eave_ownership as final
from .reserve_eave_ownership import OUT, PRIOR, WORK, digest, read, save
from .score_eave_routing import grade


def variations(p, g):
    yield "clean", 0, p
    for index, (x, y) in enumerate([(1, 0), (0, 1), (-1, 0), (0, -1)]):
        yield "shift", index, translate(p, x * 1.5 / g, y * 1.5 / g)
    xy = np.array(p.exterior.coords[:-1])
    for i, a in enumerate(xy):
        j = (i + 1) % len(xy)
        side = xy[j] - a
        if np.linalg.norm(side) < 1e-6:
            continue
        normal = side[::-1] * [1, -1] / np.linalg.norm(side)
        for kind, sign in [("outward", 1), ("cut", -1)]:
            pts = xy.copy()
            pts[[i, j]] += normal * sign * (1 if p.exterior.is_ccw else -1) / g
            q = Polygon(pts, [v.coords for v in p.interiors])
            yield (
                kind,
                i,
                q
                if q.is_valid
                and not q.is_empty
                and sign * (q.area - p.area) > 0
                and q.exterior.is_ccw == p.exterior.is_ccw
                else None,
            )


def freeze():
    if final.signature() != read(final.LOCK):
        raise ValueError("Not sealed")
    fixed = {a["code"]: a for a in read(final.RECORD)}
    subjects = {
        a["code"] for a in read(PRIOR / "extent.json")["audit"] if a["group"] == "accepted"
    }
    starts = {a["code"]: a for a in read(PRIOR / "predictions.json")["local"]}
    run = final.check.run
    run.init()
    obs, originals = final.check.identity()
    counts = Counter()
    rows = {}
    for k, p, rgb, g, near, protect, pad, sha in run.prior.run.local_inputs():
        if k not in subjects:
            continue
        item = fixed[k]
        if sha != item["sha"]:
            raise ValueError("Unregistered")
        offset = np.asarray(starts[k]["origin"])
        raw = originals[k]
        photo_guide = translate(Polygon(raw["ring"], raw["holes"]), *offset) if raw else None
        group = []
        # A second record for the same object could reveal its original location.
        # Hold that observation fixed for all variants in this stress test.
        for kind, i, q in variations(p, g):
            if q is None:
                counts[kind] += 1
                continue
            a = run.forecast(k, q, rgb, g, near, None, protect or bool(item["aliases"]), pad)
            a.update(
                before=(np.asarray(q.exterior.coords) - pad).tolist(),
                g=g,
                holes=[(np.asarray(h.coords) - pad).tolist() for h in q.interiors],
            )
            r = final.isolate(final.check.restrict(a, photo_guide, len(obs[k].objects) != 1))
            group.append(
                dict(
                    kind=kind,
                    i=i,
                    before=r["before"],
                    holes=r["holes"],
                    action=r["actions"].get("trial"),
                    reason=r["reason"],
                )
            )
        rows[k] = group
    if len(rows) != 134:
        raise ValueError("Stress input coverage")
    save(
        WORK / "stress.json",
        dict(
            model=digest(final.LOCK), program=digest(Path(__file__)), excluded=counts, rows=rows
        ),
    )


def evaluate():
    src = WORK / "stress.json"
    data = read(src)
    if data["model"] != digest(final.LOCK) or data["program"] != digest(Path(__file__)):
        raise ValueError("Stale stress test")
    records = {a["code"]: a for a in read(final.RECORD)}
    batch = defaultdict(list)
    changes = []
    for k, variants in data["rows"].items():
        original = records[k]
        y = Polygon(original["before"], original["holes"])
        for r in variants:
            p = Polygon(r["before"], r["holes"])
            a = grade(p, p, y, original["g"])
            b = grade(p, Polygon(r["action"]), y, original["g"]) if r["action"] else a
            batch[r["kind"]].append((a, b))
            if r["action"]:
                changes.append(dict(code=k, i=r["i"], kind=r["kind"], before=a, trial=b))
    scores = {}
    for kind, values in batch.items():
        scores[kind] = dict(
            n=len(values),
            before=sum(a["maxM"] > 0.35 for a, b in values),
            after=sum(b["maxM"] > 0.35 for a, b in values),
            false=sum(b["falseAdd"] for a, b in values),
            better=sum(b["iou"] > a["iou"] for a, b in values),
            worse=sum(b["iou"] < a["iou"] for a, b in values),
        )
    save(
        OUT / "stress.json",
        dict(lock=digest(src), metrics=scores, excluded=data["excluded"], changes=changes),
    )
    print(scores, data["excluded"])


if __name__ == "__main__":
    freeze()
    evaluate()
