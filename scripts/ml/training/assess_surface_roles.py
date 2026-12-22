"""Report scored footprint replays alongside independent secondary-surface measures."""

from collections import Counter

import numpy as np
from shapely import Polygon
from shapely.affinity import translate
from shapely.ops import unary_union

from ..surface_roles import iou
from . import apply_surface_roles as fit
from . import judge_level_contours as judge
from . import judge_surface_roles as first
from .reserve_surface_roles import OUT, PACKET, WORK, confirm, read, seal

SCORES = OUT / "comparison.json"
ITEMS = WORK / "review.json"
REF = OUT.parent / "level-contours/check-levels.json"


def panel(results):
    bank = read(fit.archive.ARCHIVE)
    labels = read(REF)["rows"]
    assert set(results) == {z["id"] for z in labels}
    rows = []
    for r in labels:
        k = r["id"]
        f = bank[k]
        a = Polygon(*r["primary"])
        q = Polygon(*r["full"])
        secondary = q - a
        g = r["g"]
        old = translate(Polygon(*f["start"]), *fit.pred.dec.shift(f))
        layers = results[k]["scoped"]["layers"]
        one = Polygon(*layers[0]["shape"]) if layers else Polygon()
        baseline = (
            unary_union(
                [Polygon(*layer["shape"]) for layer in layers[1:] if layer["inside"] > 0.55]
            )
            & old
        )
        models = {"one": Polygon(), "spatial": baseline}
        for name, v in results[k].items():
            models[name] = unary_union(
                [Polygon(*p["shape"]) for p in v["surfaces"] if p["role"] == "attached"]
            )
        for name, parts in models.items():
            rec = 0
            for t in r["parts"][1:]:
                patch = Polygon(t) - a
                if patch.area > 0 and (patch & parts).area >= 0.5 * patch.area:
                    rec += 1
            rows.append(
                dict(
                    key=k,
                    tag=name,
                    body=iou(old - parts, a),
                    anchorOnly=iou(one, a),
                    correct=(parts & secondary).area * g * g,
                    wrong=(parts - secondary).area * g * g,
                    assignment=parts.area * g * g,
                    missing=(secondary - parts).area * g * g,
                    labels=len(r["parts"]) - 1,
                    recovered=rec,
                    footprint=iou(old, q),
                )
            )
    stats = {}
    for tag in sorted(set(z["tag"] for z in rows)):
        parts = [o for o in rows if o["tag"] == tag]
        stats[tag] = {
            k: round(sum(o[k] for o in parts), 3)
            for k in ("correct", "wrong", "assignment", "missing", "labels", "recovered")
        }
        stats[tag].update(
            {
                k: round(float(np.mean([o[k] for o in parts])), 6)
                for k in ("body", "anchorOnly", "footprint")
            }
        )
    return dict(metrics=stats, perRoof=rows)


def assess():
    if read(fit.LOCK)["files"] != fit.signatures():
        raise ValueError("Scope outputs changed")
    confirm(read(fit.LOCK)["files"])
    scores, earlier = first.evaluate()
    if earlier != read(first.STATS):
        raise ValueError("Prior results changed")
    pred = read(fit.RESULT)
    rows = read(PACKET)["rows"]
    activity = Counter()
    jobs = []
    for k, z in pred["local"].items():
        r = rows[k]
        rec = scores[k]
        base = r["start"]
        v = judge.score(
            dict(before=base, scope=z["final"]), rec["truth"], r["g"], first.others(rows, r)
        )
        assert v["before"] == rec["values"]["before"]
        rec["values"]["scope"] = v["scope"]
        rec["revised"] = first.diagnostic(r, z, Polygon(*rec["truth"]), r["g"])
        if v["scope"]["changed"]:
            jobs.append(k)
        activity[z["reason"]] += 1
    report = dict(
        archive=panel(pred["archive"]),
        reasons=dict(activity),
        changed=jobs,
        metrics={},
        components={},
    )
    for group in ("multiple", "edited", "accepted"):
        subset = (
            [v for v in scores.values() if v["priority"]]
            if group == "multiple"
            else [v for v in scores.values() if v["group"] == group]
        )
        report["metrics"][group] = judge.summarize(subset)
        lower = first.region_stats([dict(components=v["revised"]) for v in subset])
        report["components"][group] = lower
    return scores, report


def main():
    details, results = assess()
    seal(ITEMS, details)
    seal(SCORES, results)
    print(results["changed"])
    for group, row in results["metrics"].items():
        print(
            group,
            [
                (v, row[v]["misses"], row[v]["falseAdd"], row[v]["falseCut"], row[v]["iou"])
                for v in ("before", "final", "scope")
            ],
        )
    print(results["archive"]["metrics"]["scoped"])


if __name__ == "__main__":
    main()
