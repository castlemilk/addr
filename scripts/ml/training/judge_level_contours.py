"""Use the original scoring function with unchanged endpoints, masks, negatives and controls."""

import sys
from collections import Counter, defaultdict

from shapely import Polygon

from ..roof_atlas import covered
from . import (
    corners_level_contours as corner,
)
from . import (
    fresh_level_contours as fresh,
)
from . import (
    predict_level_contours as pred,
)
from .reserve_level_contours import FIXED, OUT, WORK, digest, read, seal, verify

sys.setrecursionlimit(max(sys.getrecursionlimit(), 4096))
from .judge_whole_eaves import measure, metrics  # noqa: E402

ITEMS = WORK / "items.json"
SCORES = OUT / "comparison.json"


def check():
    verify()
    for path in [fresh.LOCK, corner.LOCK, pred.BIND]:
        for f, key in read(path)["files"].items():
            if digest(f) != key:
                raise ValueError(f)
    if read(pred.BIND)["files"] != pred.signature():
        raise ValueError("Input drift")


def all_shapes(row, options):
    base = row["before"]
    out = dict(before=base)
    for k in ("raw", "checked"):
        idx = row[k]
        out[k] = base if idx is None else row["offers"][idx]["shape"]
    out["corner"] = next((z["shape"] for z in options if z["accepted"]), base)
    out["growth"] = next(
        (z["shape"] for z in row["offers"] if z["head"] == "grow" and z["score"] >= 0.5), base
    )
    out["first"] = row["offers"][0]["shape"] if row["offers"] else base
    return out


def score(shapes, target, g, others):
    y = Polygon(*target)
    p = Polygon(*shapes["before"])
    scores = {}
    for k, v in shapes.items():
        q = Polygon(*v)
        z = measure(p, q, y, g)
        extra = q - p
        z["contact"] = any(extra.intersection(other).area * g * g > 0.01 for other in others)
        z["coverage"] = round(covered(q, y, g), 7)
        z["addedM2"] = round(extra.area * g * g, 4)
        z["outsideM2"] = round(extra.difference(y).area * g * g, 4)
        scores[k] = z
    return scores


def summarize(rows):
    scores = metrics(rows)
    for k, v in scores.items():
        results = [r["values"][k] for r in rows]
        v["contacts"] = sum(z["contact"] for z in results)
        for f in ("addedM2", "outsideM2"):
            v[f] = round(sum(z[f] for z in results), 3)
    return scores


def options(row, truth):
    p = Polygon(*row["before"])
    y = Polygon(*truth)
    values = []
    for rank, s in enumerate(row["offers"], 1):
        m = measure(p, Polygon(*s["shape"]), y, row["g"])
        values.append(dict(rank=rank, kind=s["kind"], score=s["score"], veto=s["reason"], **m))
    return values


def main():
    check()
    local = {
        r["code"]: r
        for r in read(WORK.parent / "landmark-eaves/dashboard.json")["rows"]
        if r["kind"] == "local"
    }
    trials = read(pred.PRED)
    world = {r["code"]: Polygon(*r["before"]) for r in trials}
    catalog = {r["code"]: r for r in read(FIXED)}
    archive = read(corner.PRED)
    failed = {}
    prev = set(read(OUT.parent / "landmark-eaves/audit.json")["anyPassingAlternative"])
    groups = defaultdict(list)
    allrows = []
    for r in trials:
        k = r["code"]
        a = local.pop(k)
        target = a["targets"][a["group"]]
        if a["drawings"]["before"] != r["before"] or a["sha"] != r["sha"]:
            raise ValueError(k)
        out = all_shapes(r, archive[k])
        out.update({s: a["drawings"][s] for s in ("joint", "fusion")})
        near = list(pred.neighbours(world[k], k, world, catalog))
        scores = score(out, target["truth"], r["g"], near)
        for v in ["before", "joint", "fusion"]:
            for q, value in target["values"][v].items():
                if scores[v][q] != value:
                    raise ValueError((k, v, q, value, scores[v][q]))
        row = dict(
            id=a["id"],
            group=a["group"],
            code=k,
            photo=a["photo"],
            title=a["title"],
            g=r["g"],
            sha=r["sha"],
            near=len(near),
            size=a["size"],
            values=scores,
            drawings=out,
            truth=target["truth"],
        )
        allrows.append(row)
        groups[a["group"]].append(row)
        if scores["before"]["maxM"] > 0.35 and a["id"] not in prev and a["group"] == "edited":
            choices = options(r, target["truth"])
            valid = [c for c in choices if c["maxM"] <= 0.35]
            best = min(choices, key=lambda z: z["maxM"], default=None)
            failed[a["id"]] = dict(
                count=len(choices),
                passing=valid,
                best=best,
                improves=sum(
                    c["iou"] > scores["before"]["iou"] + 0.0001
                    and not (c["falseAdd"] or c["falseCut"])
                    for c in choices
                ),
            )
    if local or len(groups["edited"]) != 56 or len(groups["accepted"]) != 134 or len(failed) != 42:
        raise ValueError("Coverage")
    labels = read(fresh.LABEL)["rows"]
    refs = {r["id"]: r for r in labels}
    for r in read(fresh.PRED):
        a = refs[r["id"]]
        out = all_shapes(r, r["corner"])
        nearby = [
            Polygon(*s["full"]) for s in labels if s["src"] == a["src"] and s["id"] != a["id"]
        ]
        values = score(out, a["full"], r["g"], nearby)
        row = dict(
            id=r["id"] + "-" + r["task"],
            group=r["task"],
            photo="../../../" + a["photo"],
            title=r["id"] + " · " + r["task"],
            g=r["g"],
            near=len(nearby),
            size=[768, 768],
            values=values,
            drawings=out,
            truth=a["full"],
        )
        allrows.append(row)
        groups[r["task"]].append(row)
        if r["task"] in ("step", "jagged", "chamfer"):
            groups["damaged"].append(row)
    stats = {k: summarize(rows) for k, rows in groups.items()}
    spike = {}
    for k in ["edited", "accepted"]:
        vals = [r["values"] for r in groups[k]]
        spike[k] = dict(
            paired=sum(v["fusion"]["falseAdd"] and v["fusion"]["falseCut"] for v in vals),
            introduced=sum(v["fusion"]["falseAdd"] and not v["joint"]["falseAdd"] for v in vals),
            avoided=sum(v["joint"]["falseAdd"] and not v["fusion"]["falseAdd"] for v in vals),
            near=sum(bool(r["near"]) for r in groups[k]),
        )
    ceiling = Counter(
        "passing"
        if q["passing"]
        else (
            "improved only"
            if q["improves"]
            else ("no proposal" if not q["count"] else "no useful shape")
        )
        for q in failed.values()
    )
    seal(ITEMS, allrows)
    seal(
        SCORES, dict(items=digest(ITEMS), spike=spike, scores=stats, ceiling=ceiling, misses=failed)
    )
    print(spike, ceiling)
    for k in ["edited", "accepted", "intact", "primary", "damaged"]:
        print(
            k,
            {
                s: (z["misses"], z["falseAdd"], z["falseCut"], z["iou"], z["changed"])
                for s, z in stats[k].items()
            },
        )


if __name__ == "__main__":
    main()
