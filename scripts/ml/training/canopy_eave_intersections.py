"""Keep green colour as a feature, but require actual tree segmentation to grant occlusion."""

import sys
from collections import defaultdict

import cv2
from shapely import Polygon

from . import confirm_eave_intersections as stage
from . import judge_roof_context as judge
from . import verify_eave_intersections as check
from .reserve_eave_intersections import OUT, WORK, digest, fresh, read, seal, windows

s = stage.first.s
ORIGINAL = OUT / "canopy-lock.json"
LOCK = OUT / "canopy-checked-lock.json"
PRED = WORK / "canopy.json"
ITEMS = WORK / "canopy-items.json"
SCORE = OUT / "final-checked.json"


def coverage(scene, p, q, g):
    # Match Scene.describe's crop. Clipping at other raster bounds can change boundary pixels.
    growth = q - p
    if growth.is_empty:
        return dict(tree=0.0, green=0.0, combined=0.0, samples=0)
    left, top, right, bottom = growth.bounds
    pad = int(1.5 / g) + 1
    x, y = max(int(left) - pad, 0), max(int(top) - pad, 0)
    field, _ = scene.field(p)
    field = field[y : int(bottom) + pad, x : int(right) + pad]
    h, w = field.shape[:2]
    region = (s.geom.raster(q, x, y, w, h) > 0) & (s.geom.raster(p, x, y, w, h) == 0)
    if not region.any():
        return dict(tree=0.0, green=0.0, combined=0.0, samples=0)
    covered = field[region, 3] > 0.27
    green = field[region, 6] > 0.5
    return dict(
        tree=float(covered.mean()),
        green=float(green.mean()),
        combined=float((covered | green).mean()),
        samples=int(region.sum()),
    )


def route(f, decision, stats, t):
    if decision["reason"]:
        return None, decision["reason"]
    if stats["tree"] >= 0.5:
        return decision["i"], "tree"
    if f["newcontrast"] < f["oldcontrast"] or f["newfall"] < f["oldfall"]:
        return None, "weaker visible edge"
    if decision["visible"] < t:
        return None, "unsupported surface"
    return decision["i"], "visible"


def predict(rows, w, previous, t):
    out = {}
    active = None
    for r in rows:
        k = r["key"]
        record = previous[k]
        choice = record["chosen"]
        reason = record["reason"]
        stats = None
        if choice is not None:
            o = r["opts"][choice]
            if active != r["id"]:
                active = r["id"]
                scene = s.frame(w[active])
            stats = coverage(scene, Polygon(*r["start"]), Polygon(*o["shape"]), r["g"])
            if abs(stats["combined"] - o["f"]["tree"]) > 1e-9:
                raise ValueError(("window", k, stats, o["f"]["tree"]))
            choice, reason = route(o["f"], record["verification"], stats, t)
        out[k] = dict(
            chosen=choice,
            reason=reason,
            evidence=stats,
            shape=r["start"] if choice is None else r["opts"][choice]["shape"],
        )
    return out


def signature():
    return {
        str(k): digest(k)
        for k in [
            ORIGINAL,
            WORK / "canopy-original.py",
            stage.PRED,
            stage.LOCK,
            stage.first.LOCK,
            check.RULES,
            PRED,
            OUT / "canopy.md",
            __file__,
            WORK / "verified-items.json",
        ]
    }


def run():
    cv2.setNumThreads(1)
    if (
        read(stage.LOCK)["files"] != stage.frozen_files()
        or read(stage.first.LOCK)["files"] != stage.first.signatures()
    ):
        raise ValueError("input mismatch")
    windows_by_id = {z["id"]: z for z in read(windows.WINDOWS) + read(fresh.EXT)}
    t = read(check.RULES)["rule"]["threshold"]
    selected = read(stage.PRED)
    out = {}
    for f in [s.HOLD, s.TEST]:
        out.update(predict(read(f)["rows"], windows_by_id, selected, t))
    if set(out) != set(selected):
        raise ValueError("keys")
    seal(PRED, out)
    original = read(ORIGINAL)["files"]
    if original[__file__] != digest(WORK / "canopy-original.py") or original[str(PRED)] != digest(
        PRED
    ):
        raise ValueError("Empty-region safety check must preserve all frozen predictions")
    seal(LOCK, dict(files=signature(), threshold=t))
    print(digest(LOCK))


def score():
    if signature() != read(LOCK)["files"]:
        raise ValueError("source drift")
    prior = read(WORK / "verified-items.json")
    if digest(WORK / "verified-items.json") != read(OUT / "verified-scores.json")["items"]:
        raise ValueError("score drift")
    selected = read(PRED)
    goals = read(OUT / "comparison.json")["target"]
    sim = read(stage.first.PRED)["artificial"]
    batch = defaultdict(list)
    for k, a in prior.items():
        rec = selected[k]
        ref = "verified" if rec["chosen"] is not None else "before"
        q = rec["shape"]
        if q != a["drawings"][ref]:
            raise ValueError("geometry mismatch")
        a["drawings"]["final"] = q
        a["values"]["final"] = a["values"][ref]
        a["reason"] = rec["reason"]
        a["evidence"] = rec["evidence"]
        check_grade = judge.prior.measure(
            Polygon(*a["drawings"]["before"]), Polygon(*q), Polygon(*a["truth"]), a["g"]
        )
        if any(a["values"]["final"][f] != v for f, v in check_grade.items()):
            raise ValueError("score mismatch")
        batch[a["group"]].append(a)
        if k in goals:
            batch["target"].append(a)
        if a["group"] == "damaged":
            batch[sim[k]["mode"]].append(a)
        if a["alt"]:
            a["alternate"]["final"] = a["alternate"][ref]
            batch[a["group"] + "_photo"].append(dict(values=a["alternate"]))
    metrics = {k: judge.summarize(rows) for k, rows in batch.items()}
    changed = {
        k: [a["key"] for a in rows if a["values"]["final"]["changed"]]
        for k, rows in batch.items()
        if "key" in rows[0]
    }
    seal(ITEMS, prior)
    result = dict(items=digest(ITEMS), lock=digest(LOCK), stats=metrics, changed=changed)
    if result != dict(read(OUT / "final.json"), lock=digest(LOCK)):
        raise ValueError("Result changed")
    seal(SCORE, result)
    for k in [
        "target",
        "edited",
        "accepted",
        "previous",
        "challenge",
        "external",
        "damaged",
        "intact",
    ]:
        z = metrics[k]["final"]
        print(
            k,
            z["misses"],
            z["falseAdd"],
            z["falseCut"],
            z["iou"],
            z["changed"],
            changed[k] if k != "damaged" else "",
        )


def calibration():
    m, t = check.load()
    models, rules = check.fit.load()
    rows = [z for z in read(check.native.REAL)["rows"] if z["role"] == "calibration"]
    decisions = check.classify(rows, rules, models, m)
    w = {z["id"]: z for z in read(windows.WINDOWS)}
    outcomes = []
    for row, result in zip(rows, decisions, strict=True):
        i, _ = check.choose(result, t)
        if i is None:
            continue
        opt = row["opts"][i]
        stats = coverage(
            s.frame(w[row["id"]]), Polygon(*row["start"]), Polygon(*opt["shape"]), row["g"]
        )
        j, why = route(opt["f"], result["checks"][i], stats, t)
        outcomes.append(
            dict(
                id=row["id"],
                evidence=stats,
                reason=why,
                confirmed=j is not None,
                delta=opt["improvement"],
            )
        )
    seal(OUT / "calibration-check.json", dict(views=len(rows), retained=outcomes))
    print(outcomes)


if __name__ == "__main__":
    if "score" in sys.argv:
        score()
    elif "calibration" in sys.argv:
        calibration()
    else:
        run()
