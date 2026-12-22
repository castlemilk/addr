"""Replay the offset experiment. No changes to the first challenge, labels or geometry."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import anchor_eave_fascia as fit
from . import judge_eave_fascia as earlier
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_eave_fascia import CHECK, OUT, REPLAY, WORK

run = earlier.run
PRED = WORK / "other.json"
LOCK = OUT / "other-lock.json"
REPORT = OUT / "other-results.json"
SCORES = WORK / "other-scores.json"


def bind(group, rows):
    if group == "local":
        for x, (r, _, _, rgb) in zip(rows, run.parent.first.bound_inputs(), strict=True):
            if (x["input"]["code"], x["input"]["sha"]) != (r["code"], r["sha"]):
                raise ValueError("Source changed")
            yield x, rgb
        return
    items = {x["id"]: x for x in old.source(group)}
    for x in rows:
        r = x["input"]
        photo = items[r["code"]]
        if photo["image"]["sha256"] != r["sha"]:
            raise ValueError("Swiss image changed")
        yield (
            x,
            np.asarray(archive.bank.image(photo))
            if r.get("evidence", {}).get("correct")
            else None,
        )


def action(x, rgb, weights):
    r = x["input"]
    vote = fit.predict(x, rgb, weights)
    ends = x["decision"].get("corners", [])
    agree = len(ends) == 2 and min(ends) >= 0.5
    # Draw only with both turns and an independently registered pass.
    decision = vote["action"] == "draw" and agree
    review = agree and vote.get("score", 0) >= 0.5 and not decision
    return dict(
        code=r["code"],
        vote=vote,
        draw=decision,
        review=review,
        ring=r["after"] if decision else r["before"],
    )


def signature():
    if read(run.LOCK) != run.signature():
        raise ValueError("Parent drift")
    fit.load()
    return {
        str(p): digest(p)
        for p in [Path(__file__), run.LOCK, earlier.REPORT, earlier.SCORES, PRED, fit.SPEC]
    }


def freeze():
    weights = fit.load()
    results = {
        k: [action(x, rgb, weights) for x, rgb in bind(k, rows)]
        for k, rows in read(run.PRED).items()
    }
    save(PRED, results)
    save(LOCK, signature())
    print(digest(LOCK))


def judge():
    if read(LOCK) != signature():
        raise ValueError("Stale lock")
    rows = read(run.PRED)
    prev = read(earlier.SCORES)
    report = read(earlier.REPORT)
    if report["lock"] != digest(run.LOCK) or report["scores"] != digest(earlier.SCORES):
        raise ValueError("Changed earlier outcomes")
    result = {}
    for k, items in read(PRED).items():
        scores = []
        if k == "local":
            targets = [
                (meta["code"], truth) for _, truth, meta in archive.prior.score.local_targets()
            ]
        else:
            targets = [
                (r["input"]["code"], Polygon(r["input"]["before"]))
                for r in rows[k][::2]
                for _ in range(2)
            ]
        for z, x, (key, y), m in zip(items, rows[k], targets, prev[k], strict=True):
            r = x["input"]
            if key != r["code"] or key != z["code"] or key != m["code"]:
                raise ValueError("Wrong case")

            def grade(p, r=r, y=y):
                return earlier.metric.local(dict(r, after=p), y)["values"]["after"]

            new = grade(z["ring"])
            if new != m["values"]["first" if z["draw"] else "strict"] and new != grade(
                r["before"]
            ):
                raise ValueError("Changed decision")
            vals = dict(
                strict=m["values"]["strict"],
                both=m["values"]["after"],
                other=grade(r["after"] if z["vote"]["action"] == "draw" else r["before"]),
                after=new,
                assisted=grade(r["after"]) if z["review"] else new,
            )
            scores.append(dict(code=key, values=vals, group=m["group"], review=z["review"]))
        result[k] = scores
    metrics = {}
    for g, names, tags in [
        ("local", ["local"], ["edited", "accepted"]),
        ("replay", REPLAY, ["intact", "simulated"]),
        ("reserved", CHECK, ["intact", "simulated"]),
    ]:
        for t in tags:
            group = [x for k in names for x in result[k] if x["group"] == t]
            metrics[g + "-" + t] = earlier.summary(group)
            print(
                g,
                t,
                [
                    (k, m["misses"], m["falseCut"], m["iou"])
                    for k, m in metrics[g + "-" + t].items()
                ],
                sum(x["review"] for x in group),
            )
    save(SCORES, result)
    save(REPORT, dict(lock=digest(LOCK), scores=digest(SCORES), metrics=metrics))


if __name__ == "__main__":
    freeze()
    judge()
