"""Offline comparison and candidate audit. References enter only after inference."""

import pickle
from collections import Counter, defaultdict

from shapely import Polygon

from . import apply_eave_context as inference
from . import judge_eave_context as prior
from . import judge_level_contours as judge
from . import offer_eave_context as offer
from .reserve_eave_context import INPUT, OUT, WORK, confirm, digest, read, seal

SHEET = WORK / "review.json"
RESULT = OUT / "comparison.json"


def audit(case, pool, ref, r, near):
    t = Polygon(*ref["truth"])
    good = []
    for rank, j in enumerate(case["ranking"], 1):
        o = pool["offers"][j]
        gap = t.hausdorff_distance(Polygon(*o["shape"])) * r["g"]
        if round(gap, 4) > 0.35:
            continue
        result = judge.score(dict(before=r["start"], draft=o["shape"]), ref["truth"], r["g"], near)[
            "draft"
        ]
        if result["falseAdd"] or result["falseCut"] or result["contact"]:
            continue
        good.append(dict(position=rank, kind=o["kind"], shape=o["shape"], score=result))
    return max(good, key=lambda a: a["score"]["iou"], default=None)


def main():
    lock = read(inference.LOCK)["files"]
    confirm(lock)
    if inference.signature() != lock:
        raise ValueError("Inference not locked")
    old = read(prior.ITEMS)
    if digest(prior.ITEMS) != read(prior.STATS)["ledger"]:
        raise ValueError("Changed first trial")
    previous = read(inference.pred.PRED)
    rows = read(INPUT)["rows"] | inference.panel.panel()[0]
    pred = read(inference.PRED)["rows"]
    refs = read(prior.REFERENCE)
    bank = pickle_load()
    groups = defaultdict(list)
    out = {}
    reasons = Counter()
    for k, r in rows.items():
        v = pred[k]
        ref = refs[k]
        near = offer.others(rows, r)
        shapes = dict(before=r["start"], typed=v["final"])
        values = judge.score(shapes, ref["truth"], r["g"], near)
        category = ref["group"]
        active = k in old
        if not active and category == "previous" and ref["drawings"]["final"] != r["start"]:
            raise ValueError("Bad start")
        draft = None
        if active:
            values["trial"] = old[k]["values"]["final"]
            if old[k]["near"] and old[k]["near"]["passing"]:
                draft = audit(previous[k], bank[k], ref, r, near)
            if values["before"]["maxM"] > 0.35:
                reasons[
                    "recovered"
                    if values["typed"]["maxM"] <= 0.35
                    else "no passing option"
                    if not old[k]["near"] or not old[k]["near"]["passing"]
                    else "unsafe"
                    if not draft
                    else "safe candidate missed"
                ] += 1
        groups[category].append(dict(values=values))
        out[k] = dict(group=category, source=r["source"], values=values, draft=draft)
    seal(SHEET, out)
    stats = {k: judge.summarize(v) for k, v in groups.items()}
    changed = [k for k, v in out.items() if v["values"]["typed"]["changed"]]
    seal(
        RESULT,
        dict(
            scores=stats,
            changed=changed,
            misses=dict(reasons),
            files=inference.files(
                SHEET, inference.LOCK, prior.REFERENCE, prior.ITEMS, prior.STATS, __file__
            ),
        ),
    )
    for tag, s in stats.items():
        print(
            tag,
            s["before"]["misses"],
            s["typed"]["misses"],
            s["typed"]["falseAdd"],
            s["typed"]["falseCut"],
            s["typed"]["iou"],
        )
    print(dict(reasons), changed[:24])


def pickle_load():
    return pickle.loads(offer.CACHE.read_bytes())


if __name__ == "__main__":
    main()
