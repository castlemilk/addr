"""Run both sorted branches without opening benchmark labels. Use the same earlier candidate and adjacency vetoes."""

import sys

from . import predict_eave_intersections as first
from . import verify_eave_intersections as checker
from .reserve_eave_intersections import OUT, WORK, digest, read, seal

PRED = WORK / "checked.json"
LOCK = OUT / "checked-groups-lock.json"


def frozen_files():
    return {
        str(k): digest(k)
        for k in [first.PRED, first.LOCK, checker.RULES, checker.MODEL, PRED, __file__]
    }


def run():
    if first.signatures() != read(first.LOCK)["files"]:
        raise ValueError("parent mismatch")
    models, rule = checker.fit.load()
    verifier, t = checker.load()
    before = read(first.PRED)
    out = {}
    for key, src in [("archive", first.s.HOLD), ("artificial", first.s.TEST)]:
        rows = read(src)["rows"]
        candidates = checker.classify(rows, rule, models, verifier)
        for rec in candidates:
            k = rec["key"]
            old = before[key][k]
            selected, reason = checker.choose(rec, t)
            if selected is not None and selected != old["picks"]["after"]:
                selected, reason = None, "prior conflict"
            result = old["drawings"]["after" if selected is not None else "before"]
            out[k] = dict(
                chosen=selected,
                reason=reason,
                final=result,
                verification=rec["checks"][rec["initial"]] if rec["initial"] is not None else None,
            )
    if len(out) != sum(len(v) for v in before.values()):
        raise ValueError("duplicate")
    seal(PRED, out)
    seal(LOCK, dict(files=frozen_files(), threshold=t))
    print(digest(LOCK))


def judge():
    from collections import defaultdict

    from shapely import Polygon

    from . import judge_eave_intersections as scorer
    from .reserve_eave_intersections import SPLIT

    if read(LOCK)["files"] != frozen_files() or first.signatures() != read(first.LOCK)["files"]:
        raise ValueError("drift")
    results = read(scorer.ITEMS)
    if read(scorer.TABLE)["items"] != digest(scorer.ITEMS):
        raise ValueError("scoring mismatch")
    original = read(OUT / "checked-lock.json")["files"]
    if original[str(PRED)] != digest(PRED) or original[__file__] != digest(
        WORK / "checked-original.py"
    ):
        raise ValueError("original lock")
    damage = read(first.PRED)["artificial"]
    checked = read(PRED)
    targets = read(SPLIT)["targets"]
    samples = defaultdict(list)
    alt = defaultdict(list)
    for k, v in checked.items():
        row = results[k]
        g = row["g"]
        stage = "after" if v["chosen"] is not None else "before"
        if row["drawings"][stage] != v["final"]:
            raise ValueError(k)
        row["drawings"]["verified"] = v["final"]
        row["values"]["verified"] = row["values"][stage]
        z = scorer.original.measure(
            Polygon(*row["drawings"]["before"]), Polygon(*v["final"]), Polygon(*row["truth"]), g
        )
        if any(row["values"]["verified"][c] != v for c, v in z.items()):
            raise ValueError("grade parity")
        row["verification"] = v["reason"]
        group = row["group"]
        samples[group].append(row)
        if k in targets:
            samples["target"].append(row)
        if group == "damaged":
            samples[damage[k]["mode"]].append(row)
        if row["alt"]:
            row["alternate"]["verified"] = row["alternate"][stage]
            alt[group + "_photo"].append(dict(values=row["alternate"]))
    sample_stats = {k: scorer.judge.summarize(b) for k, b in {**samples, **alt}.items()}
    revised = {
        k: [s["key"] for s in b if s["values"]["verified"]["changed"]] for k, b in samples.items()
    }
    seal(WORK / "verified-items.json", results)
    seal(
        OUT / "verified-scores.json",
        dict(
            items=digest(WORK / "verified-items.json"),
            lock=digest(LOCK),
            stats=sample_stats,
            changed=revised,
        ),
    )
    for name in [
        "target",
        "edited",
        "accepted",
        "previous",
        "challenge",
        "external",
        "damaged",
        "intact",
    ]:
        m = sample_stats[name]["verified"]
        print(
            name,
            m["misses"],
            m["falseAdd"],
            m["falseCut"],
            m["contact"],
            m["iou"],
            m["changed"],
            revised[name] if name != "damaged" else "",
        )


if __name__ == "__main__":
    if "judge" in sys.argv:
        judge()
    else:
        run()
