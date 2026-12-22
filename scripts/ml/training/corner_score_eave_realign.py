"""Score the protected output and count lost vertices independently of lost area."""

from collections import Counter, defaultdict
from pathlib import Path

from . import protect_eave_realign as guard
from . import score_eave_realign as earlier
from .reserve_eave_realign import OUT, WORK, check, digest, read, save, source

DETAIL = WORK / "protected-scores.json"
REPORT = OUT / "results.json"


def evaluate():
    check()
    if guard.signature() != read(guard.LOCK) or read(earlier.REPORT)["files"][
        str(earlier.DETAIL)
    ] != digest(earlier.DETAIL):
        raise ValueError("Unverified evaluation")
    pairs = {
        (v["code"], v["kind"]): (group, v)
        for group, batch in read(earlier.DETAIL).items()
        for v in batch
    }
    results = defaultdict(list)
    for group, batch in read(guard.PRED).items():
        for r in batch:
            subset, old = pairs.pop((r["code"], r["kind"]))
            if group != old["group"]:
                raise ValueError("Different evaluation")
            y = source.poly(old["truth"])
            p = source.poly(r["shapes"]["before"])
            score = earlier.grade.score(r, y, old["number"])
            if score["values"]["before"] != old["values"]["before"] or (
                "joint" in score["values"] and score["values"]["joint"] != old["values"]["after"]
            ):
                raise ValueError("Pair mismatch")
            corners = {
                k: guard.loss(p, source.poly(a), y, r["g"]) for k, a in r["shapes"].items()
            }
            results[subset].append(dict(score, group=group, corners=corners, status=r["status"]))
    if pairs:
        raise ValueError("Incomplete score join")
    return dict(results)


def report(rows):
    def summarize(v):
        scores = earlier.grade.metrics(v)
        for k, s in scores.items():
            losses = [r["corners"][k] for r in v]
            worst = max(zip(losses, v, strict=True), key=lambda p: p[0]["removedM2"])
            s.update(
                lostVertices=sum(a["lost"] for a in losses),
                roofsLosingVertices=sum(a["lost"] > 0 for a in losses),
                largestLoss=round(max(a["peak"] for a in losses), 4),
                removedM2=round(sum(a["removedM2"] for a in losses), 4),
                worstRemoval=[worst[1]["code"], round(worst[0]["removedM2"], 4)]
                if worst[0]["removedM2"] > 0.0001
                else None,
            )
        return scores

    return dict(
        metrics={k: summarize(v) for k, v in rows.items()},
        status={k: dict(Counter(r["status"] for r in v)) for k, v in rows.items()},
        trials={
            part: {
                k: summarize(group)
                for k, v in rows.items()
                if (group := [r for r in v if r["group"] == part])
            }
            for part in ("confirmation", "unseen")
        },
        files={str(f): digest(f) for f in [guard.LOCK, earlier.REPORT, DETAIL, Path(__file__)]},
    )


if __name__ == "__main__":
    rows = evaluate()
    save(DETAIL, rows)
    result = report(rows)
    save(REPORT, result)
    for key, s in result["metrics"].items():
        print(
            key,
            [
                (
                    k,
                    v["misses"],
                    v["falseAdd"],
                    v["falseCut"],
                    v["iou"],
                    v["changed"],
                    v["lostVertices"],
                    v["removedM2"],
                )
                for k, v in s.items()
            ],
        )
