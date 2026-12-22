"""Paired replay of the anchored restoration and stable partition trial."""

from collections import Counter

from . import score_eave_layers as score
from . import stable_eave_layers as next_run
from .reserve_eave_layers import OUT, WORK, digest, read, save
from .score_eave_routing import LIMIT, grade, summary

REPORT = OUT / "comparison.json"
DETAILS = WORK / "comparison.json"


def local():
    items = read(next_run.OUTPUT)
    first = list(score.local_targets())
    for (_, target, old), r in zip(first, items, strict=True):
        if old["code"] != r["code"]:
            raise ValueError("Unmatched local ID")
        row = score.compare(r, target)
        row["group"] = old["group"]
        row["values"]["first"] = old["values"]["after"]
        yield row


def assess(r, target, full):
    p, q = score.outlines(r)
    level = r.get("layers", {})
    primary, low = next_run.pieces(q, level)
    g = r["g"]
    y = full.difference(target)
    hit = low.intersection(y).area
    return dict(
        split=not low.is_empty,
        wrong=not low.is_empty and hit < 0.65 * low.area,
        found=not low.is_empty and hit >= 0.65 * max(y.area, low.area),
        options=bool(level.get("n")),
        rechecked=bool(level.get("subpixel")),
        coveredM2=round(hit * g * g, 3),
        outsideM2=round((low.area - hit) * g * g, 3),
        lowerM2=round(y.area * g * g, 3),
        result=grade(p, primary, target, g),
    )


def aggregate(rows):
    result = summary(rows)
    for stage in ("first", "after"):
        result[stage].update(
            {
                k: round(sum(r[stage][k] for r in rows), 3)
                for k in (
                    "split",
                    "wrong",
                    "found",
                    "coveredM2",
                    "outsideM2",
                    "lowerM2",
                    "options",
                    "rechecked",
                )
            }
        )
        result[stage]["worse"] = sum(
            r["values"][stage]["iou"] < r["values"]["before"]["iou"] for r in rows
        )
    return result


def evaluate():
    if next_run.signature() != read(next_run.LOCK):
        raise ValueError("Unsealed follow-up")
    next_run.verify_sets()
    cases = list(local())
    cohorts = {
        k: score.groups([r for r in cases if r["group"] == k]) for k in ("edited", "accepted")
    }
    stages = Counter()
    for row in cases:
        if row["values"]["after"]["maxM"] > LIMIT:
            if row["changed"]:
                stages["partial extension"] += 1
            elif row["decision"] != "unchanged":
                stages[row["decision"]] += 1
            elif row["frame"] == "shift":
                stages["possible shift"] += 1
            else:
                stages["no accepted repair"] += 1
    summary_by_set = {}
    matches = {}
    combined = []
    for name, items in read(next_run.SURVEY).items():
        results = []
        for (a, b), ref in zip(items, next_run.inputs(name), strict=True):
            if (
                a["code"] != b["code"]
                or b["code"] != ref["reference"]["id"]
                or b["sha"] != ref["reference"]["photo"]
            ):
                raise ValueError("Unmatched survey")
            policy = ref["reference"]["policy"]
            if policy not in ("separate", "intact"):
                continue
            top, full = score.fit.truth(ref)
            x, y = [assess(c, top, full) for c in (a, b)]
            v = grade(*score.outlines(b), top, b["g"])
            first = x.pop("result")
            after = y.pop("result")
            results.append(
                dict(
                    code=b["code"],
                    policy=policy,
                    first=x,
                    after=y,
                    values=dict(before=v, first=first, after=after),
                )
            )
        combined.extend(results)
        matches[name] = results
        summary_by_set[name] = {
            label: aggregate([s for s in results if s["policy"] == label])
            for label in ("intact", "separate")
        }
    return dict(
        lock=digest(next_run.LOCK),
        local=cases,
        metrics=cohorts,
        stages=dict(stages),
        survey=summary_by_set,
        pooled={
            k: aggregate([s for s in combined if s["policy"] == k])
            for k in ("intact", "separate")
        },
    ), matches


def main():
    report, details = evaluate()
    save(DETAILS, details)
    save(REPORT, dict(**report, details=digest(DETAILS)))
    print(report["metrics"]["edited"], report["stages"])


if __name__ == "__main__":
    main()
