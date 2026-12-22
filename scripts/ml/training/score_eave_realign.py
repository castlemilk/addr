"""Compare the complete decision with explicit failure, height and alignment diagnostics."""

from collections import Counter, defaultdict
from pathlib import Path

from . import combined_eave_realign as run
from . import measure_eave_realign as layers
from .reserve_eave_realign import OUT, WORK, check, digest, read, save, source

DETAIL = WORK / "joint-scores.json"
REPORT = OUT / "joint.json"
grade = run.masks.grade


def evaluate():
    check()
    if (
        run.signature() != read(run.LOCK)
        or digest(layers.DETAIL) != read(layers.REPORT)["files"][str(layers.DETAIL)]
    ):
        raise ValueError("Score input mismatch")
    labels = {
        (r["code"], r["kind"]): (k, r) for k, items in read(layers.DETAIL).items() for r in items
    }
    result = defaultdict(list)
    for group, rows in read(run.PRED).items():
        for r in rows:
            subset, old = labels.pop((r["code"], r["kind"]))
            y = source.poly(old["truth"])
            v = grade.score(r, y, old["number"])
            if old["source"] != group or old["values"]["before"] != v["values"]["before"]:
                raise ValueError("Mismatched case")
            if group == "local":
                v["type"] = {
                    k: layers.category(source.poly(r["shapes"][k]), y, r["g"])
                    for k in ("before", "after")
                }
            result[subset].append(dict(v, status=r["status"], group=group, score=r["score"]))
    if labels:
        raise ValueError("Incomplete evaluation")
    return dict(result)


def report(results):
    return dict(
        metrics={k: grade.metrics(v) for k, v in results.items()},
        counts={k: dict(Counter(r["status"] for r in v)) for k, v in results.items()},
        changes={
            k: [
                r["number"] if r["number"] is not None else r["code"]
                for r in rows
                if r["values"]["after"]["changed"]
            ]
            for k, rows in results.items()
            if k in ("edited", "accepted")
        },
        overrun={
            k: dict(Counter(r["type"][k] for r in results["edited"])) for k in ("before", "after")
        },
        trials={
            part: {
                k: grade.metrics(group)
                for k, v in results.items()
                if (group := [r for r in v if r["group"] == part])
            }
            for part in ("confirmation", "unseen")
        },
        files={str(f): digest(f) for f in (DETAIL, Path(__file__), layers.REPORT, run.LOCK)},
    )


if __name__ == "__main__":
    result = evaluate()
    save(DETAIL, result)
    out = report(result)
    save(REPORT, out)
    for k, m in out["metrics"].items():
        print(
            k,
            [
                (a, b["misses"], b["falseAdd"], b["falseCut"], b["iou"], b["wins"], b["worse"])
                for a, b in m.items()
            ],
        )
    print(out["changes"], out["overrun"])
