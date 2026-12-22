"""Same frozen human edits and controls. Explicit upper-level targets have a separate score."""

from collections import Counter, defaultdict
from pathlib import Path

from . import freeze_eave_realign as run
from . import judge_whole_eaves as grade
from . import score_visible_eaves as previous
from .reserve_eave_realign import OUT, WORK, check, data, digest, read, save, source
from .sample_eave_realign import variants

DETAIL = WORK / "scores.json"
REPORT = OUT / "comparison.json"


def evaluate():
    check()
    if read(run.LOCK) != run.signature():
        raise ValueError("Unsealed")
    if read(previous.REPORT)["files"][str(previous.SCORES)] != digest(previous.SCORES):
        raise ValueError("Prior results changed")
    parent = read(previous.SCORES)
    local = {r["code"]: (k, r) for k in ("accepted", "edited") for r in parent[k]}
    pred = read(run.PRED)
    rows = defaultdict(list)
    for r in pred["local"]:
        group, prev = local[r["code"]]
        truth = source.poly(prev["truth"])
        score = grade.score(r, truth, prev["number"])
        a, b = score["values"]["before"], prev["values"]["after"]
        if any(a[k] != b[k] for k in ("maxM", "iou", "extra", "missing")):
            raise ValueError("Unexpected starting geometry")
        possible = []
        for j, c in enumerate(r["proposals"]):
            q = grade.measure(
                source.poly(r["shapes"]["before"]), source.poly(c["poly"]), truth, r["g"]
            )
            if a["iou"] < q["iou"] and not q["falseCut"] and not q["falseAdd"]:
                possible.append(dict(index=j, iou=q["iou"], maxM=q["maxM"], kind=c["kind"]))
        rows[group].append(dict(score, status=r["status"], better=possible))
    for group in ("unseen", "confirmation"):
        indices = read(run.trainer.samples.SEAL)["groups"][group]["indices"]
        source_rows = data(group)
        expected = [
            (source_rows[i]["input"], tag, p, y)
            for i in indices
            for tag, p, y in variants(source_rows[i], i, group)
        ]
        for (x, k, p, y), r in zip(expected, pred[group], strict=True):
            if (
                r["kind"] != k
                or r["code"] != x["id"]
                or not source.poly(r["shapes"]["before"]).equals(p)
                or x["image"] != r["image"]
            ):
                raise ValueError("Unpaired input")
            score = grade.score(r, y)
            rows[k].append(dict(score, status=r["status"], tile=x["tile"], set=group))
    if len(rows["edited"]) != 56 or len(rows["accepted"]) != 134:
        raise ValueError("Lost local rows")
    return dict(rows)


def summarize(rows):
    return dict(
        metrics={k: grade.metrics(vals) for k, vals in rows.items()},
        status={k: dict(Counter(r["status"] for r in vals)) for k, vals in rows.items()},
        changed={
            group: {
                k: [x["number"] for x in rows[group] if x["values"][k]["changed"]]
                for k in ("learned", "protected", "upper")
            }
            for group in ["edited", "accepted"]
        },
        trials={
            t: {
                k: grade.metrics(sub)
                for k, vals in rows.items()
                if (sub := [x for x in vals if x.get("set") == t])
            }
            for t in ["confirmation", "unseen"]
        },
        files={
            str(f): digest(f)
            for f in [
                DETAIL,
                run.LOCK,
                Path(__file__),
                Path(grade.__file__),
                Path(grade.scoring.__file__),
                previous.REPORT,
            ]
        },
    )


if __name__ == "__main__":
    rows = evaluate()
    save(DETAIL, rows)
    report = summarize(rows)
    save(REPORT, report)
    for k, m in report["metrics"].items():
        print(
            k,
            [
                (a, v["n"], v["misses"], v["falseAdd"], v["falseCut"], v["iou"], v["changed"])
                for a, v in m.items()
            ],
        )
    print(report["changed"])
