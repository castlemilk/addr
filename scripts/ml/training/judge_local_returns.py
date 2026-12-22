"""Join labels to the sealed decisions, never to the local inference inputs."""

from collections import Counter, defaultdict
from pathlib import Path

from shapely.geometry import shape

from . import final_connected_eaves as earlier
from . import select_local_returns as run
from .reserve_local_returns import OUT, WORK, digest, read, save

REPORT = OUT / "metrics.json"
DETAIL = WORK / "scores.json"
FIXED = "18e4c850c1b8404ed6dc99d42bc0348ac73fda221240abb2421e5304a5305a9d"


def score():
    if digest(run.LOCK) != FIXED or run.signature() != read(run.LOCK)["files"]:
        raise ValueError("Trial changed")
    pred = read(run.PRED)
    if digest(earlier.DETAIL) != read(earlier.REPORT)["files"][str(earlier.DETAIL)]:
        raise ValueError("Parent references")
    archive = read(earlier.DETAIL)
    lookup = {s["code"]: (name, s) for name in ("edited", "accepted") for s in archive[name]}
    if len(lookup) != 190:
        raise ValueError("Parent pairing")
    labels = read(run.inp.trainer.LABELS)["rows"]
    groups = defaultdict(list)
    for group, rows in pred.items():
        for r in rows:
            k = r["code"]
            if group == "local":
                cohort, old = lookup.pop(k)
                y = run.inp.source.poly(old["truth"])
                num = old["number"]
            else:
                cohort = group + "-" + r["kind"]
                if group != labels[k]["role"]:
                    raise ValueError(k)
                y = shape(labels[k]["full"])
                num = k
            s = run.judge.score(r, y, num)
            if group == "local" and any(
                s["values"]["before"][z] != old["values"]["after"][z]
                for z in ["iou", "maxM", "extra", "missing"]
            ):
                raise ValueError("Baseline " + k)
            p = run.inp.source.poly(r["shapes"]["before"])
            q = run.inp.source.poly(r["shapes"]["after"])
            s.update(status=r["status"], protection=run.corners.loss(p, q, y, r["g"]))
            groups[cohort].append(s)
    if lookup:
        raise ValueError("Dropped items")
    return dict(groups)


def summary(rows):
    out = {}
    for k, batch in rows.items():
        stats = run.judge.metrics(batch)
        misses = [r for r in batch if r["values"]["after"]["maxM"] > 0.35]
        stats.update(
            changes=[s["number"] for s in batch if s["values"]["after"]["changed"]],
            lostCorners=sum(s["protection"]["lost"] for s in batch),
            removed=sum(s["protection"]["removedM2"] for s in batch),
            noPass=sum(min(z["maxM"] for z in s["values"].values()) > 0.35 for s in misses),
            otherBetter=sum(
                max(z["iou"] for z in s["values"].values()) > s["values"]["after"]["iou"]
                for s in misses
            ),
            held=dict(Counter(s["status"] for s in misses)),
        )
        out[k] = stats
    return out


def main():
    rows = score()
    stats = summary(rows)
    save(DETAIL, rows)
    save(
        REPORT,
        dict(
            groups=stats,
            files={str(f): digest(f) for f in [Path(__file__), run.LOCK, earlier.REPORT, DETAIL]},
        ),
    )
    for k, v in stats.items():
        if k.startswith("train") or k.startswith("calibration"):
            continue
        print(k, v["after"], v["lostCorners"], v["changes"], v["noPass"], v["otherBetter"])


if __name__ == "__main__":
    main()
