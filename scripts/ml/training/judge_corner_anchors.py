"""Compare sealed decisions on original references in the original unshifted frame."""

import csv
from collections import Counter, defaultdict

import numpy as np
from shapely.geometry import shape

from ..roof_extent_repairs import mask
from ..roof_straight_runs import count
from . import judge_whole_eaves as grade
from . import protect_eave_realign as corners
from . import run_corner_anchors as run
from .train_corner_anchors import OUT, PRIOR, WORK, digest, read, save

DETAIL = WORK / "results.json"
REPORT = OUT / "comparison.json"
CSV = OUT / "roofs.csv"
ARMS = ["before", "colour", "fused", "after", "review", "free", "anchored", "option"]


def detector(k, p, y):
    # Compare original-grid masks at the same detection threshold and with the same identity rule.
    def score(z):
        if len(z) == 0:
            return dict(found=False, iou=0.0)
        a = mask(p, z.shape[1:]) > 0
        b = mask(y, z.shape[1:]) > 0
        idx = np.argmax((z & a).sum((1, 2)) / np.maximum((z | a).sum((1, 2)), 1))
        chosen = z[idx]
        if (chosen & a).sum() <= 0.12 * (chosen | a).sum():
            return dict(found=False, iou=0.0)
        return dict(found=True, iou=float((chosen & b).sum() / (chosen | b).sum()))

    file = WORK / "onnx" / (k + ".npz")
    result = {}
    if file.exists():
        with np.load(file) as raw:
            result["export"] = score(raw["masks"])
    with np.load(WORK / "sam" / (k + ".npz")) as raw:
        result["checkpoint"] = score(raw["p0"][raw["s0"] >= 0.45] >= 128)
    return result


def summarize(records):
    stats = grade.metrics(records)
    for name, row in stats.items():
        values = [v["values"][name] for v in records]
        row.update(
            edges=sum(v["edges"] for v in values),
            lostCorners=sum(v["lostCorners"] for v in values),
            worst=max(v["maxM"] for v in values),
        )
    return stats


def evaluate():
    lock = read(run.LOCK)
    if lock["files"] != run.signature() or digest(run.PRED) != lock["output"]:
        raise ValueError("Prediction drift")
    previous = read(PRIOR / "results.json")
    pool = {r["code"]: (group, r) for group in ("edited", "accepted") for r in previous[group]}
    labels = read(run.fit.MARKS)["rows"]
    groups = defaultdict(list)
    detectors = defaultdict(list)
    status = Counter()
    for row in read(run.PRED):
        key = row["code"]
        islocal = row["kind"] == "local"
        if islocal:
            group, prior = pool.pop(key)
            y = run.io.poly(prior["truth"])
            num = prior["number"]
            status[row["audit"]["status"]] += 1
        else:
            z = labels[key]
            if z["role"] != "check" or not z["eligible"]:
                raise ValueError("Check partition")
            group = "intact" if row["kind"] == "intact" else "challenge"
            y = shape(z["full"])
            num = key
        score = grade.score(row, y, num)
        p = run.io.poly(row["shapes"]["before"])
        if islocal:
            base = score["values"]["before"]
            frozen = prior["values"]["before"]
            if (
                abs(base["iou"] - frozen["iou"]) > 0.000002
                or abs(base["maxM"] - frozen["maxM"]) > 0.00011
            ):
                raise ValueError("Shifted baseline " + key)
            score["detector"] = detector(row["photo"]["sha256"], p, y)
            if "export" in score["detector"]:
                detectors["panel"].append(score["detector"])
            detectors[group].append(score["detector"])
        for k, m in score["values"].items():
            new = run.io.poly(row["shapes"][k])
            m.update(edges=count(new), lostCorners=corners.loss(p, new, y, row["g"])["lost"])
        score["audit"] = row["audit"]
        groups[group].append(score)
    if pool or [len(groups[k]) for k in ("edited", "accepted", "intact")] != [56, 134, 6]:
        raise ValueError("Missing rows")
    scores = {k: summarize(v) for k, v in groups.items()}
    expected = read(run.fit.PARENT / "retained.json")
    for k in ("edited", "accepted"):
        if any(
            scores[k]["before"][name] != expected[k]["after"][name]
            for name in ("misses", "edges", "iou", "falseAdd", "falseCut")
        ):
            raise ValueError(k)
    pairs = {
        group: {
            k: dict(
                n=len(v),
                found=sum(x[k]["found"] for x in v),
                iou=float(np.mean([x[k]["iou"] for x in v])),
            )
            for k in (["export", "checkpoint"] if group == "panel" else ["checkpoint"])
        }
        for group, v in detectors.items()
    }
    return groups, dict(outputs=digest(run.LOCK), groups=scores, mask=pairs, routes=dict(status))


def main():
    detail, summary = evaluate()
    save(DETAIL, detail)
    save(REPORT, summary)
    fields = ("maxM", "iou", "missing", "extra", "edges", "falseAdd", "falseCut", "lostCorners")
    with CSV.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["cohort", "roof", "code", "decision"]
            + [name + "_" + v for name in ARMS for v in fields]
        )
        for group in ("edited", "accepted"):
            for row in detail[group]:
                writer.writerow(
                    [group, row["number"], row["code"], row["audit"]["status"]]
                    + [row["values"][name][v] for name in ARMS for v in fields]
                )
    for group, arms in summary["groups"].items():
        print(
            group,
            [
                (k, v["misses"], v["falseAdd"], v["falseCut"], v["iou"], v["lostCorners"])
                for k, v in arms.items()
                if k in ["before", "after", "colour", "fused", "review"]
            ],
        )
    print(summary["mask"])


if __name__ == "__main__":
    main()
