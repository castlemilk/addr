"""Grade final delivered shapes, drafts and decoder-only diagnostics in their correct frames."""

import csv
from collections import Counter, defaultdict

import cv2
import numpy as np
from shapely.geometry import shape

from . import judge_whole_eaves as judge
from . import protect_eave_realign as protect
from . import run_straight_runs as run
from .fit_straight_runs import (
    HISTORY,
    OLD,
    OUT,
    SIDES,
    WORK,
    digest,
    measure,
    model,
    raster,
    read,
    save,
    src,
)

REPORT = OUT / "comparison.json"
DETAIL = WORK / "results.json"
CSV = OUT / "changes.csv"
METHODS = ("before", "after", "trial")


def count_mask(bits):
    contours = cv2.findContours(bits.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    return sum(len(c) for c in contours)


def surfaces(rows):
    labels = read(src.trainer.LABELS)["rows"]
    prev = read(OLD / "surfaces.json")["groups"]
    groups = defaultdict(list)
    for t, r in zip(src.observations()["check"], rows, strict=True):
        k, kind = t["code"], t["kind"]
        if (k, kind) != (r["code"], r["kind"]) or labels[k]["role"] != "check":
            raise ValueError("Fold drift")
        _, _, d = src.load_case(t)
        rec = dict(code=k, kind=kind)
        for i, name in enumerate(SIDES):
            y = raster(shape(labels[k][name]), d)
            old = d["field"][:, :, i] > 0.5
            q = src.source.poly(r["shapes"][name])
            new = raster(q, d)
            if abs(measure(old, y) - prev[kind][k][name][1]) > 1e-10:
                raise ValueError("Reference changed")
            rec[name] = dict(
                before=measure(old, y),
                after=measure(new, y),
                raw=count_mask(old),
                straight=model.count(q),
            )
        groups[kind].append(rec)
    output = {}
    for kind, batch in groups.items():
        output[kind] = {}
        for name in SIDES:
            m = [z[name] for z in batch]
            output[kind][name] = dict(
                n=len(m),
                **{key: float(np.mean([z[key] for z in m])) for key in ("before", "after")},
                **{key: sum(z[key] for z in m) for key in ("raw", "straight")},
            )
    return groups, output


def evaluate():
    seal = read(run.LOCK)
    if seal["files"] != run.inputs() or seal["predictions"] != digest(run.OUTPUT):
        raise ValueError("Drift")
    predictions = read(run.OUTPUT)
    previous = read(HISTORY / "comparison.json")
    target = {r["code"]: (group, r) for group in ("edited", "accepted") for r in previous[group]}
    if len(target) != 190:
        raise ValueError("Bad benchmark")
    sets = defaultdict(list)
    for r in predictions:
        if r["group"] != "local":
            continue
        group, s = target.pop(r["code"])
        y = src.source.poly(s["truth"])
        x = judge.score(dict(r, shapes={k: r["shapes"][k] for k in METHODS}), y, s["number"])
        if any(
            x["values"]["before"][key] != s["values"]["after"][key]
            for key in ["maxM", "iou", "extra", "missing"]
        ):
            raise ValueError("Baseline changed")
        p = src.source.poly(r["shapes"]["before"])
        g = r["g"]
        for name, v in x["values"].items():
            q = src.source.poly(r["shapes"][name])
            v.update(
                edges=model.count(q),
                moved=(p ^ q).area * g * g,
                protection=protect.loss(p, q, y, g),
            )
        x["status"] = r["status"]
        sets[group].append(x)
    if target or (len(sets["edited"]), len(sets["accepted"])) != (56, 134):
        raise ValueError("Missing rows")
    groups = {}
    for group, batch in sets.items():
        m = judge.metrics(batch)
        for k, v in m.items():
            w = [x["values"][k] for x in batch]
            v.update(
                edges=sum(z["edges"] for z in w),
                simpler=sum(
                    z["edges"] < s["values"]["before"]["edges"]
                    for s, z in zip(batch, w, strict=True)
                ),
                lostCorners=sum(z["protection"]["lost"] for z in w),
                worst=max(z["maxM"] for z in w),
                overrun=sum(z["extra"] > z["missing"] for z in w),
            )
        groups[group] = m
    detail, stats = surfaces([r for r in predictions if r["group"] == "check"])
    full = dict(**sets, surfaces=detail)
    summary = dict(
        lock=digest(run.LOCK),
        groups=groups,
        surfaces=stats,
        routing=dict(Counter(x["status"] for batch in sets.values() for x in batch)),
    )
    return full, summary


def main():
    src.init()
    full, summary = evaluate()
    save(DETAIL, full)
    save(REPORT, summary)
    fields = ("edges", "iou", "missing", "extra", "maxM", "falseAdd", "falseCut")
    with CSV.open("x") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["cohort", "number", "code", "decision"]
            + [k + "_" + z for k in METHODS for z in fields]
        )
        for group in ["edited", "accepted"]:
            for r in full[group]:
                writer.writerow(
                    [group, r["number"], r["code"], r["status"]]
                    + [r["values"][k][z] for k in METHODS for z in fields]
                )
    print(summary["routing"])
    for name, group in summary["groups"].items():
        print(
            name,
            [
                (
                    k,
                    x["edges"],
                    x["misses"],
                    x["falseAdd"],
                    x["falseCut"],
                    x["iou"],
                    x["lostCorners"],
                )
                for k, x in group.items()
            ],
        )
    print(summary["surfaces"]["intact"])


if __name__ == "__main__":
    main()
