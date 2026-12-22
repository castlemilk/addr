"""Compare fixed-coordinate footprints, and the independently requested highest level."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely.geometry import shape

from . import freeze_connected_eaves as run
from . import result_eave_realign as parent
from .measure_eave_realign import category
from .reserve_connected_eaves import OUT, WORK, check, data, digest, read, save

grade = run.grade
poly = run.source.poly
REPORT = OUT / "comparison.json"
DETAIL = WORK / "scores.json"


def evaluate(args):
    name, r, y, number, group = args
    g = r["g"]
    upper = name in ("upper", "single")
    all_shapes = r["upper" if upper else "shapes"]
    p = poly(all_shapes["before"])
    q = poly(all_shapes["after"])
    if not upper:
        main, low = poly(r["main"]), shape(r["lower"])
        if ((main | low) ^ q).area * g * g > 1e-5 or (main & low).area * g * g > 1e-5:
            raise ValueError("Partition discrepancy")
    if group != "local" and not upper:
        all_shapes = {
            k: all_shapes[k]
            for k in ("before", "after", "calibrated", "review", "registered", "cover")
        }
    values = {}
    measured = {}
    for k, d in all_shapes.items():
        trial = poly(d)
        if trial.wkb not in measured:
            measured[trial.wkb] = grade.measure(p, trial, y, g)
        values[k] = measured[trial.wkb]
    cat = (
        {t: category(poly(all_shapes[t]), y, g) for t in ("before", "after")}
        if group == "local"
        else {}
    )
    return name, dict(
        code=r["code"],
        group=group,
        kind=r["kind"],
        number=number,
        values=values,
        truth=run.source.dump(y) if group == "local" else None,
        category=cat,
        lost=run.corners.loss(p, q, y, g)
        if values["after"]["changed"]
        else dict(lost=0, removedM2=0.0),
        status=r["status"],
        lowerM2=shape(r["lower"]).area * g * g,
    )


def jobs(pred, history):
    for rec in pred["local"]:
        k, old = history[rec["code"]]
        yield k, rec, poly(old["truth"]), old["number"], "local"
    for group in ("confirmation", "unseen"):
        expected = data(group)
        lookup = {(a["code"], a["kind"]): a for a in pred[group]}
        if len(lookup) != len(pred[group]):
            raise ValueError("Duplicate input")
        for i in read(run.first.META)[group]["indices"]:
            row = expected[i]
            x = row["input"]
            whole = lookup.get((x["id"], "intact"))
            for k, p, y in run.first.experiments(row, i, group):
                if k == "upper":
                    r = whole
                else:
                    r = lookup.pop((x["id"], k))
                if r["photo"] != x["image"] or not poly(r["shapes"]["before"]).equals(p):
                    raise ValueError("Unpaired input")
                if k == "intact":
                    if row["reference"]["levelCount"] == 1:
                        yield "single", r, p, None, group
                yield k, r, y, None, group
        if lookup:
            raise ValueError("Omitted case")


def result():
    check()
    if (
        read(run.LOCK) != run.signature()
        or digest(parent.DETAIL) != read(parent.REPORT)["files"][str(parent.DETAIL)]
    ):
        raise ValueError("Source drift")
    previous = read(parent.DETAIL)
    history = {a["code"]: (k, a) for k in ("edited", "accepted") for a in previous[k]}
    todo = list(jobs(read(run.PRED), history))
    results = defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        for k, a in pool.map(evaluate, todo, chunksize=40):
            if a["group"] == "local":
                before = history.pop(a["code"])[1]["values"]["after"]
                if any(
                    abs(before[m] - a["values"]["before"][m]) > 1e-8
                    for m in ("iou", "maxM", "extra", "missing")
                ):
                    raise ValueError("Wrong baseline")
            results[k].append(a)
    if history or [
        len(results[k])
        for k in ("edited", "accepted", "intact", "connected", "shift", "upper", "single")
    ] != [56, 134, 1018, 1018, 1018, 83, 914]:
        raise ValueError("Incomplete cohort")
    return dict(results)


def report(results):
    return dict(
        metrics={k: grade.metrics(batch) for k, batch in results.items()},
        buckets={
            k: {
                t: dict(Counter(r["category"][t] for r in results[k]))
                for t in ("before", "after")
            }
            for k in ("edited", "accepted")
        },
        corners={
            k: dict(
                lost=sum(r["lost"]["lost"] for r in batch),
                roofs=sum(r["lost"]["lost"] > 0 for r in batch),
                removedM2=sum(r["lost"]["removedM2"] for r in batch),
            )
            for k, batch in results.items()
        },
        sites={
            group: {
                k: grade.metrics([r for r in batch if r["group"] == group])
                for k, batch in results.items()
                if k not in ("edited", "accepted")
            }
            for group in ("confirmation", "unseen")
        },
        files={str(p): digest(p) for p in [Path(__file__), parent.REPORT, run.LOCK, DETAIL]},
    )


if __name__ == "__main__":
    rows = result()
    save(DETAIL, rows)
    out = report(rows)
    save(REPORT, out)
    for name, t in out["metrics"].items():
        print(name, t["after"])
