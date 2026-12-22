"""Apply the frozen eave model before scoring. Run the identical corner generator for both methods."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from ..roof_corner_completion import complete_corners, feasible
from ..roof_level_support import sample, segments
from ..roof_missing_wings import proposals
from .replay_canopy_corners import (
    BASE as ASSOCIATION,
)
from .replay_canopy_corners import (
    LOCAL,
    PREV,
    PRIOR,
    envelopes,
    polygon,
    simulated_cuts,
)
from .replay_wing_continuity import aggregate, measure
from .train_corner_completion import (
    BASE,
    GROUPS,
    OUT,
    WORK,
    digest,
    read,
    roster,
    splits,
    survey,
    weights,
    write,
)


def start():
    global model
    cv2.setNumThreads(1)
    model = weights()


def run(p, rgb, g, lines):
    return complete_corners(p, rgb, g, model, lines)


def image_info(r):
    return dict(src=os.path.relpath(r["image"]["path"], OUT), photo=r["image"]["sha256"])


def green(rgb, pts):
    a, _, b, inner = pts
    w = np.linspace(0.045, 0.955, 21)
    patch = sample(
        rgb, (inner + (a - inner) * w[:, None, None] + (b - inner) * w[None, :, None])[None]
    )[0]
    excess = patch[:, :, 1] - patch[:, :, [0, 2]].mean(2)
    return float(((excess > 0.045) & (excess > 0.12 * (0.05 + patch.mean(2)))).mean())


def measure_cut(p, clipped, changes, g):
    result = envelopes(clipped, changes)["projected"]
    missing = p.difference(result).area * g * g
    extra = result.difference(p).area * g * g
    return dict(
        hit=bool(missing < 0.01 and extra < 0.01),
        missing=missing,
        extra=extra,
        iou=result.intersection(p).area / result.union(p).area,
    )


def varying_cuts(row, compare=run):
    """Same green vertices, asymmetric notches and sloping tree cuts."""
    info = survey(row)
    if not info or row["reference"]["policy"] not in ("separate", "intact"):
        return []
    p, _, rgb, g, seed = info
    rng = np.random.default_rng(seed + 135)
    lines = segments(rgb, g)
    trials = []
    for i, _ in simulated_cuts(p, rgb, g):
        ring = np.roll(np.asarray(p.exterior.coords[:-1]), -i, axis=0)
        runs = ring[[-1, 1]] - ring[0]
        directions = runs / np.linalg.norm(runs, axis=1)[:, None]
        for kind in ("step", "diagonal"):
            # Include cuts that outrun the visible anchor, with no preference
            # for the proportions or orientation accepted by the model.
            hi = np.minimum(7.5, np.linalg.norm(runs, axis=1) * g - 1.0)
            arms = rng.uniform(0.85, hi)
            a, b = ring[0] + directions * arms[:, None] / g
            patch = [a, b] if kind == "diagonal" else [a, a + b - ring[0], b]
            cropped = Polygon(np.vstack([patch, ring[1:]]))
            if not cropped.is_valid or cropped.difference(p).area > 1e-6:
                continue
            old, new = compare(cropped, rgb, g, lines)
            trials.append(
                dict(
                    id=row["input"]["id"],
                    vertex=i,
                    kind=kind,
                    before=measure_cut(p, cropped, old, g),
                    after=measure_cut(p, cropped, new, g),
                )
            )
    return trials


def stress():
    splits()
    trials = []
    with ProcessPoolExecutor(4, initializer=start) as pool:
        for group in GROUPS[2:]:
            for row in pool.map(varying_cuts, (s for _, s in roster(group)), chunksize=12):
                trials.extend(row)
    report = {
        kind: summary([r for r in trials if r["kind"] == kind]) for kind in ("step", "diagonal")
    }
    print(report)
    write(
        OUT / "stress.json",
        dict(
            model=digest(OUT / "model.json"),
            stats=report,
            roofs=len({r["id"] for r in trials}),
            errors=[r for r in trials if r["after"]["extra"] >= 0.01],
        ),
    )


def test_case(row, compare=run):
    info = survey(row)
    if not info or row["reference"]["policy"] not in ("separate", "intact"):
        return
    p, low, rgb, g, _ = info
    r = row["input"]
    k = r["id"]
    lines = segments(rgb, g)
    old, new = compare(p, rgb, g, lines)
    mixed = low is not None and low.area * g * g >= 1
    if old:
        raise ValueError("Unexpected baseline addition")
    setbacks = [
        o
        for o in proposals(rgb, p, g, corners_only=True)
        if len(o.points) == 4 and feasible(o.points, rgb, g)
    ]
    intact = []
    if new:
        intact.append(
            dict(id=k, parts=new, main=list(p.exterior.coords), mixed=bool(mixed), **image_info(r))
        )
    trials = []
    pictures = []
    for vertex, clipped in simulated_cuts(p, rgb, g):
        old, new = compare(clipped, rgb, g, lines)
        a, inner, b = np.array(clipped.exterior.coords[:3])
        tip = np.array(p.exterior.coords[vertex])
        cover = green(rgb, [a, tip, b, inner])

        prior = measure_cut(p, clipped, old, g)
        now = prior if old else measure_cut(p, clipped, new, g)
        trials.append(dict(id=k, vertex=vertex, cover=cover, before=prior, after=now))
        if not prior["hit"]:
            pictures.append(
                dict(
                    id=k,
                    vertex=vertex,
                    cover=cover,
                    before=list(clipped.exterior.coords),
                    after=list(envelopes(clipped, new)["projected"].exterior.coords),
                    ref=list(p.exterior.coords),
                    patch=[a.tolist(), tip.tolist(), b.tolist(), inner.tolist()],
                    recovered=now["hit"],
                    g=g,
                    **image_info(r),
                )
            )
    return dict(
        id=k,
        intact=intact,
        trials=trials,
        mixed=bool(mixed),
        pictures=pictures,
        setbacks=len(setbacks),
        greenSetbacks=sum(green(rgb, o.points) >= 0.30 for o in setbacks),
    )


def summary(trials):
    result = {}
    for key in ("before", "after"):
        group = [v[key] for v in trials]
        result[key] = dict(
            tests=len(group),
            misses=sum(not r["hit"] for r in group),
            false=sum(r["extra"] >= 0.01 for r in group),
            iou=float(np.mean([r["iou"] for r in group])) if group else None,
        )
    return result


def benchmark():
    splits()
    source = read(BASE / "controls.json")
    report = {}
    alltrials = []
    pictures = []
    with ProcessPoolExecutor(4, initializer=start) as pool:
        for group in GROUPS[2:]:
            baseline = source["groups"][group]
            rows = [
                r for r in pool.map(test_case, (s for _, s in roster(group)), chunksize=12) if r
            ]
            changed = [c for r in rows for c in r["intact"]]
            n = len(rows)
            if n != baseline["roofs"] or sum(r["mixed"] for r in rows) != baseline["mixed"]:
                raise ValueError("Changed set")
            trials = [t for r in rows for t in r["trials"]]
            for t, z in zip(trials, baseline["trials"], strict=True):
                if (
                    (t["id"], t["vertex"], t["before"]["hit"])
                    != (z["id"], z["vertex"], z["recovered"])
                    or abs(t["before"]["missing"] - z["missing"]) > 1e-6
                    or abs(t["before"]["extra"] - z["extra"]) > 1e-6
                ):
                    raise ValueError("Changed trial")
            report[group] = dict(
                roofs=n,
                changed=changed,
                stats=summary(trials),
                setbacks=sum(r["setbacks"] for r in rows),
                setbackRoofs=sum(bool(r["setbacks"]) for r in rows),
                greenSetbacks=sum(r["greenSetbacks"] for r in rows),
            )
            alltrials.extend(trials)
            pictures.extend(dict(group=group, **p) for r in rows for p in r["pictures"])
            print(group, n, "intact changed", len(changed), summary(trials))
    write(WORK / "review.json", pictures)
    write(OUT / "trials.json", alltrials)
    stats = dict(
        all=summary(alltrials),
        leafy=summary([v for v in alltrials if v["cover"] >= 0.30]),
        dense=summary([v for v in alltrials if v["cover"] >= 0.60]),
    )
    print(stats)
    write(
        OUT / "benchmark.json",
        dict(
            groups=report,
            stats=stats,
            model=digest(OUT / "model.json"),
            source=digest(BASE / "controls.json"),
            trials=digest(OUT / "trials.json"),
        ),
    )


def predict():
    start()
    ids = splits()
    archive = read(ASSOCIATION / "predictions.json")
    previous = read(BASE / "predictions.json")
    sources = read(PREV / "predictions.json")
    if (
        digest(ASSOCIATION / "predictions.json") != previous["base"]
        or digest(PREV / "predictions.json") != archive["source"]
    ):
        raise ValueError("Footprint inputs changed")
    additions = {}
    for k, row in archive["rows"].items():
        src = sources["rows"][k]
        f = src["frame"]
        path = PREV / f["src"]
        if k in ids or digest(path) != row["source"] or f["offset"] != row["origin"]:
            raise ValueError("Changed input")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        g = src["g"]
        off = np.array(f["offset"])
        p = polygon(row["footprint"])
        old, now = run(translate(p, *off), rgb, g, segments(rgb, g))
        for patch in now:
            patch["ring"] = (np.array(patch["ring"]) - off).tolist()
            patch["inferred"] = patch["ring"][1]
        if bool(old) != (k in previous["changes"]):
            raise ValueError("Wrong local baseline")
        if old and old != previous["changes"][k]["patches"]:
            raise ValueError("Updated review geometry")
        if now:
            additions[k] = dict(patches=now, photo=row["source"])
    write(
        OUT / "predictions.json",
        dict(
            model=digest(OUT / "model.json"),
            base=digest(BASE / "predictions.json"),
            rows=len(archive["rows"]),
            changes=additions,
        ),
    )
    print("Original projections", len(previous["changes"]), "new predictions", len(additions))


def forecast(p, change):
    """Replay a complete previous side fit as well as older level patches."""
    if "outline" not in change:
        return envelopes(p, change.get("patches", []))
    if change.get("patches") or p.interiors:
        raise ValueError("Cannot replace a protected projection")
    outline = Polygon(change["outline"])
    if not outline.is_valid or outline.is_empty:
        raise ValueError("Invalid refit")
    return dict(projected=outline, alternative=outline)


def score(output=OUT, previous=BASE):
    initial = previous == BASE
    methods = ("projected", "alternative") if initial else ("new", "reviewAfter")
    pred = read(output / "predictions.json")
    prior = read(previous / ("results.json" if initial else "local.json"))
    archived = read(previous / "predictions.json")
    if (
        digest(output / "model.json") != pred["model"]
        or digest(previous / "predictions.json") != pred["base"]
        or prior["source" if initial else "predictions"] != pred["base"]
        or digest(LOCAL / "local-labels.json") != prior["references"]
        or digest(PRIOR / "skipped.json") != prior["queue"]
        or digest(ASSOCIATION / "cases.json") != read(ASSOCIATION / "results.json")["cases"]
    ):
        raise ValueError("Stale comparison")
    source = read(PREV / "predictions.json")["rows"]
    rows = read(ASSOCIATION / "cases.json")
    scores = []
    cases = []
    for r in rows:
        k = r["id"]
        p = Polygon(r["after"], r["holes"])
        old = archived["changes"].get(k, {})
        change = pred["changes"].get(k, {})
        if old.get("patches") and change != old:
            raise ValueError("Cannot replace a protected projection")
        before = forecast(p, old)
        after = forecast(p, change)
        shapes = dict(
            prior=before["projected"],
            new=after["projected"],
            reviewBefore=before["alternative"],
            reviewAfter=after["alternative"],
        )
        truth = Polygon(r["ref"], r["refHoles"])
        g = source[k]["g"]
        values = {name: measure(r, poly, truth, g, None) for name, poly in shapes.items()}
        scores.append(dict(id=k, code=r["code"], kind=r["kind"], group=r["group"], metrics=values))
        if k in pred["changes"]:
            cases.append(
                dict(
                    id=k,
                    code=r["code"],
                    src=os.path.relpath(ASSOCIATION / r["src"], output),
                    title=r["title"],
                    offset=r["offset"],
                    size=r["size"],
                    ref=r["ref"],
                    target=r["target"],
                    metrics=values,
                    rings={name: list(poly.exterior.coords) for name, poly in shapes.items()},
                )
            )
            print(r["code"], {n: round(m["iou"] * 100, 4) for n, m in values.items()})
    totals = {}
    for group, n in [("edited", 56), ("accepted", 134)]:
        subset = [r for r in scores if r["group"] == group]
        if len({s["id"] for s in subset}) != n or pred["rows"] != 190:
            raise ValueError("Wrong cohort")
        totals[group] = {
            method: aggregate(subset, method)
            for method in ("prior", "new", "reviewBefore", "reviewAfter")
        }
        for a, b in zip(("prior", "reviewBefore"), methods, strict=True):
            if (
                abs(totals[group][a]["iou"] - prior["stats"][group][b]["iou"]) > 1e-9
                or totals[group][a]["missed"] != prior["stats"][group][b]["missed"]
            ):
                raise ValueError("Wrong local score")
        print(
            group,
            [
                (key, round(v["iou"] * 100, 4), v["missed"], v["falseAddition"], v["worse"])
                for key, v in totals[group].items()
            ],
        )
    write(
        output / "local.json",
        dict(
            scores=scores,
            stats=totals,
            cases=cases,
            predictions=digest(output / "predictions.json"),
            references=prior["references"],
            queue=prior["queue"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["benchmark", "predict", "score", "stress"])
    {"benchmark": benchmark, "predict": predict, "score": score, "stress": stress}[
        parser.parse_args().stage
    ]()
