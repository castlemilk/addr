"""Pair the new selector with the exact earlier controlled-removal decisions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_level_support import segments
from ..roof_missing_wings import proposals
from ..roof_wing_continuity import eligible, evaluate_candidates, evidence, return_support
from .train_level_support import WORK as CACHE
from .train_level_support import losses, shifted_side, table
from .train_wing_continuity import (
    LEVELS,
    OUT,
    WORK,
    digest,
    infer,
    read,
    roster,
    survey,
    write,
)
from .train_wing_selector import table as selector_table

GROUPS = ("calibration", "survey", "repeat", "confirmation", "unseen")
KINDS = ("complete", "corner", "wing", "side")


def weights():
    result = []
    for name in ["continue", "crossing"]:
        f = OUT / (name + ".npz")
        if digest(f) != read(OUT / "fit.json")["heads"][name]:
            raise ValueError("Wrong weights")
        result.append(dict(np.load(f)))
    return result


def extract_case(job):
    idx, s, parts = job
    cv2.setNumThreads(1)
    info = survey(s)
    if info is None:
        return []
    roof, low, rgb, g, seed = info
    lines = segments(rgb, g)
    data = []
    for name, p in [
        ("complete", roof),
        *losses(roof, g, seed),
        *shifted_side(roof, g, np.random.default_rng(seed + 148)),
    ]:
        key = idx * 10 + KINDS.index(name)
        if key not in parts:
            continue
        opts = []
        if parts[key]:
            patches = proposals(rgb, p, g)
            for i, a, b, area in parts[key]:
                opt = patches[i]
                if opt.kind != "wing" or abs(Polygon(opt.points).area * g * g - area) > 1.0e-5:
                    raise ValueError("Drift")
                opts.append((i, opt, a, b))
        rows, x = evaluate_candidates(p, lines, rgb, np.zeros(2), g, opts)
        if not rows:
            continue
        missing = roof.difference(p)
        for z, features in zip(rows, x, strict=True):
            m = Polygon(z["ring"])
            add = m.difference(p)
            hit = add.intersection(missing).area
            share = hit / add.area
            iou = hit / (missing.area + add.area - hit + roof.intersection(p.difference(m)).area)
            cross = add.intersection(low).area / add.area if low is not None else 0.0
            data.append(
                (
                    dict(
                        key=key,
                        index=z.get("index"),
                        kind=z["kind"],
                        info=z["info"],
                        leaf=z["leaf"],
                        ratio=z["ratio"],
                        hit=iou >= 0.65,
                        merged=cross >= 0.15,
                        falseAddition=share < 0.65,
                    ),
                    features,
                )
            )
    return data


def get(group, pool):
    prev = read(LEVELS / (group + "-checks.json"))
    parts = defaultdict(dict)
    x, t, jobs = table(group)
    for key in jobs[:, 0]:
        if str(key) not in prev or prev[str(key)]["route"] == "keep":
            parts[int(key) // 10][int(key)] = []
    a, b = [infer(x, dict(np.load(LEVELS / (nm + ".npz")))) for nm in ("surface", "level")]
    idx = Counter()
    for d, prob, risk in zip(t, a, b, strict=True):
        key = int(d[0])
        i = idx[key]
        idx[key] += 1
        if key not in parts[key // 10] or not d[2] or prob <= 0.5 or risk >= 0.15:
            continue
        parts[key // 10][key].append((i, prob, risk, d[6]))
    todo = [(i, s, parts[i]) for i, s in roster(group) if parts[i]]
    data = []
    for batch in pool.map(extract_case, todo, chunksize=10):
        data.extend(batch)
    rows, x = zip(*data, strict=True)
    p, level_risk = [infer(np.array(x), head) for head in weights()]
    # Connect a proposal only after verifying its crop, area and position
    # in the same ordered set. There is no label lookup in scoring.
    sx, st = selector_table(group)
    raw = np.load(CACHE / (group + "-prev.npy"))
    np.testing.assert_array_equal(raw[:, :2], t[:, [0, 2]])
    boundaries = np.r_[True, t[1:, 0] != t[:-1, 0]]
    order = np.arange(len(t)) - np.maximum.accumulate(np.where(boundaries, np.arange(len(t)), 0))
    wing = t[:, 2] == 1
    np.testing.assert_allclose(
        st[:, [0, 1, 5]], np.column_stack([t[wing, 0], order[wing], t[wing, 6]])
    )
    if digest(OUT / "selector.npz") != read(OUT / "selector.json")["sha256"]:
        raise ValueError("Stale selector")
    scores = infer(sx, dict(np.load(OUT / "selector.npz")))
    match = {
        (int(k), int(i)): (float(a), float(b), return_support(phys))
        for (k, i), a, b, phys in zip(st[:, :2], scores, raw[wing, 3], sx[:, -13:], strict=True)
    }
    for z in rows:
        if z["kind"] == "wing":
            z["selector"], z["imageScore"], z["returns"] = match[z["key"], z["index"]]
    for z, a, b in zip(rows, p, level_risk, strict=True):
        z.update(prob=float(a), risk=float(b), score=evidence(z, a, b))
    print(group, len(rows), Counter(z["kind"] for z in rows), flush=True)
    write(
        WORK / (group + ".json"),
        dict(
            fit=digest(OUT / "fit.json"),
            selector=digest(OUT / "selector.json"),
            base=digest(LEVELS / (group + "-checks.json")),
            rows=rows,
        ),
    )


def candidates(group):
    record = read(WORK / (group + ".json"))
    if (
        record["selector"] != digest(OUT / "selector.json")
        or record["fit"] != digest(OUT / "fit.json")
        or record["base"] != digest(LEVELS / (group + "-checks.json"))
    ):
        raise ValueError("Cached scores out of date")
    for z in record["rows"]:
        z["score"] = evidence(z, z["prob"], z["risk"])
    return record["rows"]


def calibrate():
    floors = {}
    rows = candidates("calibration")
    for k, prior in dict(wing=0.5, rails=0.35, bevel=0.50, canopy=0.35).items():
        bad = [z["score"] for z in rows if z["kind"] == k and (z["falseAddition"] or z["merged"])]
        floors[k] = max([prior, *bad])
        print(k, len(bad), floors[k])
    write(
        OUT / "model.json",
        dict(
            fit=digest(OUT / "fit.json"),
            selector=digest(OUT / "selector.json"),
            calibration=digest(LEVELS / "calibration-ids.json"),
            calibrationRoofs=len(read(LEVELS / "calibration-ids.json")),
            floors=floors,
        ),
    )


def compare(group):
    floors = read(OUT / "model.json")["floors"]
    baseline = read(LEVELS / ("unseen.json" if group == "unseen" else "survey.json"))[group]["new"]
    choices = {}
    for z in candidates(group):
        if not eligible(z, floors):
            continue
        k = str(z["key"])
        if k not in choices or z["score"] > choices[k]["score"]:
            choices[k] = z
    current = {k: dict(v) for k, v in baseline.items()}
    for z in choices.values():
        entry = current[KINDS[z["key"] % 10]]
        entry["changed"] += 1
        for k in ("hit", "falseAddition", "merged"):
            entry[k] += int(z[k])
    print(
        group,
        Counter((z["kind"], z["hit"], z["falseAddition"], z["merged"]) for z in choices.values()),
        flush=True,
    )
    return dict(
        prior=baseline, new=current, extra=choices, ids=digest(LEVELS / (group + "-ids.json"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["extract", "calibrate", "compare", "all"])
    parser.add_argument("groups", nargs="*")
    args = parser.parse_args()
    if args.stage in ("extract", "all"):
        with ProcessPoolExecutor(5) as pool:
            for g in args.groups or GROUPS:
                get(g, pool)
    if args.stage in ("calibrate", "all"):
        calibrate()
    if args.stage in ("compare", "all"):
        write(OUT / "survey.json", {g: compare(g) for g in GROUPS})
