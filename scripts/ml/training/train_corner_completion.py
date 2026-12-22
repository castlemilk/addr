"""Train on held-apart roof tiles. Learn from real setbacks and varied cuts in the outline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_corner_completion import (
    bands,
    combined,
    decision,
    describe,
    diagonal_band,
    diagonal_features,
    diagonal_permission,
    feasible,
    panels,
    permission,
    structure,
    triangle_frame,
)
from ..roof_level_support import mag, segments
from ..roof_missing_wings import proposals, unit
from .replay_canopy_corners import OUT as BASE
from .replay_footprint_parts import splits
from .train_footprint_parts import GROUPS, LEVELS
from .train_footprint_parts import WORK as ROOT
from .train_wing_continuity import digest, infer, read, roster, survey, write

OUT = BASE / "learned"
WORK = ROOT / "association" / "eave" / "learned"


def examples(row, *, angled=False):
    cv2.setNumThreads(1)
    data = survey(row)
    if not data or row["reference"]["policy"] not in ("intact", "separate"):
        return
    p, _, rgb, g, seed = data
    rng = np.random.default_rng(seed + 702)
    # Every fill at a genuine turn of an intact primary crosses its surveyed
    # edge, even when there is a different roof below.
    negative = [
        o
        for o in proposals(rgb, p, g, corners_only=True)
        if len(o.points) == 4 and feasible(o.points, rgb, g)
    ]
    # A step simplified to a diagonal remains a negative, as does a real
    # bevel. Both would cross the surveyed roof boundary if completed.
    bevels = []
    if angled:
        bevels = [
            o
            for o in proposals(rgb, p, g, corners_only=True)
            if len(o.points) == 3 and feasible(triangle_frame(o.points), rgb, g)
        ]
    cases = [o.points for o in negative] + [triangle_frame(o.points) for o in bevels]
    rings = [o.ring for o in negative + bevels]
    target = [False] * len(cases)
    # Vary the two arms independently. The 2 m evaluation cutter is never used.
    pts = np.array(p.exterior.coords[:-1])
    for i in rng.permutation(len(pts)):
        tip = pts[i]
        sides = pts[[(i - 1) % len(pts), (i + 1) % len(pts)]] - tip
        hi = np.minimum(6.0, mag(sides) * g - 1.5)
        if hi.min() < 1.1 or abs(unit(sides)[0] @ unit(sides)[1]) > 0.16:
            continue
        ab = rng.uniform(0.85, hi)
        a, b = tip + unit(sides) * ab[:, None] / g
        q = np.array([a, tip, b, a + b - tip])
        if feasible(q, rgb, g) and Polygon(q).difference(p).area < 1.0e-6:
            cases.append(q)
            rings.append(np.roll(pts, -i, axis=0))
            target.append(True)
    # Include modest registration errors at genuine corners and setbacks.
    # The same shift distribution applies to both labels.
    for q, y, ring in list(zip(cases, target, rings, strict=True)):
        if rng.random() < 0.55:
            delta = rng.uniform(-0.38, 0.38, (1, 2)) / g
            shifted = q + delta
            if feasible(shifted, rgb, g):
                cases.append(shifted)
                rings.append(ring + delta)
                target.append(y)
    if not cases:
        return
    lines = segments(rgb, g)
    if angled:
        x = diagonal_features(rgb, lines, g, cases, rings)
        return row["input"]["id"], x, target, len(negative), len(cases), len(bevels)
    x = np.column_stack(
        [
            describe(rgb, lines, g, cases),
            [structure(ring, q, lines, g) for ring, q in zip(rings, cases, strict=True)],
        ]
    ).astype("f4")
    return row["input"]["id"], x, target, len(negative), len(cases)


def split_check():
    splits()
    seen = {key: set() for key in ("tile", "photo")}
    files = {}
    for group in GROUPS:
        rows = roster(group)
        for key in seen:
            ids = {
                r["input"]["tile"] if key == "tile" else r["input"]["image"]["sha256"]
                for _, r in rows
            }
            if seen[key] & ids:
                raise ValueError("Shared " + key)
            seen[key].update(ids)
        files[group] = digest(LEVELS / (group + "-ids.json"))
    return files


def prepare(angled=False):
    root = WORK / "diagonal" if angled else WORK
    root.mkdir(parents=True, exist_ok=True)
    groups = split_check()
    with ProcessPoolExecutor(5) as pool:
        for name in ("train", "calibration"):
            records = []
            for i, r in enumerate(
                pool.map(
                    partial(examples, angled=angled), (s for _, s in roster(name)), chunksize=16
                )
            ):
                if r:
                    records.append(r)
                if i % 2000 == 1999:
                    print(name, i + 1, flush=True)
            x = np.concatenate([r[1] for r in records])
            y = np.concatenate([r[2] for r in records]).astype(bool)
            filename = root / (name + ".npz")
            np.savez(
                filename,
                x=x,
                y=y,
                sources=np.repeat(np.arange(len(records)), [r[4] for r in records]),
            )
            info = dict(
                split=groups[name],
                sha=digest(filename),
                roofs=len(records),
                positives=int(y.sum()),
                negatives=int((~y).sum()),
                setbacks=sum(r[3] for r in records),
                ids=[r[0] for r in records],
            )
            if angled:
                info["bevels"] = sum(r[5] for r in records)
            write(root / (name + ".json"), info)
            print(
                name, x.shape, {k: v for k, v in info.items() if k not in {"ids", "sha", "split"}}
            )


def load_data(group, root=WORK):
    path = root / (group + ".npz")
    info = read(root / (group + ".json"))
    if (
        info["sha"] != digest(path)
        or info["split"] != digest(LEVELS / (group + "-ids.json"))
        or set(info["ids"]) - set(read(LEVELS / (group + "-ids.json")))
    ):
        raise ValueError("Changed training inputs")
    with np.load(path) as a:
        return a["x"], a["y"], info


def learn(angled=False):
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .train_interior_valleys import export

    root = WORK / "diagonal" if angled else WORK
    x, y, train = load_data("train", root)
    v, t, cal = load_data("calibration", root)
    if len(set(train["ids"]) & set(cal["ids"])):
        raise ValueError("Shared fit and calibration roofs")
    scores = []
    heads = {}
    views = {"diagonal": x} if angled else panels(x)
    for j, (key, features) in enumerate(views.items()):
        check = v if angled else panels(v)[key]
        # Weight a real setback heavily enough to balance the more numerous
        # positive crops. Foliage across the patch receives extra attention.
        weight = np.where(y, 1.0, 24.0) * np.where(x[:, 0] > 0.25, 2.0, 1.0)
        estimator = HistGradientBoostingClassifier(
            max_iter=165,
            max_leaf_nodes=15,
            max_depth=6,
            min_samples_leaf=18,
            l2_regularization=2,
            learning_rate=0.08,
            random_state=3701 + j,
            early_stopping=False,
        )
        estimator.fit(np.ascontiguousarray(features), y, sample_weight=weight)
        coef = export(estimator)
        s = infer(check, coef)
        np.testing.assert_allclose(
            s, estimator.predict_proba(check)[:, 1], atol=1.0e-6, rtol=1.0e-6
        )
        path = OUT / (key + ".npz")
        np.savez_compressed(path, **coef)
        heads[key] = digest(path)
        scores.append(s)
    return train, cal, v, t, np.array(scores), heads


def calibrate(train, cal, v, t, pr, heads):
    params = {key: dict(np.load(OUT / (key + ".npz"))) for key in heads}
    scores = combined(v, params)
    np.testing.assert_allclose(scores, np.log(pr / (1 - pr)).mean(0), atol=1.0e-6)
    limits = {}
    table = {}
    for key in ("leafy", "visible", "hidden"):
        active = (bands(v) == key) & permission(v)
        if (active & ~t).sum() < 25:
            raise ValueError("Too few protected returns")
        limit = max(2.2, float(scores[active & ~t].max()) + 0.18)
        chosen = active & (scores >= limit)
        limits[key] = limit
        table[key] = dict(
            cuts=int(sum(active & t)),
            setbacks=int(sum(active & ~t)),
            recovered=int(sum(chosen & t)),
            false=int(sum(chosen & ~t)),
        )
    passed, routes = decision(v, scores, limits)
    for key in limits:
        table[key]["finalRecovered"] = int(sum(passed & (routes == key) & t))
        table[key]["finalFalse"] = int(sum(passed & (routes == key) & ~t))

    def brief(meta):
        return {k: v for k, v in meta.items() if k != "ids"}

    model = dict(
        heads=heads, train=brief(train), calibration=brief(cal), limits=limits, check=table
    )
    print("Calibrated", limits, table)
    return model


def weights():
    config = read(OUT / "model.json")
    for group in ("train", "calibration"):
        if config[group]["split"] != digest(LEVELS / (group + "-ids.json")):
            raise ValueError("Changed split")
    heads = {}
    for k, sha in config["heads"].items():
        p = OUT / (k + ".npz")
        if digest(p) != sha:
            raise ValueError("Wrong weights")
        with np.load(p) as data:
            heads[k] = dict(data)
    return heads, config["limits"]


def fit():
    OUT.mkdir(parents=True, exist_ok=True)
    model = calibrate(*learn())
    train, cal, v, t, pr, heads = learn(angled=True)
    model["heads"].update(heads)
    scores = np.log(pr[0] / (1 - pr[0]))
    for key in ("obscured", "diagonal"):
        active = diagonal_permission(v) & (diagonal_band(v) == key)
        if (active & ~t).sum() < 25:
            raise ValueError("Too few real setbacks in the diagonal group")
        limit = max(2.2, float(scores[active & ~t].max()) + 0.18)
        chosen = active & (scores >= limit)
        model["limits"][key] = limit
        model["check"][key] = dict(
            cuts=int(sum(active & t)),
            setbacks=int(sum(active & ~t)),
            finalRecovered=int(sum(chosen & t)),
            finalFalse=int(sum(chosen & ~t)),
        )
        print(key, limit, model["check"][key])
    for name, meta in (("train", train), ("calibration", cal)):
        if meta["split"] != model[name]["split"]:
            raise ValueError("Different bevel split")
        model[name]["diagonal"] = {k: v for k, v in meta.items() if k not in ("ids", "split")}
    write(OUT / "model.json", model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "prepare-diagonal", "fit"])
    {"prepare": prepare, "prepare-diagonal": partial(prepare, True), "fit": fit}[
        parser.parse_args().action
    ]()
