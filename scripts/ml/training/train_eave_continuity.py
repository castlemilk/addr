"""Fit eave continuity on independent aerials with genuine steps and shifted corners."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_eave_continuity import image_clues, options
from ..roof_level_support import mag, segments
from ..roof_missing_wings import unit
from .train_turn_selection import OUT as PREVIOUS
from .train_turn_selection import WORK as CACHE
from .train_turn_selection import digest, read, roster, split_check, survey, write

OUT = PREVIOUS / "continuity"
WORK = CACHE / "continuity"
SOURCE = Path(__file__).parents[1] / "roof_eave_continuity.py"


def interrupts(shape, g, rng):
    """Draw varied bowing, occlusions and protrusions on existing long sides.
    Disturb both ends and the middle independently. The RGB is never modified.
    """
    a = np.asarray(shape.exterior.coords[:-1])
    if not shape.exterior.is_ccw:
        a = a[::-1]
    lengths = mag(np.roll(a, -1, axis=0) - a) * g
    for i in rng.permutation(np.flatnonzero(lengths > 4.8))[:2]:
        ring = np.roll(a, -i, axis=0)
        u = unit(ring[1] - ring[0])
        v = u[::-1] * [-1, 1]
        length = lengths[i]
        width = rng.uniform(1.9, min(18, length - 1))
        start = rng.uniform(0.40, length - width - 0.40)
        height = rng.uniform(0.9, min(5.8, width * 1.25))
        x = np.sort(rng.uniform(0.05, 0.95, rng.integers(1, 7)))
        # Asymmetric runs, tapers, broad plateaux and shallow pointed cuts.
        if len(x) > 1 and rng.random() < 0.6:
            if rng.random() < 0.5:
                x[0] = 0
            else:
                x[-1] = 1
        x = np.unique(x)
        depth = height * rng.uniform(0.63, 1.04, len(x))
        if len(x) > 2 and rng.random() < 0.50:
            peak = rng.uniform(0.28, 0.72)
            depth *= np.minimum(1, np.minimum(x / peak, (1 - x) / (1 - peak)) + 0.18)
        xx = start + width * np.r_[0, x, 1]
        h = np.r_[rng.uniform(-0.11, 0.11), depth, rng.uniform(-0.11, 0.11)]
        for sign in (1, -1):
            added = ring[0] + (xx[:, None] * u + sign * h[:, None] * v) / g
            poly = Polygon(np.vstack([ring[0], added, ring[1:]]))
            if poly.is_valid and poly.area > 0.65 * shape.area:
                yield ("fill" if sign > 0 else "trim"), poly


def change_examples(s):
    cv2.setNumThreads(1)
    if s["reference"]["policy"] not in ("intact", "separate"):
        return
    item = survey(s)
    if not item:
        return
    p, _, rgb, g, seed = item
    rng = np.random.default_rng(seed + 199456)
    ls = None
    records = []

    def add(b, kind, label):
        nonlocal ls
        if ls is None:
            ls = segments(rgb, g)
        if len(ls):
            records.append((image_clues(b, rgb, g, ls), label, kind, b.structured))

    for b in options(p, rgb, g):
        add(b, "genuine", False)
        # A clipped corner of a real setback is still a setback. Use the
        # whole intact survey to verify that bridging would be wrong.
        path = b.path
        u = unit(path[-2] - path[1])
        a = np.asarray(p.exterior.coords[:-1])
        for k in (2, -3):
            idx = mag(a - path[k]).argmin()
            trial = a.copy()
            trial[idx] += (
                u * (1 if k == 2 else -1) * rng.uniform(0.35, 0.8) * min(b.width, b.depth) / g
            )
            alt = Polygon(trial)
            if not alt.is_valid:
                continue
            for candidate in options(alt, rgb, g):
                if (
                    mag(candidate.path[1] - path[1]) > 0.01
                    or mag(candidate.path[-2] - path[-2]) > 0.01
                ):
                    continue
                delta = alt.symmetric_difference(candidate.outline)
                if delta.intersection(p.symmetric_difference(alt)).area < 0.40 * delta.area:
                    add(candidate, "partial", False)
    for kind, poly in interrupts(p, g, rng):
        for b in options(poly, rgb, g):
            if b.outline.symmetric_difference(p).area * g * g <= min(0.5, 0.13 * b.area):
                add(b, kind, True)
                break
    if records:
        return s["input"]["id"], records


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    splits = split_check()
    for key in ("train", "calibration"):
        ids, samples = [], []
        with ProcessPoolExecutor(5) as pool:
            for k, answer in enumerate(
                pool.map(change_examples, (s for _, s in roster(key)), chunksize=12)
            ):
                if answer:
                    uid, rows = answer
                    ids.append(uid)
                    samples.extend(rows)
                if k % 2000 == 1999:
                    print(key, k + 1, len(samples))
        x, y, t, b = zip(*samples, strict=True)
        path = WORK / (key + ".npz")
        np.savez(path, x=np.stack(x), y=np.asarray(y), t=np.array(t), square=np.array(b))
        print(key, len(ids), Counter(t))
        write(
            WORK / (key + ".json"),
            dict(
                ids=ids,
                inputs=splits[key],
                code=digest(SOURCE),
                data=digest(path),
                counts=dict(Counter(t)),
            ),
        )


def load(key, split):
    pack = read(WORK / (key + ".json"))
    path = WORK / (key + ".npz")
    allowed = {s["input"]["id"] for _, s in roster(key)}
    if (
        pack["inputs"] != split[key]
        or pack["code"] != digest(SOURCE)
        or pack["data"] != digest(path)
        or not set(pack["ids"]) <= allowed
    ):
        raise ValueError("Stale features or wrong roofs")
    with np.load(path) as data:
        return pack, dict(data)


def weights():
    info = read(OUT / "model.json")
    if info["code"] != digest(SOURCE) or info["weights"] != digest(OUT / "eaves.npz"):
        raise ValueError("Wrong eave model")
    with np.load(OUT / "eaves.npz") as data:
        return dict(threshold=info["threshold"], weights=dict(data))


def learn_alignment():
    from shapely import from_wkt

    from ..roof_eave_alignment import tilt_options
    from ..roof_turn_endpoints import refine
    from ..roof_turn_selection import assess
    from .check_step_chain import measure
    from .replay_turn_selection import audit

    prior = read(PREVIOUS / "model.json")
    stats = {}
    for group in ("train", "calibration"):
        data = CACHE / (group + "-features.json")
        if digest(data) != prior[group]["digest"]:
            raise ValueError("Wrong earlier fit")
        counts = {k: Counter() for k in ("original", "0.0", "0.5", "1.0")}
        for row in read(data)["rows"]:
            if not assess(row["features"], prior):
                continue
            crop = row["crop"]
            rgb = cv2.imread(crop["image"]["path"])[:, :, ::-1].copy()
            a = np.array(crop["ring"])
            g = crop["g"]
            ls = segments(rgb, g)
            p = Polygon(a)
            target = from_wkt(crop["truth"])
            q, _ = refine(a, rgb, g, ls, Polygon(row["outline"]), row["evidence"], prior["pixels"])
            options = {str(f): v for f, v, _ in tilt_options(a, q, ls, g, rgb, row["evidence"])}
            for k, stats_row in counts.items():
                v = options.get(k, q)
                score = measure(target, p, v, g)
                lost = audit(target, p, v, g)["lost"]
                stats_row.update(
                    dict(
                        changed=int(k in options),
                        corners=lost,
                        false=int(score["false"]),
                        worse=int(score["iou"] < measure(target, p, p, g)["iou"] - 1.0e-6),
                        hits=int(score["hit"]),
                        cost=2 * score["missing"] + score["extra"],
                    )
                )
        stats[group] = counts
        print(group, counts)

    # Favour the variant that preserves sound corners while keeping true recoveries.
    def rank(k):
        a = stats["train"][k]
        return a["false"], a["worse"], -a["hits"], a["corners"], a["cost"]

    best = min(stats["train"], key=rank)
    return dict(
        chosen=best, results=stats, source=digest(SOURCE.with_name("roof_eave_alignment.py"))
    )


def classifier(train, cal):
    from sklearn.ensemble import HistGradientBoostingClassifier

    from ..roof_interior_valleys import logits
    from .train_interior_valleys import export

    y = train["y"]
    # Balance by outcome and penalise false cuts of real wings.
    h = HistGradientBoostingClassifier(
        max_iter=105,
        learning_rate=0.08,
        l2_regularization=2.5,
        max_leaf_nodes=12,
        min_samples_leaf=18,
        random_state=19,
        early_stopping=False,
    )
    h.fit(train["x"], y, sample_weight=np.where(y, 1.0, 2.0 * y.sum() / max(1, (~y).sum())))
    net = export(h)
    z = logits(cal["x"], net)
    np.testing.assert_allclose(z, h.decision_function(cal["x"]), atol=1.0e-6)
    # The cutoff is chosen against real and partly obscured setbacks.
    threshold = {}
    accepted = np.zeros_like(cal["y"], dtype=bool)
    for key, direction in (("fill", 1), ("trim", 0)):
        exposed = (cal["x"][:, -1] == direction) & ~cal["square"]
        competing = z[exposed & ~cal["y"]]
        if not len(competing):
            raise ValueError("Calibration needs genuine competing edges")
        threshold[key] = float(max(0.0, max(competing)))
        accepted |= (z > threshold[key]) & exposed
    tally = {
        key: dict(
            total=int((cal["t"] == key).sum()), accepted=int((accepted & (cal["t"] == key)).sum())
        )
        for key in dict.fromkeys(cal["t"].tolist())
    }
    return net, threshold, tally


def partitions():
    splits = split_check()
    a, train = load("train", splits)
    b, cal = load("calibration", splits)
    if set(a["ids"]) & set(b["ids"]):
        raise ValueError("Calibration overlaps training")
    return a, b, train, cal, splits


def ablate():
    """Compare cues at the same calibration false-positive budget."""
    _, _, train, cal, _ = partitions()
    # Three 14-feature profiles, then 7 line-support features, then
    # vegetation, darkness, variance and direction. Retain the direction.
    result = {}
    for key, cols in (
        ("colour", np.r_[0:42, 49:53]),
        ("line", np.r_[42:49, 52]),
        ("full", np.arange(53)),
    ):
        a = dict(train, x=train["x"][:, cols])
        b = dict(cal, x=cal["x"][:, cols])
        _, threshold, tally = classifier(a, b)
        if key == "full" and tally != read(OUT / "model.json")["calibrationResults"]:
            raise ValueError("Different reference fit")
        result[key] = dict(threshold=threshold, results=tally)
        print(key, tally)
    write(OUT / "ablation.json", dict(model=digest(OUT / "model.json"), scores=result))


def fit():
    a, b, train, cal, splits = partitions()
    net, threshold, tally = classifier(train, cal)
    print("calibration", threshold, tally)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "eaves.npz", **net)
    model = dict(
        train=len(a["ids"]),
        calibration=len(b["ids"]),
        trainExamples=a["counts"],
        alignment=learn_alignment(),
        calibrationResults=tally,
        threshold=threshold,
        weights=digest(OUT / "eaves.npz"),
        code=digest(SOURCE),
        split=splits,
        parent=digest(PREVIOUS / "model.json"),
    )
    write(OUT / "model.json", model)


if __name__ == "__main__":
    actions = dict(prepare=prepare, fit=fit, ablate=ablate)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
