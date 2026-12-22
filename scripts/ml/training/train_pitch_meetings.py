"""Train an intersection classifier and check it on separate development tiles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_pitch_meetings as model
from . import evaluate_valley_layouts as cal
from . import valley_outlet_sources as src
from .edit_crest_weights import write_atomic_npz
from .pitch_meeting_sources import OUT, WORK
from .terrace_rim_learning import reference_pairs
from .train_interior_valleys import export
from .train_paired_valley_junctions import initialise_runtime
from .train_wing_valley_spans import endpoint_gaps, survey_lines
from .validate_valley_geographies import digest, read, write


def image(row):
    file = Path(row["image"]["path"])
    if digest(file) != row["image"]["sha256"]:
        raise ValueError("Changed photo")
    with Image.open(file) as im:
        return im.convert("RGB")


def labels(paths, row):
    valleys = survey_lines(row, "valley")
    other = np.vstack([survey_lines(row, k) for k in ("ridge", "hip", "step")])
    hit = reference_pairs(paths, valleys)
    pos = hit.any(1)
    quality = np.zeros(len(paths))
    if len(valleys):
        quality = np.where(hit, np.exp(-(endpoint_gaps(paths, valleys) ** 2) / 0.64), 0.0).max(1)
    return np.column_stack((pos, reference_pairs(paths, other).any(1), quality)), hit.any(0)


def train_one(row):
    shape = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    p, x = model.bank(image(row), shape, row["metresPerPixel"])
    if not len(p):
        return
    y, marks = labels(p, row)
    return x, y, int(marks.sum()), len(marks)


def groups():
    selection = src.rosters()
    train, dev = selection["train"], selection["calibration"]
    for func in (lambda r: r["id"], lambda r: r["image"]["sha256"], lambda r: r["spatialGroup"]):
        if set(map(func, train)) & set(map(func, dev)):
            raise ValueError("Overlap")
    for split in selection:
        inputs = src.OUT / (split + "-annotations.jsonl.gz")
        if digest(inputs) != model.parent.parent.registered()[0][split]["source"]:
            raise ValueError("Changed labels")
    return train, dev


def fit():
    train, _ = groups()
    dest = WORK / "fit.npz"
    batches = []
    with ProcessPoolExecutor(5, initializer=initialise_runtime) as pool:
        for i, b in enumerate(pool.map(train_one, train, chunksize=6), 1):
            if b:
                batches.append(b)
            if i % 200 == 0:
                print(i, len(batches), flush=True)
    x, y, hits, total = zip(*batches, strict=True)
    sizes = np.array([len(v) for v in x])
    x, y = np.vstack(x), np.vstack(y)
    if not np.isfinite(x).all():
        raise ValueError("Invalid proposals")
    hit, crease, precision = y.T
    print("fit", x.shape, len(sizes), hit.sum(), sum(hits), sum(total), flush=True)
    np.savez(dest, x=x, y=y, sizes=sizes)
    w = np.where(hit, 2.8 + 3.2 * precision, 1.0 + 0.7 * crease) / np.maximum(
        1, (np.repeat(sizes, sizes) / 180) ** 0.45
    )
    learner = HistGradientBoostingClassifier(
        max_iter=160,
        max_leaf_nodes=23,
        max_depth=7,
        learning_rate=0.115,
        early_stopping=False,
        l2_regularization=2.0,
        random_state=742,
    )
    learner.fit(x, hit, sample_weight=w)
    weights = export(learner)
    np.testing.assert_allclose(
        model.parent.probability(x[::40], weights), learner.predict_proba(x[::40])[:, 1], atol=1e-6
    )
    target = model.MODEL.with_suffix(".npz")
    write_atomic_npz(target, weights)
    info = dict(
        version=model.VERSION,
        sha256=digest(target),
        parent=model.parent.registered()[0]["sha256"],
        train=dict(
            roofs=len(sizes),
            roster=len(train),
            proposals=len(y),
            positive=int(hit.sum()),
            covered=sum(hits),
            marks=sum(total),
            tiles=sorted({r["spatialGroup"] for r in train}),
            columns=x.shape[1],
            bank=digest(dest),
            source=digest(src.OUT / "train-annotations.jsonl.gz"),
        ),
    )
    write(OUT / "training.json", info)
    print(info, flush=True)


def develop(row):
    uid = row["id"]
    if not (cal.CAL / (uid + ".json")).exists():
        return
    z = read(cal.CAL / (uid + ".json"))
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    photo = image(row)
    g = z["g"]
    with np.load(cal.CAL / (uid + ".npz")) as b:
        graph = model.parent.parent.apply(z["graph"], shape, g, b["p"], b["x"], b["score"])
    graph = model.parent.revise(graph, photo, shape, g)
    if not model.eligible(graph, shape, g):
        return
    with np.load(model.MODEL.with_suffix(".npz")) as w:
        p, opts, old = model.evidence(photo, shape, g, graph, dict(w))
    marks = survey_lines(row, "valley")
    lines = [q["line"] for q in old]
    got = cal.judge.score(dict(valley=marks.tolist(), hip=[], ridge=[]), lines, True)[
        "matchIndices"
    ]
    for q, h in zip(old, reference_pairs(lines, marks), strict=True):
        q["match"] = np.flatnonzero(h).tolist()
    for q, h in zip(opts, reference_pairs([q["line"] for q in opts], marks), strict=True):
        q["match"] = sorted(set(np.flatnonzero(h).tolist()) - set(got))
    return dict(
        id=uid, tile=row["spatialGroup"], old=old, options=opts, marks=len(marks), prior=got
    )


def collect():
    _, rows = groups()
    digest_before = digest(model.MODEL.with_suffix(".npz"))
    if digest_before != read(OUT / "training.json")["sha256"]:
        raise ValueError("Weights changed")
    with ProcessPoolExecutor(4, initializer=initialise_runtime) as pool:
        records = []
        for i, r in enumerate(pool.map(develop, rows, chunksize=4)):
            if r:
                records.append(r)
            if i % 100 == 0:
                print(i, len(records), flush=True)
    write(WORK / "calibration.json", dict(weights=digest_before, records=records))
    print(
        "Development",
        len(records),
        sum(len(r["options"]) for r in records),
        sum(len(r["old"]) for r in records),
        flush=True,
    )


def calibrate():
    # Tune the decision on held-out development tiles only. Require zero
    # dropped positive roles and reserve a margin for unseen image conditions.
    payload = read(WORK / "calibration.json")
    card = read(OUT / "training.json")
    if (
        payload["weights"] != card["sha256"]
        or digest(model.MODEL.with_suffix(".npz")) != card["sha256"]
    ):
        raise ValueError("Stale candidates")
    records = payload["records"]
    tiles = sorted({r["tile"] for r in records})
    if set(tiles) & set(card["train"]["tiles"]):
        raise ValueError("Calibration reused training roofs")
    results = {}
    policy = {}
    for group, ceiling in [("layout", 0.15), ("placement", 0.15)]:
        pool = [q for r in records for q in r["old"] if model.review_group(q) == group]
        # With few checked positives, leave the existing role alone.
        if sum(bool(q["match"]) for q in pool) < 20:
            ceiling = 0.0
        levels = [k / 100 for k in range(0, int(ceiling * 100) + 1, 5)]
        policy[group] = max(
            k for k in levels if all(max(q["score"], q["other"]) >= k for q in pool if q["match"])
        )
        results[group] = dict(
            rows=len(pool),
            matched=sum(bool(q["match"]) for q in pool),
            uncertain=sum(max(q["score"], q["other"]) < policy[group] for q in pool),
        )
    stats = []
    for threshold in range(30, 91, 5):
        cut = {**policy, "add": threshold / 100}
        choices = [model.choose(r["options"], r["old"], cut)[1] for r in records]
        hits = sum(bool(q["match"]) for q in choices if q)
        wrong = sum(not q["match"] for q in choices if q)
        stats.append(dict(cut=cut["add"], hits=hits, false=wrong))
    best = max(stats, key=lambda q: (q["hits"] - 3 * q["false"], -q["false"], q["cut"]))
    if best["hits"] <= 0:
        raise ValueError("No supported release")
    card.update(
        policy={**policy, "add": best["cut"]},
        calibration=dict(
            tiles=tiles,
            eligible=len(records),
            selection=stats,
            roles=results,
            sha256=digest(WORK / "calibration.json"),
            source=digest(src.OUT / "calibration-annotations.jsonl.gz"),
        ),
    )
    write(model.MODEL.with_suffix(".json"), card)
    print(card["policy"], results, best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = dict(collect=collect, fit=fit, calibrate=calibrate)
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
