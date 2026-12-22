"""Train a rotationally shared pitch-sector classifier on other buildings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import roof_branch_planes as previous
from .. import roof_junction_geometry as geometry
from . import train_pitch_meetings as prior
from .joint_pitch_sources import OUT, WORK
from .train_branch_planes import family_of
from .validate_valley_geographies import digest, read, write

MODEL = previous.MODEL.with_name("joint-pitches-v1")


def example(row):
    photo = prior.image(row)
    g = row["metresPerPixel"]
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    if not roof.is_valid or any(Polygon(h).area * g * g > 0.025 for h in roof.interiors):
        return
    family = family_of(photo, roof, g)
    if not family:
        return
    fit = geometry.image.edge.planes.registration.locate(photo, roof, g)
    offset = np.array(fit["offset"] if fit else [0.0, 0.0])
    ctx = geometry.image.context(photo, roof, g, offset, family == "mixed")
    candidates = geometry.proposals(ctx)
    if candidates is None:
        return
    o, tips, x = candidates
    arms = np.stack([np.repeat(o, 4, axis=0), tips[:, 1::2].reshape(-1, 2)], 1)
    refs = prior.survey_lines(row, "valley")
    match = prior.reference_pairs(arms, refs)
    hard = np.vstack([prior.survey_lines(row, k) for k in ("hip", "ridge", "step", "terrace-step")])
    confusion = prior.reference_pairs(arms, hard).any(1)
    y = match.any(1).reshape(len(o), 4)
    # Retain a map of the exact assignments for independent calibration.
    name = row["id"]
    file = WORK / "examples" / (name + ".npz")
    with file.with_suffix(".partial").open("wb") as f:
        np.savez(f, x=x, y=y, o=o, tips=tips, truth=refs, confusion=confusion)
    file.with_suffix(".partial").replace(file)
    return dict(
        id=name,
        sha=digest(file),
        family=family,
        groups=len(o),
        marks=len(refs),
        sectors=int(y.sum()),
        matched=int(match.any(0).sum()),
        cross=bool(y.all(1).any()),
    )


def collect():
    train, dev = prior.groups()
    (WORK / "examples").mkdir(parents=True, exist_ok=True)
    code = digest(Path(geometry.__file__))
    manifest = dict(features=code)
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        for k, batch in [("train", train), ("calibration", dev)]:
            stats = []
            for i, r in enumerate(pool.map(example, batch, chunksize=5), 1):
                if r:
                    stats.append(r)
                if i % 200 == 0:
                    print(
                        k,
                        i,
                        len(stats),
                        sum(r["sectors"] for r in stats),
                        sum(r["cross"] for r in stats),
                        flush=True,
                    )
            manifest[k] = dict(
                count=len(batch),
                source=digest(prior.src.OUT / (k + "-annotations.jsonl.gz")),
                tiles=sorted({r["spatialGroup"] for r in batch}),
                records=stats,
            )
    if code != digest(Path(geometry.__file__)):
        raise ValueError("Changed features")
    write(WORK / "examples/index.json", manifest)


def samples(split):
    index = read(WORK / "examples/index.json")
    if index["features"] != digest(Path(geometry.__file__)):
        raise ValueError("Changed features")
    for r in index[split]["records"]:
        p = WORK / "examples" / (r["id"] + ".npz")
        if digest(p) != r["sha"]:
            raise ValueError("Changed feature table")
        with np.load(p, allow_pickle=False) as data:
            yield r, data


def train():
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(42413)
    xs, ys, weights = [], [], []
    for _r, row in samples("train"):
        x = row["x"]
        y = row["y"]
        confuse = row["confusion"]
        positive = y.ravel()
        family = np.repeat(y.sum(1), 4)
        hard = positive | confuse | (family > 0)
        neg = np.flatnonzero(~hard)
        idx = np.r_[np.flatnonzero(hard), rng.choice(neg, min(65, len(neg)), replace=False)]
        xs.append(x.reshape(-1, x.shape[-1])[idx])
        ys.append(positive[idx])
        weights.append(np.where(positive, 5 + family * 2, 1 + confuse.astype(int))[idx])
    x, y = np.vstack(xs), np.concatenate(ys)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite evidence")
    print(x.shape, y.sum(), flush=True)
    idx = np.repeat(np.arange(len(x)), np.concatenate(weights))
    clf = HistGradientBoostingClassifier(
        max_iter=105,
        max_leaf_nodes=14,
        max_depth=6,
        learning_rate=0.088,
        l2_regularization=2.0,
        min_samples_leaf=18,
        early_stopping=False,
        random_state=42413,
    )
    clf.fit(x[idx], y[idx])
    tree = prior.export(clf)
    np.testing.assert_allclose(
        prior.model.parent.probability(x[::71], tree), clf.predict_proba(x[::71])[:, 1], atol=1.0e-6
    )
    dest = MODEL.with_suffix(".npz")
    prior.write_atomic_npz(dest, tree)
    index = read(WORK / "examples/index.json")
    card = dict(
        version=MODEL.name,
        sha256=digest(dest),
        parent=previous.weights()[0]["sha256"],
        features=index["features"],
        rows=len(x),
        positive=int(y.sum()),
        columns=x.shape[1],
        index=digest(WORK / "examples/index.json"),
    )
    for k in ("train", "calibration"):
        items = index[k].pop("records")
        card[k] = dict(
            **index[k],
            pitched=sum(r["family"] == "pitched" for r in items),
            mixed=sum(r["family"] == "mixed" for r in items),
            possibleFour=sum(r["cross"] for r in items),
            positiveRoofs=sum(r["sectors"] > 0 for r in items),
        )
    write(OUT / "trained.json", card)
    print(card, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("collect", "fit", "all"))
    step = parser.parse_args().step
    if step != "fit":
        collect()
    if step != "collect":
        train()
