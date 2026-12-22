"""Learn wing valley evidence from spatially separate survey tiles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_extension_evidence as core
from .. import roof_gable_returns as returns
from . import train_joint_pitches as dataset
from .side_pitch_sources import OUT, WORK
from .validate_valley_geographies import digest, read, write

prior = dataset.prior
MODEL = returns.joint.MODEL.with_name("side-pitches-v1")
BANK = WORK / "bank"


def extract(job):
    record, row = job
    uid = row["id"]
    dest = BANK / (uid + ".npz")
    src = dataset.WORK / "examples" / dest.name
    if record["sha"] != digest(src):
        raise ValueError("Features changed")
    photo = prior.image(row)
    g = row["metresPerPixel"]
    shape = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    fit = core.geom.image.edge.planes.registration.locate(photo, shape, g)
    ctx = core.geom.image.context(
        photo, shape, g, np.array(fit["offset"] if fit else [0.0, 0.0]), record["family"] == "mixed"
    )
    if not ctx:
        return
    p = core.pool(ctx)
    with np.load(src, allow_pickle=False) as z:
        # Include arm lengths from the main body on roofs with a second wing.
        o, tips = z["o"], z["tips"][:, 1::2]
        ids = np.unique(np.linspace(0, len(o) - 1, min(14, len(o))).round().astype(int))
        a = np.repeat(o[ids], 4, axis=0)
        b = tips[ids].reshape(-1, 2)
        extra = np.vstack([np.stack([a, a + run * (b - a)], 1) for run in (0.56, 1.0)])
        p = np.vstack([p, core.canonical(extra)])
        refs = z["truth"]
    p = p[core.norm(p[:, 0] - p[:, 1], axis=1) > 1.0]
    x = core.profile(ctx, p)
    if x is None or not np.isfinite(x).all():
        raise ValueError(uid)
    pos = prior.reference_pairs(p, refs).any(1)
    other = np.vstack(
        [prior.survey_lines(row, k) for k in ("hip", "ridge", "step", "terrace-step")]
    )
    hard = prior.reference_pairs(p, other).any(1)
    near = np.zeros(len(pos), bool)
    if len(refs):
        near = prior.endpoint_gaps(p, refs).min(1) < 1.35
    prior.write_atomic_npz(dest, dict(x=x, p=p, hit=pos, hard=hard, near=near))
    return dict(
        id=uid,
        sha=digest(dest),
        n=len(p),
        valleys=int(pos.sum()),
        family=record["family"],
        tile=row["spatialGroup"],
    )


def collect():
    BANK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    src = dataset.WORK / "examples/index.json"
    book = read(src)
    card = returns.joint.weights()[0]
    if digest(src) != card["index"]:
        raise ValueError("Old sample")
    code = digest(Path(core.__file__))
    table = dict(features=code, index=card["index"])
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        for split, rows in zip(["train", "calibration"], prior.groups(), strict=True):
            records = {r["id"]: r for r in book[split]["records"]}
            jobs = [(records[r["id"]], r) for r in rows if r["id"] in records]
            batch = []
            for i, summary in enumerate(pool.map(extract, jobs, chunksize=6), 1):
                if summary:
                    batch.append(summary)
                if i % 200 == 0:
                    print(
                        split,
                        i,
                        sum(r["n"] for r in batch),
                        sum(r["valleys"] for r in batch),
                        flush=True,
                    )
            table[split] = batch
    if code != digest(Path(core.__file__)):
        raise ValueError("Features changed")
    write(BANK / "index.json", table)


def fit():
    src = BANK / "index.json"
    table = read(src)
    if table["features"] != digest(Path(core.__file__)):
        raise ValueError("Changed features")
    xx, yy, cost = [], [], []
    for row in table["train"]:
        file = BANK / (row["id"] + ".npz")
        if digest(file) != row["sha"]:
            raise ValueError("Changed labels")
        with np.load(file) as v:
            xx.append(v["x"])
            yy.append(v["hit"])
            cost.append(np.where(v["hit"], 4.0, 1.0 + v["hard"] + 0.5 * v["near"]))
    x, y, w = np.vstack(xx), np.concatenate(yy), np.concatenate(cost)
    clf = HistGradientBoostingClassifier(
        max_iter=130,
        max_leaf_nodes=18,
        max_depth=6,
        min_samples_leaf=26,
        l2_regularization=3,
        learning_rate=0.087,
        random_state=11981,
        early_stopping=False,
    )
    clf.fit(x, y, sample_weight=w)
    h = prior.export(clf)
    np.testing.assert_allclose(
        prior.model.parent.probability(x[::89], h), clf.predict_proba(x[::89])[:, 1], atol=1e-6
    )
    prior.write_atomic_npz(MODEL.with_suffix(".npz"), h)
    card = dict(
        version=MODEL.name,
        sha256=digest(MODEL.with_suffix(".npz")),
        parent=digest(returns.POLICY),
        features=table["features"],
        index=digest(src),
        columns=x.shape[1],
    )
    for split in ("train", "calibration"):
        batch = table[split]
        card[split] = dict(
            source=returns.joint.weights()[0][split]["source"],
            tiles=sorted({r["tile"] for r in batch}),
            pitched=sum(r["family"] == "pitched" for r in batch),
            mixed=sum(r["family"] == "mixed" for r in batch),
            positiveRoofs=sum(r["valleys"] > 0 for r in batch),
            n=sum(r["n"] for r in batch),
            positive=sum(r["valleys"] for r in batch),
        )
    print(card, flush=True)
    write(OUT / "trained.json", card)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["collect", "fit", "all"])
    action = p.parse_args().action
    if action != "fit":
        collect()
    if action != "collect":
        fit()
