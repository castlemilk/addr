"""Fit and calibrate full measured step runs away from all previously reported roofs."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_local_terraces as model
from .. import roof_terrace_extents as extent
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .fit_local_terraces import answers, exported, flat_flank, roster
from .fit_terrace_relief import exact_span, surface
from .local_terrace_trial import WORK
from .small_eave_returns import shell, write


def extract(job):
    part, folder, row = job
    cv2.setNumThreads(1)
    file = WORK / "extent-features" / part / (row["id"] + ".npz")
    if file.exists():
        return
    su = surface(row)
    g = row["g"]
    roof = shell(row)
    with np.load(WORK / "relief-features" / part / file.name) as a:
        ref = a["ref"]
        family = str(a["family"])
        seeds = a["p"] / g
    q = extent.spans(roof, g, seeds, su) if su is not None else np.empty((0, 2, 2))
    if len(q):
        feat = extent.features(q, roof, g, su)
        ans = answers(folder)[row["id"]]
        y = exact_span(q * g, ref) & flat_flank(
            q, np.array(ans["mesh"]), np.array(ans["pixelOrigin"]), g
        )
    else:
        feat, y = np.empty((0, 0)), np.empty(0, bool)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, x=feat, p=q * g, ref=ref, y=y, family=family)


def run():
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(
            pool.map(extract, roster("train") + roster("validation"), chunksize=6), 1
        ):
            if i % 400 == 0:
                print(i, flush=True)

    def rows(part):
        v = []
        for _, _, r in roster(part):
            with np.load(WORK / "extent-features" / part / (r["id"] + ".npz")) as a:
                if len(a["y"]):
                    v.append(dict(a))
        return v

    train, val = rows("train"), rows("validation")
    x = np.vstack([r["x"] for r in train])
    y = np.concatenate([r["y"] for r in train])
    w = np.concatenate([np.full(len(r["y"]), 1 / np.sqrt(max(5, len(r["y"])))) for r in train])
    w /= w.mean()
    est = HistGradientBoostingClassifier(
        max_iter=110,
        max_leaf_nodes=17,
        min_samples_leaf=24,
        l2_regularization=2.0,
        early_stopping=False,
        learning_rate=0.085,
        random_state=487,
    )
    est.fit(x, y, sample_weight=w * np.where(y, 3.0, 1.0))
    params = exported(est, "extent")
    np.testing.assert_allclose(
        model.predict_head(x[:100], params, "extent"), est.predict_proba(x[:100])[:, 1], atol=1e-9
    )
    np.savez_compressed(WORK / "extent-weights.npz", **params)
    for r in val:
        r["v"] = model.predict_head(r["x"], params, "extent")
    sweep = []
    for cut in np.arange(0.4, 0.99, 0.025):
        hit = fp = sites = pitched = 0
        for r in val:
            v = r["v"]
            ii = np.flatnonzero(v >= cut)
            if not len(ii):
                continue
            keep = model.select(
                r["p"][ii], np.zeros(len(ii), int), v[ii], np.ones(len(ii)), [cut], 1.0
            )
            m = len(line_match_pairs(r["ref"].tolist(), r["p"][ii[keep]].tolist()))
            hit += m
            fp += len(keep) - m
            sites += m > 0
            if r["family"] == "pitched":
                pitched += len(keep) - m
        sweep.append(
            dict(cut=round(float(cut), 3), matched=hit, false=fp, roofs=sites, pitchedFalse=pitched)
        )
    ok = [
        v
        for v in sweep
        if v["roofs"] >= 5 and v["matched"] >= 4 * v["false"] and v["pitchedFalse"] <= 3
    ]
    best = max(ok, key=lambda v: (v["matched"] - v["false"], -v["false"], v["cut"])) if ok else None
    write(
        WORK / "extent-fit.json",
        dict(
            trainRoofs=len(train),
            examples=len(y),
            positives=int(y.sum()),
            calibrationRoofs=len(val),
            selected=best,
            sweep=sweep,
        ),
    )
    print(len(train), len(y), int(y.sum()), best, flush=True)


if __name__ == "__main__":
    run()
