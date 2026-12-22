"""Learn two-patch level changes only on photographic chords that close a real region."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_terrace_platforms as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .fit_local_terraces import exported, roster
from .fit_terrace_relief import surface
from .local_terrace_trial import WORK
from .small_eave_returns import shell, write


def extract(job):
    part, folder, row = job
    cv2.setNumThreads(1)
    dest = WORK / "platforms" / part / (row["id"] + ".npz")
    if dest.is_file():
        return
    sur = surface(row)
    with np.load(WORK / "relief-features" / part / dest.name) as a:
        if sur:
            ind, x = model.patches(shell(row), row["g"], a["p"] / row["g"], a["s"], sur)
        else:
            ind, x = np.empty(0, int), np.empty((0, 0))
        dest.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            dest,
            x=x,
            p=a["p"][ind],
            y=a["y"][ind] & a["level"][ind],
            ref=a["ref"],
            family=a["family"],
        )


def run():
    with ProcessPoolExecutor(max_workers=5) as pool:
        for _ in pool.map(extract, roster("train") + roster("validation"), chunksize=7):
            pass

    def rows(stage):
        result = []
        for _, _, r in roster(stage):
            with np.load(WORK / "platforms" / stage / (r["id"] + ".npz")) as a:
                if len(a["y"]):
                    result.append(dict(a))
        return result

    train = rows("train")
    x = np.vstack([r["x"] for r in train])
    y = np.concatenate([r["y"] for r in train])
    est = HistGradientBoostingClassifier(
        max_iter=70,
        max_leaf_nodes=9,
        min_samples_leaf=20,
        l2_regularization=3,
        learning_rate=0.08,
        early_stopping=False,
        random_state=87,
    )
    est.fit(x, y, sample_weight=np.where(y, 2.0, 1.0))
    params = exported(est, "platform")
    np.testing.assert_allclose(
        model.scores(x[:100], params), est.predict_proba(x[:100])[:, 1], atol=1e-9
    )
    np.savez_compressed(WORK / "platform-weights.npz", **params)
    val = rows("validation")
    for r in val:
        r["sc"] = model.scores(r["x"], params)
    sweep = []
    from ..roof_local_terraces import select

    for cut in np.arange(0.25, 0.986, 0.025):
        tp, fp, count, pitched_false = 0, 0, 0, 0
        for r in val:
            v = r["sc"]
            ii = np.flatnonzero(v >= cut)
            if not len(ii):
                continue
            keep = select(r["p"][ii], np.zeros(len(ii), int), v[ii], np.ones(len(ii)), [cut], 1)
            n = len(line_match_pairs(r["ref"].tolist(), r["p"][ii[keep]].tolist()))
            tp += n
            fp += len(keep) - n
            count += n > 0
            if r["family"] == "pitched":
                pitched_false += len(keep) - n
        sweep.append(
            dict(
                cut=round(float(cut), 3),
                matched=tp,
                false=fp,
                roofs=count,
                pitchedFalse=pitched_false,
            )
        )
    ok = [
        e
        for e in sweep
        if e["roofs"] >= 5
        and e["matched"] / (e["matched"] + e["false"]) >= 0.85
        and e["pitchedFalse"] <= 3
    ]
    best = max(ok, key=lambda e: (e["matched"] - e["false"], -e["false"], e["cut"])) if ok else None
    write(
        WORK / "platform-fit.json",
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
