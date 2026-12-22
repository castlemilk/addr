"""Fit the full-eave optical ridge pass and calibrate it on disjoint validation roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import roof_wing_extension as extension
from .. import roof_wing_release as release
from ..scene_training import atomic_json
from . import collect_wing_axes as data
from . import train_wing_axes as learner
from .prepare_parallel_folds import compressed, saved
from .train_valley_branches import export

OUT = data.OUT
META = OUT / "extension-training.json"


def folder():
    return data.WORK / (
        "full-spans-" + data.digest(extension.__file__)[:12] + data.digest(__file__)[:10]
    )


def collect(arg):
    split, job, part = arg
    filename = f"{split}-{job[0]}-{job[1]}-{part}.json.gz"
    cache = folder() / filename
    if cache.exists():
        return
    rows = []
    for uid, im, roof, g, truth, judge in data.development(job, split, part):
        base, signature = data.parent(uid, im, roof, g)
        opts = extension.candidates(im, roof, g, base)
        record = data.labels("ridge", truth["ridge"], opts, base, g, judge)
        rows.append(
            dict(
                id=uid,
                city="Bern" if job[1] == "bern" else "Christchurch",
                photo=signature,
                g=g,
                **record,
                candidates=opts,
            )
        )
    compressed(cache, rows)


def run():
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("This model has already produced sealed independent drawings")
    sets = {}
    for split in ("train", "validation"):
        sets[split] = []
        for _, job, part in data.jobs(split):
            sets[split].extend(saved(folder() / f"{split}-{job[0]}-{job[1]}-{part}.json.gz"))
    trained = data.prior.old.read(OUT / "training.json")["roster"]
    if any(
        sorted((r["city"], r["id"]) for r in rows) != list(map(tuple, trained[k]))
        for k, rows in sets.items()
    ):
        raise ValueError(
            "Full-wing training is using different buildings from the registered split"
        )
    x, y, w = [], [], []
    for r in sets["train"]:
        positive = set(r["missed"])
        items = []
        for j, (hit, wrong) in enumerate(zip(r["matches"], r["knownFalse"], strict=True)):
            label = bool(positive.intersection(hit))
            if label or wrong:
                items.append((r["candidates"][j]["x"], label))
        for values, label in items:
            x.append(values)
            y.append(label)
            w.append(1 / max(1, len(items) / 16) ** 0.5)
    x = np.asarray(x)
    y = np.asarray(y)
    w = np.asarray(w)
    w = np.where(y, w * np.sqrt(w[~y].sum() / w[y].sum()), w)
    rows = [r for r in sets["validation"] if r["candidates"]]
    best = None
    for size in (7, 15):
        est = HistGradientBoostingClassifier(
            max_leaf_nodes=size,
            min_samples_leaf=16,
            learning_rate=0.07,
            max_iter=90,
            early_stopping=False,
            l2_regularization=3,
            random_state=751,
        )
        with threadpool_limits(limits=1):
            est.fit(x, y, sample_weight=w)
            weights = export(est)
        score = np.full((len(rows), 4), -2.0)
        found = np.zeros((len(rows), 5), int)
        for i, r in enumerate(rows):
            opts = r["candidates"]
            s = release.probabilities(np.asarray([p["x"] for p in opts]), weights)
            ix = release.ranked("ridge", opts, s, r["g"], 4)
            score[i, : len(ix)] = s[ix]
            for n in range(1, len(ix) + 1):
                found[i, n] = learner.hits([r["matches"][j] for j in ix[:n]], set(r["missed"]))
        upper = sum(learner.hits(r["matches"], set(r["missed"])) for r in rows)
        key, rule, metrics = learner.operating(score, found, upper)
        review = int(found[:, 1].sum())
        order = (*key, review)
        if best is None or order > best[0]:
            best = (order, rule, metrics, weights, review)
    _, rule, metrics, weights, review = best
    np.savez_compressed(release.EXTENSION_WEIGHTS, **weights)
    atomic_json(
        META,
        dict(
            geometry=data.digest(extension.__file__),
            selector=data.digest(__file__),
            development=data.digest(OUT / "training.json"),
            trainingCandidates=len(y),
            trainingPositive=int(y.sum()),
            validation=metrics,
            firstChoiceMatches=review,
            rule=rule,
        ),
    )
    card = {"version": release.VERSION, "core": data.digest(release.CORE_CARD)}
    card.update(
        code=data.digest(release.__file__),
        extension=data.digest(extension.__file__),
        extensionWeights=data.digest(release.EXTENSION_WEIGHTS),
        extensionRule=rule,
        extensionTraining=data.digest(META),
    )
    atomic_json(release.CARD, card)
    release.config()
    print("Full ridge", rule, metrics, review, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "prepare":
        with ProcessPoolExecutor(args.workers, initializer=data.init) as ex:
            list(ex.map(collect, [*data.jobs("validation"), *data.jobs("train")]))
    else:
        run()
