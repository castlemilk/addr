"""Select aerial-only cutoffs on separate source areas, using actual finished roof drawings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import numpy as np

from .. import evaluate_valleys as signed
from .. import roof_aerial_valleys as model
from ..scene_training import atomic_json
from . import train_aerial_valleys as fit
from .prepare_parallel_folds import saved

data = fit.data
TIERS = data.TIERS
CITIES = ("Bern", "Christchurch")
METRICS = (
    "marked",
    "missed",
    "false",
    "coverageM",
    "unresolved",
    "supportedOther",
    "duplicates",
    "referenceM",
)


def policies(tier):
    return [
        dict(
            corner=c,
            opposite=o,
            withdraw=w,
            replaceMargin=0.05,
            limit=4 if tier == "automatic" else 6,
        )
        for c, o, w in product(
            (0.40, 0.60, 0.78, 0.90, 0.96, 1.01), (0.65, 0.82, 1.01), (0, 0.014, 0.045, 0.095)
        )
    ]


def key(p):
    return tuple(np.asarray(sorted(np.round(p, 3).tolist())).flat)


def memoized_labels(classify):
    if classify is None:
        return lambda points: np.zeros(len(points), int)
    labels = {}

    def cached(points):
        missing = {key(p): p for p in points if key(p) not in labels}
        if missing:
            labels.update(zip(missing, classify(list(missing.values())), strict=True))
        return [labels[key(p)] for p in points]

    return cached


def measure(refs, lines, g, classify):
    truth = (np.asarray(refs) * g).tolist()
    pixels = [r["points"] for r in lines if r["kind"] == "valley"]
    guesses = (np.asarray(pixels) * g).tolist()
    pairs = signed.line_match_pairs(truth, guesses)
    used = {j for _, j in pairs}
    extra = [p for j, p in enumerate(pixels) if j not in used]
    labels = classify(extra) if len(extra) else []
    duplicate = [
        bool(signed.line_match_pairs(truth, [(np.asarray(p) * g).tolist()])) for p in extra
    ]
    wrong = sum(d or (v >= 0 and v != 3) for v, d in zip(labels, duplicate, strict=True))
    other = sum(v == 3 and not d for v, d in zip(labels, duplicate, strict=True))
    cov = signed.coverage(truth, guesses)["human"]
    return np.array(
        [
            len(truth),
            len(truth) - len(pairs),
            wrong,
            cov["matchedM"],
            len(extra) - wrong - other,
            other,
            sum(duplicate),
            cov["totalM"],
        ]
    )


@cache
def learner():
    w = fit.panel.source.read(data.WORK / "weights.json")
    return w, model.arrays(w)


def recreate(r):
    p = [
        model.ev.Hypothesis(np.asarray(q) * r["g"], kind, group, ())
        for q, kind, group in zip(r["p"], r["kinds"], r["groups"], strict=True)
    ]
    x = np.asarray(r["x"])
    return p, x


def drawing_scorer(refs, g, classify):
    judge = memoized_labels(classify)
    cache = {}

    def score(lines):
        identity = tuple(sorted(key(v["points"]) for v in lines if v["kind"] == "valley"))
        if identity not in cache:
            cache[identity] = measure(refs, lines, g, judge)
        return cache[identity]

    return score


def run_job(job):
    w, forest = learner()
    rows = saved(fit.filename("validation", job))
    grids = {t: policies(t) for t in TIERS}
    result = {t: np.zeros((len(grid), len(METRICS))) for t, grid in grids.items()}
    samples = {r["id"]: r for r in rows}
    for uid, _, _, _, _, classify in fit.old.cases(job):
        if uid not in samples:
            continue
        r = samples[uid]
        props, x = recreate(r)
        if not props:
            continue
        prob = model.predict_scores(x, w, forest)
        score = drawing_scorer(r["refs"]["valley"], r["g"], classify)
        for t in TIERS:
            base = r["base"][t]
            before = score(base["lines"])
            for i, policy in enumerate(grids[t]):
                new = model.choose(base, props, x, prob, r["g"], policy)
                if new["aerialValleyEdits"]:
                    result[t][i] += score(new["lines"]) - before
    return data.region(job), result


def choose(grids):
    policy = {}
    for t in TIERS:
        options = []
        for i, trial in enumerate(policies(t)):
            by_area = [g[t][i] for g in grids.values()]
            summed = np.sum(by_area, axis=0)
            missed, false, covered = summed[1:4]
            if any(
                d[1] > 0
                or d[3] < -0.01
                or (d[2] > 0 if t == "automatic" else d[2] > max(0, -d[1] / 3))
                for d in by_area
            ):
                continue
            if missed > 0 or covered <= 0:
                continue
            options.append(
                (
                    (
                        -missed,
                        -false,
                        covered,
                        trial["corner"] + trial["opposite"],
                        -trial["withdraw"],
                    ),
                    trial,
                )
            )
        if options:
            policy[t] = max(options, key=lambda item: item[0])[1]
        else:
            policy[t] = dict(corner=1.01, opposite=1.01, withdraw=0, replaceMargin=0.05, limit=4)
    return policy


def calibrate(workers):
    acc = {c: {t: np.zeros((len(policies(t)), len(METRICS))) for t in TIERS} for c in CITIES}
    with ProcessPoolExecutor(workers) as pool:
        for city, raw in pool.map(run_job, sorted(fit.old.jobs("validation"))):
            for t in TIERS:
                acc[city][t] += raw[t]
    choices = choose(acc)
    summary = {
        t: [
            dict(
                policy=p,
                areas={c: dict(zip(METRICS, acc[c][t][i].tolist(), strict=True)) for c in CITIES},
            )
            for i, p in enumerate(policies(t))
        ]
        for t in TIERS
    }
    atomic_json(
        data.WORK / "calibration.json",
        dict(policy=choices, grid=summary, selector=fit.digest(model.__file__)),
    )
    for t, policy in choices.items():
        print(
            t,
            policy,
            next((r["areas"] for r in summary[t] if r["policy"] == policy), {}),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    calibrate(p.parse_args().workers)
