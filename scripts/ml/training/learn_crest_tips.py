"""Learn individual crest endpoints and compare decision thresholds on disjoint development roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import crest_tip as tip
from . import evaluate_natural_crest as evaluate
from . import learn_natural_crest as learn
from . import select_natural_crest as select

geom, whole, old, roofs = learn.geom, learn.model, learn.old, learn.roofs
OUT, WORK = tip.OUT, learn.WORK


def train_roof(job):
    row, lines, marks = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(roofs.ROLE, row)
    frame = geom.Frame(im, roof, g)
    rng = np.random.default_rng(old.trials.seed("one-end/" + row["id"]))
    samples = []
    augmented = 0

    def add(drawing, i, end, ref, weight):
        v = tip.options(frame, drawing, i, end)
        if v is None:
            return
        p, k, x = v
        y = np.zeros(len(p), bool) if ref is None else np.linalg.norm(p - ref, axis=1) <= 0.5
        samples.append((x, y, np.full(len(p), weight / len(p))))

    for slot, line in enumerate(lines):
        if line["kind"] != "ridge" or len(line["points"]) != 2:
            continue
        coords = geom.base.path(line) * g
        for end in (0, 1):
            add(lines, slot, end, old.trials.target_error(coords, end, marks, g), 1.0)
    usable = [q for q in marks if np.linalg.norm(np.diff(geom.base.path(q), axis=0)) * g >= 3.2]
    for ix in rng.permutation(len(usable))[:2]:
        q = geom.base.path(usable[ix]) * g
        size, u = geom.base.axes(q[None])
        size = size[0]
        u = u[0]
        n = geom.normal(u)
        for end in (0, 1):
            observed = q.copy()
            observed += rng.normal(0, 0.12) * n
            observed[end] += (1 if end == 0 else -1) * u * rng.uniform(0.8, 0.72 * size)
            observed[end] += rng.normal(0, 0.11) * n
            # The photo stays untouched. Only a training input line is clipped. Include real
            # terminal controls on the same physical crest so the model learns when to stop.
            for refseed in (observed, q + rng.normal(0, 0.12) * n):
                line = dict(
                    kind="ridge",
                    points=(refseed / g).tolist(),
                    score=float(rng.uniform(0.45, 0.93)),
                )
                a = lines + [line]
                add(a, len(lines), end, q[end], 0.65)
                augmented += 1
    if not samples:
        return None
    x, y, w = [np.concatenate([s[j] for s in samples]) for j in range(3)]
    return x, y, w, len(samples), augmented


def fit():
    train = roofs.photos("train")
    refs = learn.references("train")
    baseline = {r["id"]: r["lines"] for r in old.corpus.records(WORK / "train-baseline.jsonl")}
    jobs = [(r, baseline[r["id"]], refs[r["id"]]) for r in train]
    with ProcessPoolExecutor(6) as pool:
        rows = [r for r in pool.map(train_roof, jobs, chunksize=3) if r is not None]
    x, y, w = [np.concatenate([r[i] for r in rows]) for i in range(3)]
    w *= len(w) / w.sum()
    learner = HistGradientBoostingClassifier(
        max_iter=155,
        max_depth=5,
        max_leaf_nodes=21,
        min_samples_leaf=20,
        learning_rate=0.075,
        l2_regularization=1.8,
        early_stopping=False,
        random_state=9942,
    ).fit(x, y, sample_weight=w)
    a = learn.trees.export(learner)
    probe = x[::31]
    if not np.allclose(
        learn.trees.endpoint_score(a, probe), learner.decision_function(probe), atol=1.0e-8
    ):
        raise ValueError("Exported model differs")
    OUT.mkdir(exist_ok=True)
    dest = OUT / "tip.npz"
    np.savez_compressed(dest, **a)
    old.corpus.save(
        OUT / "training.json",
        dict(
            weights=whole.sha(dest),
            engine=whole.sha(Path(tip.__file__)),
            trainer=whole.sha(Path(__file__)),
            geometry=whole.sha(Path(geom.__file__)),
            parentTraining=whole.sha(learn.OUT / "training.json"),
            registration=whole.sha(learn.OUT / "enrollment.json"),
            candidateEnds=len(y),
            positiveEnds=int(y.sum()),
            trainingRoofs=len(train),
            contributingRoofs=len(rows),
            tipTrials=sum(r[3] for r in rows),
            extraTrainingTips=sum(r[4] for r in rows),
            imageInputs="Unaltered original aerials. Paired shortened or complete input drawing seeds used on training roofs only.",
        ),
    )
    print("Trained", len(y), "individual tip candidates", flush=True)


def rules():
    return [
        dict(prob=p, gain=h, width=w, extra=e)
        for p, h in ((0.34, 0.12), (0.50, 0.20), (0.65, 0.27), (0.78, 0.35), (0.90, 0.45))
        for w, e in ((0.35, 0.25), (0.65, 0.5), (0.95, 0.65))
    ]


def dev_roof(job):
    (role, r, b), marks = job
    cv2.setNumThreads(1)
    im, shell, g = old.fit.field.photo_roof(role, r)
    evidence = tip.inspect(im, shell, g, b["lines"])
    cache = {}
    scores = []
    basemetrics = old.earlier.ends.moves.first.score(marks, True, b["lines"], g)[0]["ridge"]
    baseends = evaluate.ridge_matches(b["lines"], marks, g)[1]
    for rule in rules():
        lines, _, _ = tip.render(b["lines"], g, evidence, rule)
        key = tuple(str(line["points"]) for line in lines if line["kind"] == "ridge")
        if key not in cache:
            m = old.earlier.ends.moves.first.score(marks, True, lines, g)[0]["ridge"]
            ends = evaluate.ridge_matches(lines, marks, g)[1]
            delta = evaluate.end_metrics(baseends, ends)
            cache[key] = {
                k: m[k] - basemetrics[k] for k in ("missed", "confirmedFalse", "full", "coveredM")
            } | {
                k: delta["after"][k] - delta["before"][k]
                for k in ("overshootCount", "overshootM", "shortCount", "shortM")
            }
        scores.append(cache[key])
    return scores


def calibrate():
    marks = learn.references("dev")
    jobs = [(j, marks[j[1]["id"]]) for j in select.dev_inputs()]
    with ProcessPoolExecutor(6) as pool:
        trials = list(pool.map(dev_roof, jobs, chunksize=2))
    ledger = []
    for i, rule in enumerate(rules()):
        m = roofs.parent.roofs.parent.accumulated([r[i] for r in trials])
        util = (
            -4 * m["missed"]
            - 0.6 * m["confirmedFalse"]
            + 0.48 * m["coveredM"]
            - 1.9 * m["overshootCount"]
            - 0.35 * m["overshootM"]
            + 0.6 * m["full"]
            - 0.2 * m["shortM"]
        )
        ledger.append(dict(rule=rule, gain=m, utility=round(util, 6)))
    # Prefer policies that preserve mark coverage and avoid introducing extra overshoots.
    admissible = [
        r
        for r in ledger
        if r["gain"]["missed"] <= 0
        and r["gain"]["coveredM"] >= -0.01
        and r["gain"]["overshootCount"] <= 0
    ]
    if not admissible:
        admissible = [
            r for r in ledger if r["gain"]["missed"] <= 0 and r["gain"]["coveredM"] >= -0.01
        ] or ledger
    best = max(admissible, key=lambda r: r["utility"])
    old.corpus.save(
        OUT / "selection.json",
        dict(
            rule=best["rule"],
            developmentRoofs=len(jobs),
            training=whole.sha(OUT / "training.json"),
            candidatePolicies=ledger,
            selectedDevelopment=best,
        ),
    )
    print("Selected on separate development roofs", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "calibrate"))
    args = p.parse_args()
    {"fit": fit, "calibrate": calibrate}[args.stage]()
