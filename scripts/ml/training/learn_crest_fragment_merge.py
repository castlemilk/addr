"""Learn which observed fragments describe one crest; tune only on development geography."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import crest_fragment_merge as model
from . import learn_merged_crest as fit
from .valley_span_metrics import measure

ends, old, d = model.ends, fit.old, fit.dataset
OUT = model.OUT


def scene(job):
    split, row, b, truth = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    lines, _, _ = ends.refine(im, roof, g, b["upstream"], (b["lines"], b["edits"], b["mapping"]))
    return (
        ends.Frame(im, roof, g),
        lines,
        truth,
        model.constraints(lines, b["edits"], {int(k): v for k, v in b["mapping"].items()}, g),
    )


def noisy_piece(seg, u, n, length, rng, a, b, offset):
    fractions = np.array([a, b])[:, None]
    return seg[0] + u * fractions * length + (offset + rng.normal(0, 0.10, (2, 1))) * n


def train_rows(job):
    frame, lines, truth, protected = scene(job)
    peaks = [
        ends.geom.base.path(line) * frame.g
        for line in lines
        if line["kind"] == "ridge" and len(line["points"]) == 2
    ]
    labels = [fit.reference(p, truth, frame.g) for p in peaks]
    out = []
    for i, j in combinations(range(len(peaks)), 2):
        x = model.observations(frame, peaks[i], peaks[j])
        if x is None:
            continue
        a, b = labels[i], labels[j]
        same = a is not None and b is not None and (np.allclose(a, b) or np.allclose(a, b[::-1]))
        out.append((x, int(same), 1.0, "original"))
    rng = np.random.default_rng(old.trials.seed("real-crest-pieces/" + job[1]["id"]))
    for t in rng.permutation(len(truth))[:4]:
        seg = ends.geom.base.path(truth[t]) * frame.g
        u = ends.unit(seg[1] - seg[0])
        n = ends.geom.normal(u)
        L = np.linalg.norm(seg[1] - seg[0])
        if L < 3.2:
            continue

        p = noisy_piece(
            seg, u, n, L, rng, rng.uniform(0, 0.16), rng.uniform(0.55, 0.9), rng.normal(0, 0.09)
        )
        for same in (True, False):
            offset = rng.normal(0, 0.12) if same else rng.choice([-1, 1]) * rng.uniform(0.50, 1.15)
            q = noisy_piece(
                seg, u, n, L, rng, rng.uniform(0.15, 0.49), rng.uniform(0.85, 1.0), offset
            )
            x = model.observations(frame, p, q)
            if x is not None:
                out.append((x, int(same), 0.35, "fragment-control"))
    return out


def train():
    jobs = fit.fold_jobs("train")
    with ProcessPoolExecutor(6) as pool:
        data = list(pool.map(train_rows, jobs, chunksize=2))
    obs = [v for roof in data for v in roof]
    X = np.stack([v[0] for v in obs])
    y = np.array([v[1] for v in obs])
    w = np.array([v[2] for v in obs])
    h = HistGradientBoostingClassifier(
        max_depth=3,
        min_samples_leaf=12,
        learning_rate=0.060,
        max_iter=105,
        l2_regularization=3,
        early_stopping=False,
        random_state=41527,
    ).fit(X, y, sample_weight=w)
    OUT.mkdir(exist_ok=True, parents=True)
    packed = fit.prior.trees.export(h)
    if not np.allclose(ends.endpoint_score(packed, X), h.decision_function(X), atol=1e-8):
        raise ValueError("Fragment export differs")
    np.savez_compressed(OUT / "merge.npz", **packed)
    typ = {
        k: {
            "same": sum(row[1] for row in obs if row[3] == k),
            "total": sum(row[3] == k for row in obs),
        }
        for k in ("original", "fragment-control")
    }
    old.corpus.save(
        OUT / "training.json",
        dict(
            engine=ends.whole.sha(Path(model.__file__)),
            weights=ends.whole.sha(OUT / "merge.npz"),
            trainer=ends.whole.sha(Path(__file__)),
            terminalPolicy=ends.whole.sha(d.OUT / "selection.json"),
            roofs=len(data),
            contributingRoofs=sum(bool(x) for x in data),
            observations=typ,
            geometry="Observed fragments on original photos, supplemented with overlapping or offset drawing fragments on training roofs.",
        ),
    )
    print("Merge training", typ, flush=True)


def options():
    return [
        dict(confidence=c, width=w)
        for c, w in product((0.48, 0.63, 0.76, 0.88, 0.96, 1.1), (0.25, 0.42, 0.62))
    ]


def grade(marks, lines, g):
    v = measure(
        [(ends.geom.base.path(line) * g).tolist() for line in marks],
        [(ends.geom.base.path(line) * g).tolist() for line in lines if line["kind"] == "ridge"],
    )
    return np.array(
        [
            len(v["matches"]),
            v["drawn"] - len(v["matches"]),
            len(v["whole"]),
            len(v["precise"]),
            v["coveredM"],
            v["unsupportedM"],
        ]
    )


def development(job):
    frame, lines, truth, protected = scene(job)
    pairs = model.pairs(frame, lines)
    rules = options()
    result = np.zeros((len(rules), 8))
    if not pairs:
        return result
    start = grade(truth, lines, frame.g)
    before = d.previous.test.ridge_matches(lines, truth, frame.g)[1]
    combines = {}
    grades = {}
    for i, rule in enumerate(rules):
        out, log, mapping = model.apply(frame, lines, pairs, rule, protected, combines)
        if not log:
            continue
        key = tuple(mapping.items())
        if key not in grades:
            after = d.previous.test.ridge_matches(out, truth, frame.g)[1]
            endscores = d.previous.test.end_metrics(before, after)
            over = endscores["after"]["overshootCount"] - endscores["before"]["overshootCount"]
            lost = len(before.keys() - after.keys())
            grades[key] = np.r_[grade(truth, out, frame.g) - start, over, lost]
        result[i] = grades[key]
    return result


def select():
    jobs = fit.fold_jobs("dev")
    with ProcessPoolExecutor(6) as p:
        results = list(p.map(development, jobs, chunksize=2))
    scores = np.stack(results).sum(0)
    out = []
    for rule, s in zip(options(), scores, strict=True):
        hit, fp, full, exact, covered, extra, over, lost = s
        utility = (
            4 * hit
            - 2.5 * fp
            + 0.75 * full
            + exact
            + 0.8 * covered
            - 0.7 * extra
            - 3 * over
            - 4 * lost
        )
        if hit < 0 or over > 0 or covered < -0.25 or fp > 0:
            utility -= 10000
        out.append(
            dict(
                rule=rule,
                utility=float(utility),
                deltas=dict(
                    zip(
                        (
                            "hits",
                            "false",
                            "full",
                            "precise",
                            "coveredM",
                            "unsupportedM",
                            "overrun",
                            "lostMatches",
                        ),
                        s.tolist(),
                        strict=True,
                    )
                ),
            )
        )
    best = max(out, key=lambda v: v["utility"])
    old.corpus.save(
        OUT / "selection.json",
        dict(
            training=ends.whole.sha(OUT / "training.json"),
            rule=best["rule"],
            developmentRoofs=len(jobs),
            winner=best,
            alternatives=out,
        ),
    )
    print(best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "select"))
    {"train": train, "select": select}[p.parse_args().stage]()
