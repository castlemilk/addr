"""Fit ridge-section reliability on measured wings, then choose thresholds on separate geography."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import cv2
import numpy as np

from .. import roof_stepped_ridges as m
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import stepped_ridge_examples as composed
from .calibrate_roof_axes import fingerprint
from .evaluate_roof_axes import checked_versions, release
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .fit_fold_endpoints import iterator, jobs
from .fit_valley_network import case_keys
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved
from .reserve_stepped_ridges import FINAL_MANIFEST, MANIFEST, NZ_MANIFEST, WORK
from .score_parallel_folds import scored


def hypothetical(wings, rng, g):
    # Sensor errors on real training roofs: one chord crossing the step, or two
    # short fragments per wing. Ground truth is used only to grade the resulting axes.
    u = m.unit(wings[0].axis)[0]
    ordered = sorted(wings, key=lambda w: float(w.axis.mean(0) @ u))
    whole = [ordered[0].axis[0], ordered[-1].axis[1]]
    parts = []
    for w in ordered:
        direction = w.seam[1] - w.seam[0]
        side = m.transverse(m.unit(w.seam)[0])
        for lo, hi in (
            (rng.uniform(0.015, 0.15), rng.uniform(0.48, 0.72)),
            (rng.uniform(0.34, 0.56), rng.uniform(0.85, 1.00)),
        ):
            bias = rng.uniform(-0.38, 0.38)
            parts.append(
                w.seam[0]
                + np.array([lo, hi])[:, None] * direction
                + (bias + rng.uniform(-0.14, 0.14, 2))[:, None] * side / g
            )
    for axes in ([whole], parts):
        yield dict(
            lines=[
                dict(
                    id=f"sim-{i}",
                    kind="ridge",
                    points=np.asarray(p).tolist(),
                    score=0.8,
                    source="directRoofCrests",
                )
                for i, p in enumerate(axes)
            ],
            apexes=[],
        )


def labels(options, refs, g, clf):
    gt = (np.asarray(refs["ridge"]) * g).tolist()
    out = []
    for a in options:
        proposals = (np.asarray(a.lines) * g).tolist()
        hits = line_match_pairs(gt, proposals)
        confirmed = {j for _, j in hits}
        if clf is not None and len(confirmed) < len(proposals):
            codes = clf(a.lines)
            if any(c < 0 and j not in confirmed for j, c in enumerate(codes)):
                out.append(None)
                continue
            confirmed.update(j for j, c in enumerate(codes) if c == 1)
        out.append(int(len(confirmed) == len(a.lines)))
    return out


def collect(arg):
    split, job = arg
    cv2.setNumThreads(1)
    path = WORK / split / ("-".join(job) + ".json.gz")
    sig = [
        digest(p) for p in (m.__file__, __file__, composed.__file__, m.model.REGISTRATION, MANIFEST)
    ]
    if path.exists():
        cache = saved(path)
        if cache["binding"] == sig:
            return cache
    ids = []
    train = []
    val = []
    validation_examples = []
    n = 0
    previous = m.model.parent.consensus.releases()
    base_release = release()
    for uid, photo, roof, g, refs, clf, base in iterator(split, job):
        ids.extend(case_keys(job, [uid]))
        rng = np.random.default_rng(
            int.from_bytes(hashlib.sha256(("wing-sections:" + uid).encode()).digest()[:8], "big")
        )
        frame = m.model.optical.Aerial(photo, roof, g)
        more = composed.measured_examples(frame, refs, rng, hypothetical, clf)
        if split == "train":
            train.extend(more)
        else:
            validation_examples.extend(more)
        groups = m.eave_groups(roof, g)
        if not groups:
            continue
        frame = m.model.optical.Aerial(photo, roof, g)
        observed = [o for group in groups if (o := m.observe(frame, group))]
        if not observed:
            continue
        n += 1
        before = checked_versions(photo, roof, g, base, previous, base_release)["v18"]
        seen = set()
        for tier, graph in layers(before).items():
            options = m.proposals(frame, graph, observed, before["reviewCrests"])
            if split == "validation" and options:
                # Score each possible threshold decision once. Store the resulting axis graph
                # and reference IDs in the calibration cache, never the held-out labels.
                feasible = [
                    a
                    for opts in options
                    for a in opts
                    if m.physically_supported(a.features, a.method)
                ]
                if not feasible:
                    continue
                if len(feasible) > 10:
                    raise ValueError("Unexpected overlapping step chains on a validation roof")
                cache = {}
                old = scored(refs, graph["lines"], roof, g, clf is None, clf, cache)["ridge"]
                outcomes = {}
                for flags in product((False, True), repeat=len(feasible)):
                    choices = [a for flag, a in zip(flags, feasible, strict=True) if flag]
                    current = graph
                    used = set()
                    newlines = []
                    for a in choices:
                        if used.intersection(a.ids) or any(
                            m.duplicate(p, q, g) for p in a.lines for q in newlines
                        ):
                            continue
                        drawn, _ = m.redraw(current, a, g, 1.0)
                        current = {**current, "lines": drawn}
                        used.update(a.ids)
                        newlines.extend(a.lines)
                    score, hits = scored(refs, current["lines"], roof, g, clf is None, clf, cache)[
                        "ridge"
                    ]
                    outcomes["".join(str(int(k)) for k in flags)] = dict(
                        gained=len(hits - old[1]),
                        lost=len(old[1] - hits),
                        metres=score["coveredM"] - old[0]["coveredM"],
                        falseRemoved=old[0]["wrong"] - score["wrong"],
                        duplicateAdded=max(0, score["sameReference"] - old[0]["sameReference"]),
                    )
                val.append(
                    dict(
                        tier=tier,
                        choices=[(a.method, a.features.tolist()) for a in feasible],
                        outcomes=outcomes,
                    )
                )
            if split == "train":
                for origin, proposals in [
                    ("detector", options),
                    (
                        "perturbed",
                        [m.candidates(o, h, g) for o in observed for h in hypothetical(o, rng, g)],
                    ),
                ]:
                    for opts in proposals:
                        for a, y in zip(opts, labels(opts, refs, g, clf), strict=True):
                            key = (origin, tuple(a.features.round(6)))
                            if y is not None and key not in seen:
                                train.append((a.features.tolist(), y, origin))
                                seen.add(key)
    result = dict(
        binding=sig,
        ids=ids,
        train=train,
        val=val,
        observed=n,
        validationExamples=validation_examples,
    )
    compressed(path, result)
    print(split, job, len(ids), n, len(train), len(val), flush=True)
    return result


def fit(workers):
    from sklearn.linear_model import LogisticRegression

    args = [(s, j) for s in ("train", "validation") for j in jobs(s)]
    with ProcessPoolExecutor(workers) as pool:
        areas = list(pool.map(collect, args))
    development = {
        s: [b for a, b in zip(args, areas, strict=True) if a[0] == s]
        for s in ("train", "validation")
    }
    rosters = {s: [tuple(k) for row in vals for k in row["ids"]] for s, vals in development.items()}
    prior = read(m.model.REGISTRATION)
    if (
        set(rosters["train"]) & set(rosters["validation"])
        or any(len(set(ids)) != len(ids) for ids in rosters.values())
        or fingerprint(rosters["train"]) != prior["training"]["trainIds"]
        or fingerprint(rosters["validation"]) != prior["validation"]["ids"]
    ):
        raise ValueError("Development roofs changed")
    rows = [r for a in development["train"] for r in a["train"]]
    x = np.asarray([r[0] for r in rows])
    y = np.asarray([r[1] for r in rows])
    weights = np.asarray(
        [3 if r[2] == "detector" else 1 if r[2] == "perturbed" else 0.40 for r in rows]
    )
    if len(np.unique(y)) < 2:
        raise ValueError("Insufficient training positives or negatives")
    policy = dict(heads={})
    for method in ("gable", "seam"):
        # The two estimators register to different evidence. The photo-derived ridge
        # can be displaced from the ground outline by parallax.
        mask = (x[:, 15] == int(method == "seam")) & (x[:, 0] == int(method == "gable"))
        xx, yy, ww = x[mask], y[mask], weights[mask]
        xx = xx[:, : m.FEATURES.index("bridge_gable_end_error_m")]
        mu = np.average(xx, axis=0, weights=ww)
        scale = np.sqrt(np.average((xx - mu) ** 2, axis=0, weights=ww)).clip(0.15)
        lr = LogisticRegression(C=0.6, random_state=19, max_iter=700, class_weight="balanced")
        lr.fit((xx - mu) / scale, yy, sample_weight=ww)
        policy["heads"][method] = dict(
            mean=mu.tolist(),
            scale=scale.tolist(),
            weights=lr.coef_[0].tolist(),
            bias=float(lr.intercept_[0]),
        )
        if not np.allclose(
            lr.predict_proba((xx - mu) / scale)[:, 1],
            [m.probability(row, policy) for row in x[mask]],
        ):
            raise ValueError("Portable classifier diverged")
    augmented = [
        (
            row[1],
            "seam" if row[0][15] else "gable",
            np.asarray(row[0]),
            m.probability(np.asarray(row[0]), policy),
        )
        for region in development["validation"]
        for row in region["validationExamples"]
        if m.physically_supported(row[0], "seam" if row[0][15] else "gable")
    ]
    trials = []
    for a, b in product((0.35, 0.50, 0.65, 0.78), (0.35, 0.50, 0.65, 0.78)):
        threshold = dict(gable=a, seam=b, corroborated=0.20)
        by = {t: Counter() for t in ("automatic", "review")}
        for reg in development["validation"]:
            for row in reg["val"]:
                key = "".join(
                    str(
                        int(
                            m.probability(np.asarray(f), policy)
                            >= m.cutoff(np.asarray(f), method, threshold)
                        )
                    )
                    for method, f in row["choices"]
                )
                by[row["tier"]].update(row["outcomes"][key])
        check = {
            method: {
                f: sum(
                    1
                    for y, name, x, prob in augmented
                    if name == method
                    and (prob >= m.cutoff(x, name, threshold)) == flag
                    and y == truth
                )
                for f, flag, truth in (
                    ("tp", True, 1),
                    ("fp", True, 0),
                    ("fn", False, 1),
                    ("tn", False, 0),
                )
            }
            for method in ("gable", "seam")
        }
        trials.append(dict(minimum=threshold, results=by, composed=check))

    def rank(t):
        safe = all(
            v["lost"] == 0 and v["falseRemoved"] >= 0 and v["duplicateAdded"] == 0
            for v in t["results"].values()
        )
        metrics = t["results"]["review"]
        # If adjacent thresholds scored identically, prefer a modest 50% threshold.
        curve = sum(
            c["tp"] / max(1, c["tp"] + c["fn"]) + c["tn"] / max(1, c["tn"] + c["fp"])
            for c in t["composed"].values()
        )
        return (
            safe,
            metrics["gained"] - 2 * metrics["lost"],
            metrics["falseRemoved"],
            metrics["metres"],
            curve,
            -sum(abs(v - 0.50) for v in t["minimum"].values()),
        )

    best = max(trials, key=rank)
    policy["minimum"] = best["minimum"]
    if not rank(best)[0]:
        raise ValueError(
            "No validation operating point preserved reference matches and controlled false ridges"
        )
    atomic_json(WORK / "operating-points.json", trials)
    card = dict(
        version=m.VERSION,
        features=m.FEATURES,
        model=digest(m.__file__),
        parent=digest(m.model.REGISTRATION),
        weightsSource=digest(__file__),
        reserved=digest(MANIFEST),
        reservedChristchurch=digest(NZ_MANIFEST),
        reservedConfirmation=digest(FINAL_MANIFEST),
        policy=policy,
        training=dict(
            roofs=len(rosters["train"]),
            ids=fingerprint(rosters["train"]),
            candidates=len(rows),
            positive=int(y.sum()),
            observedRoofs=sum(a["observed"] for a in development["train"]),
            bySource={
                s: dict(
                    total=sum(r[2] == s for r in rows),
                    positive=sum(r[1] for r in rows if r[2] == s),
                )
                for s in ("detector", "perturbed", "composed")
            },
        ),
        validation=dict(
            roofs=len(rosters["validation"]),
            ids=fingerprint(rosters["validation"]),
            results=best["results"],
            composed=best["composed"],
            observedRoofs=sum(a["observed"] for a in development["validation"]),
            eligibleTierDrawings=sum(len(a["val"]) for a in development["validation"]),
        ),
    )
    atomic_json(m.REGISTRATION, card)
    print(
        "Calibration",
        json.dumps({k: card[k] for k in ("training", "validation")}),
        best["minimum"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    fit(p.parse_args().workers)
