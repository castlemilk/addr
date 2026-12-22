"""Learn to accept or abstain on whole-wing proposals on separate development blocks."""

from itertools import product

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import roof_wing_release as model
from ..scene_training import atomic_json
from . import collect_wing_axes as samples
from . import wing_endpoint_labels as endpoints
from .prepare_parallel_folds import saved
from .train_valley_branches import export

OUT = samples.OUT


def load(split):
    directory = samples.folder()
    blocks = [
        directory / f"{s}-{tile}-{region}-{part}.json.gz"
        for s, (tile, region), part in samples.jobs(split)
    ]
    if not all(p.is_file() for p in blocks):
        raise ValueError(f"Missing {sum(not p.exists() for p in blocks)} development blocks")
    rows = []
    for p in blocks:
        grading = saved(endpoints.folder() / p.name)
        for row in saved(p):
            for k, quality in grading[row["id"]].items():
                row["data"][k]["endpoint"] = quality
            rows.append(row)
    return rows


def features(sample, k, g, context):
    cached = sample.setdefault("matrices", {})
    if context not in cached:
        cached[context] = model.inputs(k, sample["candidates"], context=context, g=g)
    return cached[context]


def matrices(rows, k, novel, context, precise):
    xs, ys, ws = [], [], []
    for r in rows:
        sample = r["data"].get(k)
        if not sample or not sample["candidates"]:
            continue
        opts = sample["candidates"]
        missed = set(sample["missed"])
        ix, y = [], []
        for j, (matches, known, item) in enumerate(
            zip(sample["matches"], sample["knownFalse"], opts, strict=True)
        ):
            if novel and item["occupied"]:
                continue
            target = bool(missed.intersection(matches)) if novel else bool(matches)
            if target and precise and sample["endpoint"][j] < 0.82:
                # A half-overlapping candidate should not outrank the closest complete span.
                continue
            if target or known:
                ix.append(j)
                y.append(target)
        if not ix:
            continue
        xs.append(features(sample, k, r["g"], context)[ix])
        ys.extend(y)
        # Do not let a complicated footprint with hundreds of correlated proposals dominate.
        ws.extend([1 / max(1, len(ix) / 24) ** 0.5] * len(ix))
    return np.vstack(xs), np.asarray(ys), np.asarray(ws)


def hits(choices, missed):
    """Maximum one-to-one assignment among the few selected alternatives."""
    assigned = {}

    def assign(i, visited):
        for j in choices[i]:
            if j in missed and j not in visited:
                visited.add(j)
                if j not in assigned or assign(assigned[j], visited):
                    assigned[j] = i
                    return True
        return False

    return sum(assign(i, set()) for i in range(len(choices)))


def scored(rows, k, weights, context):
    blocks = []
    for r in rows:
        data = r["data"].get(k)
        if data and data["candidates"]:
            blocks.append((r, data, features(data, k, r["g"], context)))
    allscores = model.probabilities(np.vstack([x for _, _, x in blocks]), weights)
    score = np.full((len(blocks), 4), -2.0)
    found = np.zeros((len(blocks), 5), int)
    offset = 0
    for t, (r, data, x) in enumerate(blocks):
        s = allscores[offset : offset + len(x)]
        offset += len(x)
        order = model.ranked(k, data["candidates"], s, r["g"], limit=4)
        score[t, : len(order)] = s[order]
        missed = set(data["missed"])
        for n in range(1, len(order) + 1):
            found[t, n] = hits([data["matches"][i] for i in order[:n]], missed)
    upper = sum(
        hits(
            [m for m, o in zip(d["matches"], d["candidates"], strict=True) if not o["occupied"]],
            set(d["missed"]),
        )
        for _, d, _ in blocks
    )
    return score, found, upper


def operating(score, found, upper):
    row = np.arange(len(score))
    best = (-1, -1, -1, -1)
    rule = dict(minimum=1.01, limit=0, margin=0)
    result = dict(hits=0, extra=0, positiveRoofs=0, candidateCeiling=upper)
    for cutoff, cap, margin in product(np.linspace(0.12, 0.98, 44), (1, 2, 3), (0.0, 0.04, 0.10)):
        if margin and cap != 1:
            continue
        n = (score[:, :cap] >= cutoff).sum(axis=1)
        if margin:
            n = np.where(score[:, 0] - np.maximum(0, score[:, 1]) >= margin, n, 0)
        matches = found[row, n]
        tp = int(matches.sum())
        extra = int(n.sum() - tp)
        positives = int((matches > 0).sum())
        # An unmatched prediction also counts as an error on incompletely mapped roofs.
        # Require benefit on distinct development roofs; cap the price of a new false branch.
        if positives < 3 or tp <= 1.5 * extra:
            continue
        rank = (tp - 1.5 * extra, positives, -extra, cutoff)
        if rank > best:
            best = rank
            rule = dict(minimum=round(float(cutoff), 6), limit=cap, margin=margin)
            result = dict(hits=tp, extra=extra, positiveRoofs=positives, candidateCeiling=upper)
    return best, rule, result


def run():
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("The test drawings are frozen. Register a new experiment to train again.")
    sets = {s: load(s) for s in ("train", "validation")}
    roster = {s: sorted((r["city"], r["id"]) for r in rows) for s, rows in sets.items()}
    if any(len(ids) != len(set(ids)) for ids in roster.values()) or set(roster["train"]) & set(
        roster["validation"]
    ):
        raise ValueError("Development roofs overlap")
    stats, rules = {}, {}
    for k, p in model.FILES.items():
        best = None
        variants = [(True, False, False), (False, False, False)]
        if k != "apex":
            variants += list(product((True, False), (True,), (False, True)))
        for novel, context, precise in variants:
            x, y, w = matrices(sets["train"], k, novel, context, precise)
            if not y.any() or y.all():
                continue
            w = np.where(y, w * np.sqrt(w[~y].sum() / w[y].sum()), w)
            for size in (9, 21):
                with threadpool_limits(limits=1):
                    estimator = HistGradientBoostingClassifier(
                        max_leaf_nodes=size,
                        max_iter=100,
                        learning_rate=0.075,
                        l2_regularization=3,
                        min_samples_leaf=18,
                        early_stopping=False,
                        random_state=751,
                    )
                    estimator.fit(x, y, sample_weight=w)
                    weights = export(estimator)
                    if not np.allclose(
                        estimator.predict_proba(x[:80])[:, 1],
                        model.probabilities(x[:80], weights),
                        atol=1e-6,
                    ):
                        raise ValueError("Exported weights disagree with fitted model")
                score, found, upper = scored(sets["validation"], k, weights, context)
                key, cut, metrics = operating(score, found, upper)
                review = int(found[:, 1].sum())
                quality = (*key, review)
                if best is None or quality > best[0]:
                    best = (
                        quality,
                        weights,
                        {**cut, "context": context},
                        dict(
                            **metrics,
                            novelOnly=novel,
                            fullEndpointTargets=precise,
                            compareAlternatives=context,
                            leafNodes=size,
                            trainingCandidates=len(y),
                            trainingPositive=int(y.sum()),
                            reviewFirstHits=review,
                        ),
                    )
        if best is None:
            raise ValueError(f"No training examples for {k}")
        _, weights, rules[k], stats[k] = best
        np.savez_compressed(p, **weights)
        print(k, rules[k], stats[k], flush=True)
    atomic_json(
        OUT / "training.json",
        dict(
            roster=roster,
            method="Block-disjoint fitting and validation; maximum one-to-one matches against missed references; unmatched validation additions cost 1.5 misses.",
            validation=stats,
            rules=rules,
            collector=samples.digest(samples.__file__),
            trainer=samples.digest(__file__),
        ),
    )
    atomic_json(
        model.CORE_CARD,
        dict(
            version=model.VERSION,
            code=model.digest(model.__file__),
            generator=model.digest(model.geometry.__file__),
            parent=model.digest(model.parent.CARD),
            skeleton=model.digest(model.parent.trial.layouts.roof_structure.__file__),
            weights={k: model.digest(p) for k, p in model.FILES.items()},
            rules=rules,
            training=model.digest(OUT / "training.json"),
        ),
    )


if __name__ == "__main__":
    run()
