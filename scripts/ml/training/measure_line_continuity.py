"""One-to-one fold agreement, bidirectional length, endpoint shortfall and parallel-pair auditing."""

from itertools import combinations

import numpy as np

from .. import roof_line_continuity as model
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs

CLASSES = {"ridge": 1, "hip": 2, "valley": 3}


def ref_identity(xy, direction, refs):
    if not len(refs):
        return None
    gt = np.asarray(refs)
    length, unit, _ = model.v11.directions(gt)
    delta = xy[:, None, :] - gt[None, :, 0, :]
    along = np.einsum("nmk,mk->nm", delta, unit)
    dist = np.linalg.norm(delta - np.clip(along, 0, length)[:, :, None] * unit, axis=2)
    err = np.quantile(dist, 0.7, axis=0)
    err[abs(unit @ direction) < np.cos(np.deg2rad(10))] = np.inf
    order = np.argsort(err)
    if err[order[0]] > 0.75 or (len(err) > 1 and err[order[1]] - err[order[0]] < 0.23):
        return None
    return int(order[0])


def metrics(refs, rows, k, g, complete, classify, cache):
    pred = [r["points"] for r in rows if r["kind"] == k]
    key = (k, np.asarray(pred, dtype="f8").tobytes())
    if key in cache:
        return cache[key]
    gt = (np.asarray(refs[k]) * g).tolist()
    pp = (np.asarray(pred) * g).tolist()
    pairs = line_match_pairs(gt, pp)
    cov = coverage(gt, pp)
    h, pr = cov["human"], cov["proposed"]
    used = {j for _, j in pairs}
    extra = [p for j, p in enumerate(pred) if j not in used]
    if complete:
        wrong = len(extra)
    elif classify is not None:
        label = classify(extra)
        wrong = int(((label >= 0) & (label != CLASSES[k])).sum())
    else:
        different = sum((refs[j] for j in CLASSES if j != k), [])
        wrong = len(
            line_match_pairs((np.asarray(different) * g).tolist(), (np.asarray(extra) * g).tolist())
        )
    duplicates = {"closePairs": 0, "sameReference": 0, "separateReferences": 0, "ambiguousPairs": 0}
    for i, j in combinations(range(len(pp)), 2):
        a, b = np.array(pp[i]), np.array(pp[j])
        band = model.overlap(a, b, 1)
        if band is None:
            continue
        duplicates["closePairs"] += 1
        one = ref_identity(band[0], model.unit(a)[0], gt)
        two = ref_identity(band[1], model.unit(b)[0], gt)
        typ = (
            "ambiguousPairs"
            if one is None or two is None
            else "sameReference"
            if one == two
            else "separateReferences"
        )
        duplicates[typ] += 1
    ends = {}
    for i, j in pairs:
        target = np.array(gt[i])
        axis, length = model.unit(target)
        lo, hi = np.sort((np.array(pp[j]) - target[0]) @ axis)
        ends[i] = [max(0.0, lo) + max(0.0, length - hi), max(0.0, -lo) + max(0.0, hi - length)]
    result = dict(
        marked=len(gt),
        drawn=len(pp),
        matched=len(pairs),
        missed=len(gt) - len(pairs),
        unmatched=len(extra),
        wrong=wrong,
        unconfirmed=len(extra) - wrong,
        markedM=h["totalM"],
        coveredM=h["matchedM"],
        predictionM=pr["totalM"],
        supportedPredictionM=pr["matchedM"],
        **duplicates,
    )
    cache[key] = (result, ends)
    return result, ends


def compare(refs, before, after, g, complete, classify):
    tiers = {}
    cache = {}
    for tier, old, new in (
        ("automatic", before, after),
        ("review", before["reviewCrests"], after["reviewCrests"]),
    ):
        result = {}
        for k in CLASSES:
            a, e1 = metrics(refs, old["lines"], k, g, complete, classify, cache)
            b, e2 = metrics(refs, new["lines"], k, g, complete, classify, cache)
            common = set(e1) & set(e2)
            result[k] = dict(
                before=a,
                after=b,
                commonMarkedEnds=2 * len(common),
                shortBeforeM=sum(e1[i][0] for i in common),
                shortAfterM=sum(e2[i][0] for i in common),
                overBeforeM=sum(e1[i][1] for i in common),
                overAfterM=sum(e2[i][1] for i in common),
            )
        tiers[tier] = result
    return tiers


def totals(rows):
    out = {}
    for tier in ("automatic", "review"):
        table = {}
        for k in (*CLASSES, "all"):
            group = list(CLASSES) if k == "all" else [k]
            flat = [r[tier][name] for r in rows for name in group]
            sums = {
                state: {key: round(sum(r[state][key] for r in flat), 5) for key in flat[0][state]}
                for state in ("before", "after")
            }
            for key in (
                "commonMarkedEnds",
                "shortBeforeM",
                "shortAfterM",
                "overBeforeM",
                "overAfterM",
            ):
                sums[key] = round(sum(r[key] for r in flat), 5)
            table[k] = sums
        out[tier] = table
    return out
