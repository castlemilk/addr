"""Score classified fold axes and their distinct surveyed neighbours on the same roof."""

from collections import Counter

import numpy as np

from .. import roof_parallel_folds as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .evaluate_valley_network import valley_score
from .measure_line_continuity import metrics

FIELDS = (
    "drawn",
    "marked",
    "matched",
    "missed",
    "wrong",
    "unconfirmed",
    "markedM",
    "coveredM",
    "closePairs",
    "sameReference",
    "separateReferences",
    "ambiguousPairs",
)


def scored(refs, rows, roof, g, complete, classify, cache):
    out = {}
    for k in model.KINDS:
        result = metrics(refs, rows, k, g, complete, classify, cache)[0]
        vals = {key: result[key] for key in FIELDS}
        if k == "valley":
            tips = valley_score(refs, rows, roof, g, complete, classify, cache)
            vals.update({n: tips[n] for n in ("reachingCorrectEave", "referenceTips")})
        axes = [r["points"] for r in rows if r["kind"] == k]
        pairs = line_match_pairs(
            (np.asarray(refs[k]) * g).tolist(), (np.asarray(axes) * g).tolist()
        )
        out[k] = (vals, {i for i, _ in pairs})
    return out


def delta(a, b):
    change = Counter()
    for k in model.KINDS:
        old, ids = a[k]
        new, kept = b[k]
        change.update(
            dict(
                removed=old["drawn"] - new["drawn"],
                lost=len(ids - kept),
                confirmed=old["wrong"] - new["wrong"],
                unknown=old["unconfirmed"] - new["unconfirmed"],
                metres=old["coveredM"] - new["coveredM"],
                referencePairsLost=max(0, old["separateReferences"] - new["separateReferences"]),
                eavesLost=max(
                    0, old.get("reachingCorrectEave", 0) - new.get("reachingCorrectEave", 0)
                ),
            )
        )
    return change


def table_counts(rows):
    totals = {}
    for t in ("automatic", "review"):
        totals[t] = {}
        for k in model.KINDS:
            totals[t][k] = {}
            for side in ("before", "after"):
                count = Counter()
                for row in rows:
                    count.update(row[t][k][side])
                totals[t][k][side] = {n: round(v, 6) for n, v in count.items()}
    return totals
