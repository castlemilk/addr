"""Score valley drawings in ground metres, including continuous full-length matches."""

import numpy as np
from shapely.geometry import LineString

from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs


def measure(truth, predicted):
    assigned = line_match_pairs(truth, predicted)
    lengths = coverage(truth, predicted)
    full, precise = [], []
    for i, j in assigned:
        a, b = np.asarray(truth[i]), np.asarray(predicted[j])
        x, y = LineString(a), LineString(b)
        ref_share = x.intersection(y.buffer(0.5, cap_style="flat")).length / x.length
        drawn_share = y.intersection(x.buffer(0.5, cap_style="flat")).length / y.length
        if min(ref_share, drawn_share) >= 0.9:
            full.append(i)
        if min(np.linalg.norm(a - p, axis=1).max() for p in (b, b[::-1])) <= 0.5:
            precise.append(i)
    obs, auto = lengths["human"], lengths["proposed"]
    return dict(
        matches=sorted(i for i, _ in assigned),
        whole=full,
        precise=precise,
        marked=len(truth),
        drawn=len(predicted),
        markedM=obs["totalM"],
        coveredM=obs["matchedM"],
        unsupportedM=round(auto["totalM"] - auto["matchedM"], 4),
    )


def delta(a, b):
    hits = len(b["matches"]) - len(a["matches"])
    return np.array(
        [
            hits,
            b["drawn"] - a["drawn"] - hits,
            len(b["whole"]) - len(a["whole"]),
            len(b["precise"]) - len(a["precise"]),
            b["coveredM"] - a["coveredM"],
            b["unsupportedM"] - a["unsupportedM"],
            len(set(a["matches"]) - set(b["matches"])),
        ]
    )


def supervise(delta_):
    hit, fp, whole, precise, covered, extra, lost = delta_
    better = (
        (hit > 0 or whole > 0 or precise > 0 or covered > 0.36)
        and not lost
        and fp <= 0
        and covered >= -0.12
        and extra < max(0.75, 0.7 * covered)
    )
    worse = (
        lost > 0
        or fp > 0
        or whole < 0
        or precise < 0
        or covered < -0.4
        or extra > max(0.7, 0.85 * covered + 0.2)
    )
    return int(better), int(worse)
