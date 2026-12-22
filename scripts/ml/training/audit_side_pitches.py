"""Post-score error analysis. A reference may have a candidate without a legal final drawing."""

import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon

from . import evaluate_side_pitches as study
from .evaluate_side_pitches import FRESH, OUT, judge, model, read


def rejected(case, row):
    """Return the actual candidate pool and final constraints, independent of the marks."""
    root = FRESH if case["batch"] == "unseen" else study.study.EXTENSION
    z = read(root / "base" / (row["id"] + ".json"))
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    g = row["metresPerPixel"]
    photo = study.study.image(row)
    strict = model.parent.joint.revise(z["graph"], photo, shape, g)
    ctx = model.observe(strict, photo, shape, g)
    if ctx is None:
        return "outside extension pass", [], []
    policy, w = model.weights()
    layout = model.meeting(strict, ctx, shape, g, w)
    cross = [] if layout is None else judge.metric_lines(model.previous(layout[0]), g)
    if case["before"]["family"] not in ("pitched", "mixed"):
        raise ValueError(row["id"])
    if model.parent.revise(strict, photo, shape, g) is not strict:
        return "prior junction kept", cross, []
    lines = model.core.notch_paths(ctx)
    if not len(lines):
        return "no eave proposal", cross, []
    scores = model.score(ctx, lines, w)
    options = model.candidates(strict, ctx, g, w)[1]
    items = []
    for path, p in zip(lines, scores, strict=True):
        selected = next((s for q, _, s in options if np.allclose(q, path)), None)
        if p < policy["policy"]["draw"]:
            stage = "below score"
        elif selected is None or selected < policy["policy"]["support"]:
            stage = "shortlist or image support"
        elif not model.base.planes.add_arm(strict, shape, g, path, p):
            stage = "geometry conflict"
        else:
            stage = "competing selection"
        items.append((path.tolist(), stage, float(p)))
    return "no matching eave proposal", cross, items


def audit(task):
    c, row = task
    label, layout, items = rejected(c, row)
    results = []
    for i, mark in enumerate(c["reference"]):
        if i in c["after"]["score"]["matchIndices"]:
            continue
        span = np.array(mark) * c["g"]
        matches = [(p, stage) for q, stage, p in items if judge.line_match_pairs([span], [q])]
        joint = bool(judge.line_match_pairs([span], layout))
        score, reason = max(matches, default=(None, "junction withheld" if joint else label))
        results.append(
            dict(
                batch=c["batch"],
                id=c["id"],
                mark=i + 1,
                metres=round(model.norm(span[0] - span[1]), 3),
                family=c["after"]["family"],
                reason=reason,
                eaveOptions=len(matches),
                best=score,
                sharedFit=joint,
            )
        )
    return results


def review(cases, groups):
    """Attach diagnostics only after all predictions and score totals are frozen."""
    roster = {
        r["id"]: r
        for rows in [study.jobs(True)["unseen"], study.jobs(False)["extension"]]
        for r in rows
    }
    jobs = [
        (c, roster[c["id"]]) for c in cases if c["id"] in roster and c["after"]["score"]["misses"]
    ]
    with ProcessPoolExecutor(4, initializer=study.study.initialise_runtime) as pool:
        rows = [r for result in pool.map(audit, jobs, chunksize=3) for r in result]
    for key in ["extension", "unseen"]:
        count = Counter(r["reason"] for r in rows if r["batch"] == key)
        if sum(count.values()) != groups[key]["after"]["misses"]:
            raise ValueError("Incomplete audit")
        print(key, count)
    with (OUT / "misses.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    affected = {c["id"]: c for c, _ in jobs}
    for r in rows:
        affected[r["id"]].setdefault("remaining", []).append(r)
