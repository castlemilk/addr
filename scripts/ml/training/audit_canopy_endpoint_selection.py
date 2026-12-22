"""After sealing the comparison, trace the remaining natural errors back to the incoming ridge."""

from collections import Counter

import numpy as np

from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..vicmap_ridge_continuation import sample
from . import evaluate_canopy_endpoint_selection as test


def audit():
    test.frozen()
    regular, crowns, _, _ = test.inputs()
    refs = test.roofs.parent.judge.references(regular + crowns)
    frames = {r["id"]: (k, r) for k, r in regular + crowns}
    scores = Counter()
    tips = []
    changes = []
    raw = {}
    for name in ("fresh-baseline.jsonl", "natural-canopy-baseline.jsonl"):
        raw.update({r["id"]: r["raw"] for r in test.old.corpus.records(test.WORK / name)})
    for row in test.old.corpus.records(test.OUT / "drawings.jsonl"):
        if row["id"] not in frames:
            continue
        uid = row["id"]
        k, r = frames[uid]
        im, roof, g = test.old.fit.field.photo_roof(k, r)
        f = test.learn.Wing(im, roof, g)
        marks = [m for m in refs[uid][1] if m["kind"] == "ridge" and len(m["points"]) == 2]
        lines = raw[uid]
        axes = set()
        for i, line in enumerate(lines):
            if line["kind"] != "ridge" or len(line["points"]) != 2:
                continue
            p = test.learn.path(line) * g
            for end in (0, 1):
                actual = test.old.trials.target_error(p, end, marks, g)
                if actual is None:
                    continue
                mark = min(
                    range(len(marks)),
                    key=lambda j: np.linalg.norm(
                        test.learn.path(marks[j]) * g - actual, axis=1
                    ).min(),
                )
                axes.add(mark)
                u = p[end] - p[1 - end]
                u /= np.linalg.norm(u)
                delta = actual - p[end]
                along = float(delta @ u)
                cross = abs(delta @ (u[::-1] * [-1, 1]))
                if along <= 0.50 or cross > 0.50:
                    continue
                ops = f.options(lines, i, end)
                available = any(
                    np.linalg.norm(np.asarray(q["tip"]) * g - actual) <= 0.50 for q in ops
                )
                near_tree = float(
                    sample(f.distance, (p[end] + np.linspace(0, along, 25)[:, None] * u) / g).min()
                )
                final = test.learn.path(row["after"][i])[end] * g
                tips.append(
                    dict(
                        id=uid,
                        slot=i,
                        end=end,
                        gapM=along,
                        nearTreeM=near_tree,
                        hasCorrectCandidate=available,
                        options=len(ops),
                        afterErrorM=float(np.linalg.norm(final - actual)),
                    )
                )
        scores["markedRidges"] += len(marks)
        scores["withAlignedInput"] += len(axes)
        scores["withoutAlignedInput"] += len(marks) - len(axes)
        truth = [(test.learn.path(m) * g).tolist() for m in marks]
        for slot, (a, b) in enumerate(zip(row["before"], row["after"], strict=True)):
            if a["points"] == b["points"]:
                continue
            match = {}
            for arm in ("before", "after"):
                ridges = [
                    (i, (test.learn.path(m) * g).tolist())
                    for i, m in enumerate(row[arm])
                    if m["kind"] == "ridge"
                ]
                pairs = line_match_pairs(truth, [q for _, q in ridges])
                match[arm] = next((t for t, j in pairs if ridges[j][0] == slot), None)
            extra = float(
                (
                    np.linalg.norm(np.diff(test.learn.path(b), axis=0))
                    - np.linalg.norm(np.diff(test.learn.path(a), axis=0))
                )
                * g
            )
            changes.append(dict(id=uid, slot=slot, addedM=extra, matched=match))
    scores.update(
        dict(
            shortAlignedTips=len(tips),
            nearTree=sum(r["nearTreeM"] <= 2.2 for r in tips),
            withCorrectCandidate=sum(r["hasCorrectCandidate"] for r in tips),
        )
    )
    test.old.corpus.save(
        test.OUT / "unaltered-endpoint-audit.json",
        dict(summary=dict(scores), shortTips=tips, geometryChanges=changes),
    )
    print(dict(scores), changes, flush=True)


if __name__ == "__main__":
    audit()
