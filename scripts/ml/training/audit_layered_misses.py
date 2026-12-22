"""Post-score diagnosis of the new gable route only. No oracle input to inference."""

import csv
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import evaluate_layered_pitches as study
from .evaluate_layered_pitches import OUT, digest, model, previous, read, write


def diagnostic(task):
    row, c = task
    q = c["after"]["score"]
    missing = [
        (i + 1, (np.asarray(a) * c["g"]))
        for i, a in enumerate(c["reference"])
        if i not in q["matchIndices"]
    ]
    b, photo, shape, g = study.prepare("reserved", row)
    ctx = model.observe(b, photo, shape, g)
    options = model.core.bank(ctx)
    card, tree = model.weights()
    label = (
        "outside gable route"
        if ctx is None
        else "no projecting wing"
        if not options
        else "no matching arm"
    )
    candidates = []
    best = None
    for wing, bank, x, y in options or []:
        raw = model.estimate(x, y, tree, "detail")
        ranked = {
            i for i, merit, _ in model.rank(ctx, wing, bank, x, y, tree, "detail") if merit >= 0.25
        }
        for i, v in enumerate(bank):
            _, top = model.snap(ctx, wing, v, g, b)
            _, ends = model.contact(ctx, wing, v)
            paths = [[top.tolist(), a.tolist()] for a in ends]
            candidates.append((paths, i in ranked))
            # Select a pair without looking at the reference, including when
            # the classifier likes a completely different side of this roof.
            if best is None or raw[i] > best["score"]:
                best = dict(
                    score=float(raw[i]),
                    points=(np.stack([ends[0], top, ends[1]]) / g).tolist(),
                    shortlisted=i in ranked,
                )
    fitted = []
    for info, h in model.hypotheses(b, ctx, shape, g, tree, "detail", options):
        key = model.route(info)
        lines = previous.judge.metric_lines(h["lines"][-3:-1], g)
        fitted.append((lines, bool(key and info["quality"] >= card["policy"][key])))
    output = []
    for i, mark in missing:

        def match(paths, mark=mark):
            return bool(previous.judge.line_match_pairs([mark.tolist()], paths))

        pool = [flag for lines, flag in candidates if match(lines)]
        fits = [flag for lines, flag in fitted if match(lines)]
        if any(fits):
            reason = "competing fit"
        elif fits:
            reason = "route or score"
        elif any(pool):
            reason = "face conflict"
        elif pool:
            reason = "image or ranking"
        else:
            reason = label
        output.append(
            dict(
                id=c["id"],
                region=c["region"],
                family=c["before"].get("family"),
                mark=i,
                metres=round(float(model.norm(mark[0] - mark[1])), 3),
                reason=reason,
                options=len(pool),
                shortlisted=sum(pool),
                fits=len(fits),
            )
        )
    return output, best


def review(cases, groups):
    if read(study.seal(True))["version"] != study.version():
        raise ValueError("Rescore sealed cases")
    jobs = {r["id"]: r for r in study.datasets(True)["reserved"]}
    tasks = [
        (jobs[c["id"]], c) for c in cases if c.get("reserved") and c["after"]["score"]["misses"]
    ]
    rows = []
    with ProcessPoolExecutor(3, initializer=study.study.initialise_runtime) as pool:
        for (_, c), (batch, best) in zip(
            tasks, pool.map(diagnostic, tasks, chunksize=3), strict=True
        ):
            rows.extend(batch)
            c["gaps"] = batch
            if any(z["options"] for z in batch):
                c["alternateLine"] = best
    if len(rows) != groups["reserved"]["after"]["misses"]:
        raise ValueError("Missing reference")
    stats = dict(
        roofs=len(tasks),
        misses=len(rows),
        stage=Counter(r["reason"] for r in rows),
        family=Counter(r["family"] for r in rows),
    )
    write(OUT / "stages.json", stats)
    with (OUT / "misses.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(stats)


if __name__ == "__main__":
    base = read(OUT / "comparison.json")
    path = OUT / "cases.jsonl.gz"
    if digest(path) != base["casesSha256"] or base["fresh"] != digest(study.seal(True)):
        raise ValueError("Changed archive")
    with gzip.open(path) as f:
        review(list(map(json.loads, f)), base["groups"])
