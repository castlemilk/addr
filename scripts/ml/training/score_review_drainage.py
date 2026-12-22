"""Freeze the review-only step policy and verify its actual drawings, including fallbacks."""

import argparse
from pathlib import Path

from .. import review_drainage_steps as release
from .. import roof_drainage_seams as model
from .. import roof_skeleton_events
from .audit_raised_valleys import REPORT, WORK
from .score_drainage_seams import FRESH, code, eave, inputs, refs, summary
from .score_stepped_roofs import drawn, shell, stats
from .small_eave_returns import digest, metric, read, write

CONFIRM = "winterthur"


def lock():
    plan = dict(
        **code(),
        version=release.VERSION,
        reviewEngine=digest(Path(release.__file__)),
        skeletonEvents=digest(Path(roof_skeleton_events.__file__)),
        decision="Use the frozen consolidation arm. Mark strong optical steps for review.",
        newTown=CONFIRM,
        tile="2696-1261",
        quotas=dict(valley=44, step=32, control=24),
    )
    target = REPORT / "review-model-freeze.json"
    if target.exists():
        assert read(target) == plan
    else:
        write(target, plan)
    return digest(target)


def freeze(split):
    version = lock()
    rows = inputs(split)
    folder = WORK / split
    checksums = read(REPORT / (split + "-baseline-seal.json"))
    if split == CONFIRM:
        previous = [r for s in ("fit", "calibrate", "replay84", *FRESH) for r in inputs(s)]
        assert {r["id"] for r in previous}.isdisjoint(r["id"] for r in rows)
        assert {r["tile"] for r in previous}.isdisjoint(r["tile"] for r in rows)
    prior_trials = (
        read(folder / "frozen.json") if split in ("calibrate", "replay84", *FRESH) else None
    )
    policy = model.registered()[1]["policy"]
    frozen = {}
    for row in rows:
        uid = row["id"]
        path = folder / "graphs" / (uid + ".json")
        assert digest(path) == checksums[uid]
        bound = read(path)
        graph = bound["graph"]
        scores = read(folder / "scores" / (uid + ".json"))
        final = release.resolve(graph, eave(bound), 2 * row["g"], scores, policy)
        fallback = final["drainageReview"]["status"] == "retained prior drawing"
        assert graph["roofFaces"] == final["roofFaces"] and graph["apexes"] == final["apexes"]
        before, after = drawn(graph), drawn(final)
        if prior_trials is not None:
            earlier = prior_trials[uid]
            assert (
                before == earlier["before"]
                and after == earlier["before" if fallback else "consolidation"]
            )
        frozen[uid] = dict(
            before=before, after=after, fallback=fallback, steps=final["raisedStepChecks"]
        )
        if split == "replay84":
            write(folder / "review-after" / (uid + ".json"), final)
    path = folder / "review-predictions.json"
    write(path, frozen)
    write(
        REPORT / (split + "-review-seal.json"),
        dict(model=version, predictions=digest(path), inputs=digest(folder / "inputs.json")),
    )


def grade(split):
    folder = WORK / split
    path = folder / "review-predictions.json"
    seal = read(REPORT / (split + "-review-seal.json"))
    assert seal == dict(
        model=lock(), predictions=digest(path), inputs=digest(folder / "inputs.json")
    )
    answers = refs(split)
    preds = read(path)
    rows = []
    for r in inputs(split):
        uid, g = r["id"], r["g"]
        out, answer = preds[uid], answers[uid]
        bound = read(folder / "graphs" / (uid + ".json"))
        rows.append(
            dict(
                id=uid,
                group=answer["group"],
                paired=r["pair"]["accepted"],
                eave=metric(shell(answer), shell(bound), g),
                fallback=out["fallback"],
                stepChecks=len(out["steps"]),
                **{m: stats(answer["valleys"], out[m], g) for m in ("before", "after")},
            )
        )
    total = {m: summary([r[m] for r in rows]) for m in ("before", "after")}
    total.update(
        roofs=len(rows),
        paired=sum(r["paired"] for r in rows),
        stepChecks=sum(r["stepChecks"] for r in rows),
        eaveMatches=sum(r["eave"]["hits"] for r in rows),
        eaveMarked=sum(r["eave"]["marked"] for r in rows),
        fallbacks=sum(r["fallback"] for r in rows),
    )
    write(REPORT / (split + "-review-scores.json"), rows)
    write(REPORT / (split + "-review-summary.json"), total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("lock", "freeze", "grade"))
    p.add_argument("split", nargs="?")
    args = p.parse_args()
    if args.action == "lock":
        lock()
    elif args.action == "freeze":
        freeze(args.split)
    else:
        grade(args.split)
