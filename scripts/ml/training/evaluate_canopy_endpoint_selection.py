"""Freeze both drawings on untouched photographs, then compare them with the independent lines."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from ..predict_canopy_ridge import update_ridges
from . import canopy_endpoint_roofs as roofs
from . import check_canopy_wing as check
from . import select_canopy_endpoint as selector

learn = selector.learn
old, cases, OUT, WORK = roofs.old, roofs.cases, roofs.OUT, roofs.WORK


def render(job):
    role, r, prior = job
    cv2.setNumThreads(1)
    if prior is None:
        prior = roofs.baseline((role, r))
    if r["id"] != prior["id"] or prior["chip"] != old.roofs.source.vectors.chip(role, r):
        raise ValueError("Control roof or photograph differs")
    im, roof, g = old.fit.field.photo_roof(role, r)
    if abs(g - prior["g"]) > 1e-7:
        raise ValueError("Scale differs between controls")
    lines, moves = update_ridges(im, roof, g, prior["raw"])
    refreshed = cases.paired.implications(
        role, r, dict(after=lines, edits=moves), cases.paired.policy()
    )
    return dict(
        id=r["id"],
        chip=prior["chip"],
        role=role,
        g=g,
        before=prior["previous"],
        after=refreshed["after"],
        edits=moves,
    )


def predict(uid):
    pool = dict((r["id"], (k, r)) for k, r in roofs.fresh_inputs())
    if uid not in pool:
        pool.update({r["id"]: (k, r) for k, r in canopy_inputs()})
    if uid not in pool:
        row = next(
            r for r in old.corpus.records(old.fit.old.parent("corpus.jsonl")) if r["id"] == uid
        )
        pool[uid] = ("predict", old.roofs.sources.survey_row(row))
    role, row = pool[uid]
    if role == "predict":
        prev = cases.paired.predict(uid)
        baseline = dict(
            id=uid,
            chip=prev["chip"],
            g=prev["g"],
            raw=prev["before"],
            previous=roofs.parent.render((role, row, prev))["after"],
        )
    else:
        baseline = None
    return render((role, row, baseline))


def canopy_inputs():
    enrolled = {r["id"]: r for r in old.read(OUT / "canopy-roofs.json")}
    group = [
        ("ch-canopy-natural", old.roofs.sources.survey_row(r))
        for r in old.corpus.records(cases.corpus.SURVEY / "test.jsonl")
        if r["id"] in enrolled
    ]
    if len(group) != len(enrolled) or any(
        r["image"]["sha256"] != enrolled[r["id"]]["chip"] for _, r in group
    ):
        raise ValueError("Natural canopy photos changed")
    return group


def inputs():
    extra = {r["id"] for r in roofs.known("confirmation/enrollment.json")}
    sample = cases.groups()
    fresh = roofs.fresh_inputs()
    old120 = [(k, old.roofs.sources.survey_row(r)) for k, r in sample["fresh"]]
    old120.extend(
        ("ch-eave-confirm", old.roofs.sources.survey_row(r))
        for r in old.corpus.records(cases.corpus.SURVEY / "test.jsonl")
        if r["id"] in extra
    )
    local = [(k, old.roofs.sources.survey_row(r)) for k, r in sample["historical"] if k == "human"]
    return fresh, canopy_inputs(), old120, local


def binding():
    return {
        k: learn.prior.sha(OUT / k)
        for k in (
            "fresh-roofs.json",
            "canopy-roofs.json",
            "training.json",
            "selection.json",
            "continuation.npz",
            "landing.npz",
            "matched-pairs.npz",
            "whole-wing-photo.npz",
            "whole-wing-photo.json",
            "whole-wing-selection.json",
            "drawings.jsonl",
        )
    }


def freeze():
    fresh, crowns, old120, local = inputs()
    base = {r["id"]: r for r in old.corpus.records(WORK / "fresh-baseline.jsonl")}
    base.update({r["id"]: r for r in old.corpus.records(WORK / "natural-canopy-baseline.jsonl")})
    if set(base) != {r["id"] for _, r in fresh + crowns}:
        raise ValueError("Unpaired fresh predictions")
    ids = [r["id"] for _, r in fresh + crowns + old120 + local]
    if len(ids) != len(set(ids)) or set(ids) & set(old.read(OUT / "training.json")["roofs"]):
        raise ValueError("Roof appears in multiple splits")
    jobs = [(k, r, base.get(r["id"])) for k, r in fresh + crowns + old120 + local]
    with ProcessPoolExecutor(6) as workers:
        rows = list(workers.map(render, jobs, chunksize=2))
    old.corpus.jsonl(OUT / "drawings.jsonl", rows)
    old.corpus.save(OUT / "seal.json", binding())
    print("Sealed", len(rows), "unaltered predictions", flush=True)


def frozen():
    if old.read(OUT / "seal.json") != binding():
        raise ValueError("Predictions or weights changed after freezing")


def evaluate():
    frozen()
    sets = inputs()
    refs = roofs.parent.judge.references([r for s in sets for r in s])
    group = {
        r["id"]: k
        for k, s in zip(("new-135", "new-canopy", "previous-120", "local-human"), sets, strict=True)
        for _, r in s
    }
    metrics = defaultdict(lambda: defaultdict(list))
    ridges = defaultdict(lambda: defaultdict(list))
    per = []
    for row in old.corpus.records(OUT / "drawings.jsonl"):
        k, marks, complete = refs[row["id"]]
        if k != row["role"]:
            raise ValueError("Role mismatch")
        bucket = group[row["id"]]
        for arm in ("before", "after"):
            typed, total = old.earlier.ends.moves.first.score(marks, complete, row[arm], row["g"])
            metrics[bucket][arm].extend(
                [*typed.values(), dict(markedNonfoldHits=total["markedNonfoldHits"])]
            )
            ridges[bucket][arm].append(typed["ridge"])
            per.append(dict(id=row["id"], group=bucket, arm=arm, **total))

    def aggregate(m):
        return {
            k: {arm: roofs.parent.accumulated(v) for arm, v in arms.items()}
            for k, arms in m.items()
        }

    result = aggregate(metrics)
    earlier = roofs.known("scores.json")
    if result["local-human"]["before"] != earlier["local-human"]["after"]:
        raise ValueError("Local human baseline changed")
    earlier120 = roofs.parent.accumulated(
        [earlier["fresh"]["after"], roofs.known("confirmation/scores.json")["after"]]
    )
    for key, value in earlier120.items():
        if abs(result["previous-120"]["before"][key] - value) > 0.0002:
            raise ValueError("Previous fresh benchmark did not replay")
    old.corpus.save(OUT / "scores.json", dict(all=result, ridges=aggregate(ridges)))
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=per[0])
        writer.writeheader()
        writer.writerows(per)
    print(result, flush=True)


def trials(split):
    selector.policy()
    name = {
        "original": "original-tips.jsonl",
        "fresh": "fresh-tips.jsonl",
        "confirmation": "confirmation/tips.jsonl",
    }[split]
    previous = {
        (r["group"], r["case"]): r for r in old.corpus.records(cases.bound(roofs.PARENT, name))
    }
    rows = learn.data(split)
    photo_rows, images = check.photos.dataset(split)
    wide = {tuple(r[:3]): v for r, v in zip(photo_rows, check.photos.score(images), strict=True)}
    del images
    reg = selector.policy()
    data = []
    totals = defaultdict(Counter)
    for row in rows:
        for c in row["data"]:
            z = previous.pop((c["group"], c["key"]))
            if not np.allclose(c["target"], z["target"]) or not np.allclose(c["start"], z["start"]):
                raise ValueError("Controlled photograph or tip did not replay")
            ops = c["options"]
            parent = (
                dict(mode=z["evidence"]["mode"], tip=z["after"]) if z["afterShift"] > 0 else None
            )
            i = selector.incumbent_index(ops, parent)
            if parent is not None and i < 0:
                raise ValueError("Previous endpoint missing from competing set")
            j = -1
            if ops:
                xx = learn.features(ops)
                a, b = learn.scores(xx)
                a = selector.blend(a, learn.paired_scores(xx), reg["pairedWeight"])
                j = selector.select_index(ops, (a, b), i, reg)
                observed = np.asarray(
                    [wide.get((c["key"], c["group"], k), [0.0, 0.0]) for k in range(len(ops))]
                )
                j = check.decide(ops, a, b, i, j, observed, check.policy())
            now = ops[j] if j >= 0 else None
            prior_error = z["afterError"]
            after = now["error"] if now else c["startError"]
            # Count the same available mapped/photographic ends as the earlier experiment.
            originally_available = any(
                q["error"] <= 0.5 and q["mode"] in ("mapped", "photographed") for q in ops
            )
            d = totals[c["group"]]
            for k, v in dict(
                n=1,
                beforeMiss=prior_error > 0.5,
                afterMiss=after > 0.5,
                previousMoves=i >= 0,
                moves=j >= 0,
                fixed=prior_error > 0.5 and after <= 0.5,
                lost=prior_error <= 0.5 and after > 0.5,
                previousCovered=min(c["startError"], z["afterShift"]),
                covered=min(c["startError"], now["d"] if now else 0.0),
                missing=c["startError"],
                missedWithCandidate=prior_error > 0.5 and originally_available,
                fixedFromShortlist=prior_error > 0.5 and originally_available and after <= 0.5,
            ).items():
                d[k] += v
            data.append(
                dict(
                    id=row["id"],
                    case=c["key"],
                    group=c["group"],
                    target=c["target"],
                    start=c["start"],
                    before=z["after"],
                    after=now["tip"] if now else c["start"],
                    beforeError=prior_error,
                    afterError=after,
                    hadCandidate=originally_available,
                    previousMove=z["afterShift"],
                    move=now["d"] if now else 0.0,
                    landing=now["mode"] if now else "stay",
                    score=float(a[j]) if now else None,
                    wholeWingScore=float(observed[j][0]) if now else None,
                )
            )
    if previous:
        raise ValueError("Lost controlled cases")
    old.corpus.save(OUT / (split + "-controlled.json"), {k: dict(v) for k, v in totals.items()})
    old.corpus.jsonl(OUT / (split + "-endpoints.jsonl"), data)
    print(
        split,
        {k: (v["n"], v["beforeMiss"], v["afterMiss"], v["moves"]) for k, v in totals.items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("freeze", "score", "predict", "original", "fresh", "confirmation")
    )
    p.add_argument("id", nargs="?")
    arg = p.parse_args()
    if arg.stage == "predict":
        print(json.dumps(predict(arg.id), allow_nan=False))
    elif arg.stage in ("freeze", "score"):
        {"freeze": freeze, "score": evaluate}[arg.stage]()
    else:
        trials(arg.stage)
