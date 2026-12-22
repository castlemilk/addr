"""Seal both models' drawings before measuring endpoint recovery and whole-roof accuracy."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import canopy_eave_cases as cases
from . import evaluate_vicmap_fold_recovery as detail
from . import evaluate_vicmap_junction_ends as judge
from . import learn_photographed_eave as learn
from . import resolve_photographed_eave as resolve
from .bench_roof_line_field import accumulated

old, OUT, WORK = cases.old, cases.OUT, cases.WORK


def render(job):
    k, r, previous = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(k, r)
    if previous["chip"] != old.roofs.source.vectors.chip(k, r) or abs(g - previous["g"]) > 1e-7:
        raise ValueError("Input frame changed")
    raw = previous["before"]
    lines, moves = resolve.draw(im, roof, g, raw)
    row = cases.paired.implications(k, r, dict(after=lines, edits=moves), cases.paired.policy())
    return dict(
        id=r["id"],
        role=k,
        g=g,
        chip=previous["chip"],
        before=previous["after"],
        after=row["after"],
        previousMoves=previous["edits"],
        edits=moves,
        exposedEnds=row["exposedEnds"],
    )


def predict(uid):
    r = next(r for r in old.corpus.records(old.fit.old.parent("corpus.jsonl")) if r["id"] == uid)
    previous = cases.paired.predict(uid)
    return render(("predict", r, previous))


def bindings():
    return {
        k: learn.sha(OUT / k)
        for k in (
            "weights.npz",
            "optical-weights.npz",
            "paired-weights.npz",
            "paired-policy.json",
            "training.json",
            "enrollment.json",
            "policy.json",
            "drawings.jsonl",
        )
    }


def freeze():
    archived = {
        r["id"]: r
        for r in old.corpus.records(cases.bound(cases.PARENT, "paired-end/drawings.jsonl"))
    }
    extra = old.corpus.records(WORK / "fresh-control.jsonl")
    group = cases.groups()
    if {q["row"]["id"] for q in extra} != {r["id"] for _, r in group["fresh"]}:
        raise ValueError("Fresh roof control mismatch")
    archived.update({r["row"]["id"]: r["row"] for r in extra})
    jobs = [
        (k, old.roofs.sources.survey_row(r), archived[r["id"]])
        for name in ("historical", "original", "fresh")
        for k, r in group[name]
    ]
    if len({r["id"] for _, r, _ in jobs}) != len(jobs) or len(jobs) != len(archived):
        raise ValueError("Unpaired roof")
    with ProcessPoolExecutor(7) as pool:
        result = list(pool.map(render, jobs, chunksize=3))
    old.corpus.jsonl(OUT / "drawings.jsonl", result)
    old.corpus.save(OUT / "seal.json", bindings())
    print(
        "Sealed",
        len(result),
        "drawings",
        sum(r["before"] != r["after"] for r in result),
        "records changed",
        flush=True,
    )


def frozen():
    if bindings() != old.read(OUT / "seal.json"):
        raise ValueError("Drawing, eligibility or weights changed after prediction")


def score():
    frozen()
    g = cases.groups()
    refs = judge.references([j for s in ("historical", "original", "fresh") for j in g[s]])
    per = []
    scores = defaultdict(lambda: defaultdict(list))
    ridge = defaultdict(lambda: defaultdict(list))
    focus = {}
    for r in old.corpus.records(OUT / "drawings.jsonl"):
        k, marks, complete = refs[r["id"]]
        if k != r["role"]:
            raise ValueError("Reference key mismatch")
        group = {
            "human": "local-human",
            "check": "local-AI",
            "added-check": "local-AI",
            "ch-canopy-fresh": "original-75",
            "ch-eave-fresh": "fresh",
        }.get(k, "historical-surveys")
        for arm in ("before", "after"):
            kinds, total = old.earlier.ends.moves.first.score(marks, complete, r[arm], r["g"])
            scores[group][arm].extend(
                [*kinds.values(), dict(markedNonfoldHits=total["markedNonfoldHits"])]
            )
            ridge[group][arm].append(kinds["ridge"])
            per.append(dict(id=r["id"], group=group, arm=arm, **total))
        if r["id"] == cases.FOCUS:
            previous = old.read(cases.bound(cases.PARENT, "paired-end/greenville.json"))
            slot = previous["slot"]
            marked = old.model.path(marks[0])
            if marks[0]["kind"] != "ridge" or not np.allclose(marked, previous["reference"]):
                raise ValueError("Reference ridge changed")
            u = marked[1] - marked[0]
            u /= np.linalg.norm(u)
            focus = dict(
                id=r["id"],
                chip=r["chip"],
                slot=slot,
                mark=marked.tolist(),
                g=r["g"],
                changes=[q for q in r["edits"] if q["slot"] == slot],
            )
            for arm in ("before", "after"):
                a = old.model.path(r[arm][slot])
                tip = a[np.argmax(a @ u)]
                focus[arm] = dict(
                    points=a.tolist(),
                    drawnM=np.linalg.norm(a[1] - a[0]) * r["g"],
                    covered=detail.annotated(marks, r[arm], r["g"])[0],
                    pastHumanM=float((tip - marked[1]) @ u * r["g"]),
                )
            focus["rearChangeM"] = float(
                (np.array(focus["after"]["points"])[1] - np.array(focus["before"]["points"])[1])
                @ u
                * r["g"]
            )
    result = {k: {a: accumulated(vals) for a, vals in arms.items()} for k, arms in scores.items()}
    prior = old.read(cases.bound(cases.PARENT, "paired-end/scores.json"))
    for now, then in (
        ("local-human", "human"),
        ("historical-surveys", "previous-surveys"),
        ("original-75", "fresh-survey"),
    ):
        if result[now]["before"] != prior[then]["after"]:
            raise ValueError("Previous scores do not replay")
    old.corpus.save(OUT / "scores.json", result)
    old.corpus.save(
        OUT / "ridge-scores.json",
        {k: {a: accumulated(v) for a, v in s.items()} for k, s in ridge.items()},
    )
    old.corpus.save(OUT / "greenville.json", focus)
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per[0])
        w.writeheader()
        w.writerows(per)
    for k, v in result.items():
        print(
            k,
            [(a, q["missed"], q["confirmedFalse"], q["coveredM"]) for a, q in v.items()],
            flush=True,
        )
    print("Greenville", focus, flush=True)


def stress(split):
    frozen()
    rows = learn.dataset(split)
    metrics, records = resolve.measure(rows)
    if split == "original":
        original = old.read(cases.bound(cases.PARENT, "stress.json"))["groups"]
        for k, prev in original.items():
            m = metrics[k]
            if (
                m["ends"] != prev["tips"]
                or m["previousMoves"] != prev.get("extended", 0)
                or m["beforeMisses"] != prev["tips"] - prev["withinHalfAfter"]
                or abs(m["beforeErrorM"] - prev["afterErrorM"]) > 0.00015
            ):
                raise ValueError("Original comparison did not replay: " + k)
        flagged = [q for q in records if q["group"] == "true-stop" and q["previousShift"] > 0]
        if len(flagged) != 2:
            raise ValueError("Did not reproduce the two false continuations")
        old.corpus.save(OUT / "two-real-stops.json", flagged)
    old.corpus.save(OUT / (split + "-stress.json"), dict(roofs=len(rows), groups=metrics))
    old.corpus.jsonl(OUT / (split + "-tips.jsonl"), records)
    print(split, "tips", metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["freeze", "score", "original", "fresh", "predict"])
    p.add_argument("id", nargs="?")
    a = p.parse_args()
    if a.mode == "predict":
        print(json.dumps(predict(a.id), allow_nan=False))
    elif a.mode in ("original", "fresh"):
        stress(a.mode)
    else:
        {"freeze": freeze, "score": score}[a.mode]()
