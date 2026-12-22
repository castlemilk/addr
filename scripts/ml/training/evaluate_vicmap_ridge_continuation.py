"""Compare frozen ridge drawings with complete surveys and the original Mooroolbark human edits."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import evaluate_vicmap_fold_recovery as detail
from . import evaluate_vicmap_junction_ends as judge
from . import learn_vicmap_ridge_continuation as trial
from .bench_roof_line_field import accumulated

FOCUS = "4fa078ff5ac6a8d4"


def stress_job(job):
    cv2.setNumThreads(1)
    r = job
    im, roof, g = trial.fit.field.photo_roof("ch-canopy-fresh", r)
    return trial.trials.stress(
        im, roof, g, r["internalLines"], r["id"], True, "independent-confirmation"
    )


def check(paired=False):
    if trial.bindings() != trial.read(trial.OUT / "seal.json"):
        raise ValueError("Held-out drawings, model or enrollment changed")
    folder = trial.OUT
    if paired:
        from . import finish_vicmap_canopy_ridge as finish

        folder = finish.OUT
        if finish.bindings() != trial.read(folder / "seal.json"):
            raise ValueError("Unsealed paired-end drawings")
    rows = trial.corpus.records(folder / "drawings.jsonl")
    g = trial.groups()
    reg = trial.read(trial.OUT / "enrollment.json")
    byid = {r["id"]: r["chip"] for k in ("historic", "fresh") for r in reg[k]}
    if {r["id"]: r["chip"] for r in rows} != byid or len(rows) != len(byid):
        raise ValueError("An enrolled source aerial changed")
    references = judge.references(g["historic"] + g["fresh"])
    prior = trial.read(trial.roofs.sources.bound(trial.PARENT, "pair-check/scores.json"))
    base_enroll = trial.read(trial.roofs.sources.bound(trial.PARENT, "enrollment.json"))
    first_ids = {r["id"] for r in base_enroll["historic"]}
    scores = defaultdict(lambda: defaultdict(list))
    per = []
    changes = []
    focus = {}
    for r in rows:
        k, marks, complete = references[r["id"]]
        if r["role"] != k:
            raise ValueError("Split mismatch")
        if k == "human":
            groups = ["human"]
        elif k in ("check", "added-check"):
            groups = ["local-AI"]
        elif k == "ch-canopy-fresh":
            groups = ["fresh-survey"]
        else:
            groups = [
                "previous-surveys",
                "previous-519" if r["id"] in first_ids else "previous-232",
            ]
        if r["edits"]:
            groups += ["changed-" + groups[0]]
        whole = {}
        for arm in ("before", "after"):
            bytype, total = trial.earlier.ends.moves.first.score(marks, complete, r[arm], r["g"])
            whole[arm] = total
            values = [*bytype.values(), dict(markedNonfoldHits=total["markedNonfoldHits"])]
            for group in groups:
                scores[group][arm].extend(values)
            per.append(dict(id=r["id"], arm=arm, role=k, **total))
        if r["edits"]:
            if len(r["before"]) != len(r["after"]):
                raise ValueError("A ridge extension changed line count")
            changes.append(
                dict(
                    id=r["id"],
                    role=k,
                    edits=r["edits"],
                    exposedEnds=r.get("exposedEnds", []),
                    before=whole["before"],
                    after=whole["after"],
                )
            )
        if r["id"] == FOCUS:
            mark = marks[0]
            if mark["kind"] != "ridge":
                raise ValueError("Unexpected focus reference")
            previous = next(
                z
                for z in trial.corpus.records(
                    trial.roofs.sources.bound(trial.PARENT, "pair-check/drawings.jsonl")
                )
                if z["id"] == FOCUS
            )
            ridge = next(
                e["after"]
                for e in previous["edits"]
                if e["action"] == "merge" and e["after"]["kind"] == "ridge"
            )
            slot = r["before"].index(ridge)
            t = np.asarray(mark["points"])
            node = np.argmax(t[:, 1])
            u = t[node] - t[1 - node]
            u = u / np.linalg.norm(u)
            focus = dict(
                id=r["id"],
                chip=r["chip"],
                g=r["g"],
                slot=slot,
                reference=t.tolist(),
                accepted=r["edits"],
                exposedEnds=r.get("exposedEnds", []),
            )
            for arm in ("before", "after"):
                line = trial.model.path(r[arm][slot])
                tip = line[np.argmax(line @ u)]
                measure = detail.annotated(marks, r[arm], r["g"])[0]
                focus[arm] = dict(
                    points=line.tolist(),
                    measured=measure,
                    drawnM=float(np.linalg.norm(line[1] - line[0]) * r["g"]),
                    treeTipAlongHumanM=float((tip - t[node]) @ u * r["g"]),
                    treeTipErrorToHumanM=float(np.linalg.norm(tip - t[node]) * r["g"]),
                )
    out = {k: {a: accumulated(values) for a, values in arms.items()} for k, arms in scores.items()}
    for k, old in (
        ("human", "human"),
        ("previous-519", "historic-survey"),
        ("previous-232", "new-survey"),
    ):
        if out[k]["before"] != prior[old]["revised"]:
            raise ValueError("Frozen controls no longer reproduce the earlier benchmark")
    if not paired:
        enrolled = {q["id"] for q in reg["fresh"]}
        surveys = [
            r
            for r in trial.corpus.records(trial.corpus.SURVEY / "test.jsonl")
            if r["id"] in enrolled
        ]
        if len(surveys) != len(enrolled):
            raise ValueError("Missing survey")
        with ProcessPoolExecutor(6) as pool:
            stress = [t for tips in pool.map(stress_job, surveys, chunksize=2) for t in tips]
        full = trial.grade_tips(stress, {"final": trial.policy()})["final"]
        trial.corpus.save(
            folder / "stress.json", dict(roofs=len(enrolled), independent=True, groups=full)
        )
    trial.corpus.save(folder / "scores.json", out)
    trial.corpus.save(folder / "changes.json", changes)
    trial.corpus.save(folder / "greenville.json", focus)
    with (folder / "per-roof.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=per[0])
        writer.writeheader()
        writer.writerows(per)
    print("Actual changes", Counter(q["role"] for q in changes), flush=True)
    for k in ("human", "previous-surveys", "fresh-survey"):
        print(
            k,
            [(a, q["missed"], q["confirmedFalse"], q["coveredM"]) for a, q in out[k].items()],
            flush=True,
        )
    print("Focus", focus["before"], focus["after"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", action="store_true")
    check(p.parse_args().paired)
