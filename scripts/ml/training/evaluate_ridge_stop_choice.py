"""Seal automatic drawings before scoring the skipped stops, original camera pixels and held-out roofs."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import ridge_gable_stop as wing
from .. import ridge_stop_choice as model
from . import evaluate_merged_crest as base
from . import stop_choice_roofs as data

old, OUT, WORK = data.old, data.OUT, data.WORK
NATIVE = ("fresh", "confirmation", "independent", "blind")
PRIOR = ("fresh", "replication", "extension")


def historical():
    sets, registered = base.sources(PRIOR)
    previous = {
        r["id"]: r for r in old.corpus.records(data.PARENT / "paired-confirmation/drawings.jsonl")
    }
    sources = base.parent_rows(PRIOR)
    trials = old.read(data.PARENT / "paired-confirmation/skipped-ends.json")["trials"]
    ids = {r["id"] for r in trials} | {
        q["id"] for q in old.read(data.PARENT / "regressions.json")["falseParallelRidges"]
    }
    ids.add(old.read(data.PARENT / "paired-confirmation/true-stop.json")["id"])
    jobs = []
    for group, rows in sets.items():
        for role, row in rows:
            uid = row["id"]
            if group not in PRIOR and group != "mooroolbark" and uid not in ids:
                continue
            stored = previous[uid]
            b = sources[uid]
            name = (
                "prior-902"
                if group in PRIOR
                else ("mooroolbark" if group == "mooroolbark" else "diagnostic")
            )
            jobs.append((name, role, row, dict(b, lines=stored["after"])))
    keys = {r["id"] for _, _, r, _ in jobs}
    return jobs, [r for r in registered if r["id"] in keys]


def corpus(panel):
    if panel == "history":
        return historical()
    rows = data.native_rows(panel)
    baselines = {b["id"]: b for b in old.corpus.records(WORK / (panel + "-baseline.jsonl"))}
    return [(panel, data.roofs.ROLE, data.roofs.clean(r), baselines[r["id"]]) for r in rows], rows


def drawing(job):
    group, role, row, b = job
    cv2.setNumThreads(1)
    im, shell, g = old.fit.field.photo_roof(role, row)
    if old.roofs.source.vectors.chip(role, row) != b["chip"] or b["g"] != g:
        raise ValueError("Mismatched inputs")
    out, moves, mapping = wing.refine(
        im, shell, g, b["upstream"], (b["lines"], b["edits"], b["mapping"])
    )
    return dict(
        id=row["id"],
        group=group,
        role=role,
        g=g,
        chip=b["chip"],
        before=b["lines"],
        after=out,
        moves=moves,
        locations=mapping,
    )


def seal(panel):
    directory = OUT / panel
    sha = model.parent.whole.sha
    return dict(
        parent=sha(data.PARENT / "manifest.json"),
        model=sha(OUT / "training.json"),
        selection=sha(OUT / "selection.json"),
        engine=sha(Path(model.__file__)),
        wingFeatures=sha(wing.OUT / "training.json"),
        wallFeatures=sha(wing.OUT / "wall.json"),
        wallCode=sha(Path(wing.wall.__file__)),
        fragmentFeatures=sha(wing.fragments.OUT / "fragments.json"),
        fragmentRule=sha(wing.fragments.OUT / "fragment-selection.json"),
        hipGate=sha(wing.OUT / "hip-junctions.json"),
        hipCode=sha(Path(wing.hips.__file__)),
        bearing=sha(wing.OUT / "bearing.json"),
        bearingEngine=sha(Path(wing.bearing.__file__)),
        ownerSource=sha(Path(wing.owner.__file__)),
        ownerWeights=sha(wing.OUT / "owner.json"),
        ownerCut=sha(wing.OUT / "owner-choice.json"),
        fragmentCode=sha(Path(wing.fragments.__file__)),
        wingSelection=sha(wing.OUT / "selection.json"),
        agreement=sha(wing.OUT / "agreement.json"),
        wingEngine=sha(Path(wing.__file__)),
        registration=sha(
            OUT
            / (
                panel + "-registration.json"
                if panel in ("independent", "blind")
                else "registration.json"
            )
        ),
        drawings=sha(directory / "drawings.jsonl"),
        baseline=sha(WORK / (panel + "-baseline.jsonl"))
        if panel in NATIVE
        else sha(data.PARENT / "paired-confirmation/drawings.jsonl"),
    )


def frozen(panel):
    if old.read(OUT / panel / "seal.json") != seal(panel):
        raise ValueError("Sealed drawings changed")
    model.heads()
    model.policy()
    wing.heads()
    wing.policy()
    wing.agreement_policy()
    wing.wall.weights()
    wing.fragments.weights()
    wing.fragments.threshold()
    wing.hips.threshold()
    wing.owner.weights()
    wing.owner.threshold()
    wing.bearing.rule()


def freeze(panel):
    jobs, _ = corpus(panel)
    taken = {r["id"] for k in ("train", "dev") for r in data.photos(k)}
    photos = {r["image"]["sha256"] for k in ("train", "dev") for r in data.photos(k)}
    if panel in NATIVE:
        previous = list(old.corpus.records(data.PARENT / "paired-confirmation/drawings.jsonl"))
        taken.update(r["id"] for r in previous)
        photos.update(r["chip"] for r in previous)
        for other in NATIVE:
            if other != panel:
                taken.update(r["id"] for r in data.native_rows(other))
                photos.update(r["image"]["sha256"] for r in data.native_rows(other))
    for _, _, r, b in jobs:
        if r["id"] in taken or b["chip"] in photos:
            raise ValueError("A building or photo crosses independent splits")
        taken.add(r["id"])
        photos.add(b["chip"])
    with ProcessPoolExecutor(6) as workers:
        drawings = list(workers.map(drawing, jobs, chunksize=3))
    directory = OUT / panel
    directory.mkdir(exist_ok=True)
    old.corpus.jsonl(directory / "drawings.jsonl", drawings)
    old.corpus.save(directory / "seal.json", seal(panel))
    print(
        panel,
        "sealed",
        len(drawings),
        "roofs",
        sum(len(d["moves"]) for d in drawings),
        "moved ends",
        flush=True,
    )


def endpoint_changes(d, marks):
    results = []
    before_lines, before = base.previous.test.ridge_matches(d["before"], marks, d["g"])
    after_lines, after = base.previous.test.ridge_matches(d["after"], marks, d["g"])
    for k in before.keys() & after.keys():
        for i in (0, 1):
            a, b = float(before[k][i]), float(after[k][i])
            if abs(b - a) < 0.08:
                continue
            results.append(
                dict(
                    id=d["id"],
                    group=d["group"],
                    mark=k,
                    end=i,
                    beforeSignedM=a,
                    afterSignedM=b,
                    newOver=a <= 0.50 < b,
                    worseOver=b > 0.50 and b > a + 0.25,
                    recovered=abs(a) > 0.50 >= abs(b),
                    beforeSlot=next(slot for slot, j in before_lines.items() if j == k),
                    afterSlot=next(slot for slot, j in after_lines.items() if j == k),
                )
            )
    return results


def moved_ends(d, marks):
    from .learn_merged_crest import reference

    ridges = [q for q in marks if q["kind"] == "ridge"]
    rows = []
    for move in d["moves"]:
        j = move["inputToParentSlot"]
        side = move["end"]
        g = d["g"]
        original = model.parent.geom.base.path(d["before"][j]) * g
        truth = reference(original, ridges, g)
        row = dict(
            id=d["id"],
            group=d["group"],
            slot=j,
            end=side,
            advanceM=move["advanceM"],
            onReferenceAxis=truth is not None,
        )
        if truth is not None:
            u = model.parent.unit(truth[side] - truth[1 - side])
            target = truth[side]
            revised = model.parent.geom.base.path(d["after"][j]) * g
            for arm, p in (("before", original), ("after", revised)):
                row[arm + "BeyondM"] = float((p[side] - target) @ u)
                row[arm + "ErrorM"] = float(np.linalg.norm(p[side] - target))
            row["newOver"] = row["beforeBeyondM"] <= 0.50 < row["afterBeyondM"]
        rows.append(row)
    return rows


def audit_cases(drawings, refs):
    oldpanel = old.read(data.PARENT / "paired-confirmation/skipped-ends.json")["trials"]
    rows = []
    for q in oldpanel:
        uid = q["id"]
        d = drawings[uid]
        slot = q["outputSlot"]
        side = q["end"]
        g = d["g"]
        p = np.array(q["targetPixels"])
        ref = model.parent.geom.base.path(refs[uid][1][q["mark"]])
        u = model.parent.unit(ref[q["markEnd"]] - ref[1 - q["markEnd"]])
        values = {}
        independent = {}
        for arm in ("before", "after"):
            a = model.parent.geom.base.path(d[arm][slot])[side]
            m, _ = base.previous.test.ridge_matches(d[arm], refs[uid][1], g)
            winning = next((i for i, mark in m.items() if mark == q["mark"]), None)
            winning_tip = (
                None
                if winning is None
                else base.previous.previous.audit.directed_tip(
                    model.parent.geom.base.path(d[arm][winning]), u
                )
            )
            independent[arm] = (
                None if winning_tip is None else float(np.linalg.norm(winning_tip - p) * g)
            )
            values[arm] = dict(
                point=a.tolist(),
                errorM=float(np.linalg.norm(a - p) * g),
                signedBeyondM=float((a - p) @ u * g),
            )
        if abs(values["before"]["errorM"] - q["afterM"]) > 0.001:
            raise ValueError("Known prior endpoint did not reproduce")
        rows.append(
            dict(
                id=uid,
                sourceSlot=q["sourceSlot"],
                outputSlot=slot,
                end=side,
                originalCategory=q["category"],
                kind=q["stop"],
                mark=q["mark"],
                markEnd=q["markEnd"],
                targetPixels=p.tolist(),
                independent=independent,
                **values,
            )
        )
    groups = {}
    for cat in ("skipped", "previously-correct", "no-candidate"):
        cases = [q for q in rows if q["originalCategory"] == cat]
        unique = {(q["id"], q["mark"], q["markEnd"]): q for q in cases}.values()
        groups[cat] = dict(
            cases=len(cases),
            unique=len(unique),
            withinHalfM={a: sum(q[a]["errorM"] <= 0.5 for q in cases) for a in ("before", "after")},
            distinctMatchedWithinHalfM={
                a: sum(
                    q["independent"][a] is not None and q["independent"][a] <= 0.5 for q in unique
                )
                for a in ("before", "after")
            },
            pastHalfM={
                a: sum(q[a]["signedBeyondM"] > 0.5 for q in cases) for a in ("before", "after")
            },
        )
    old.corpus.save(OUT / "recheck.json", dict(summary=groups, trials=rows))
    item = max(
        old.read(data.PARENT / "fresh-merged-ridges.json"),
        key=lambda r: -min(r["after"]["signedBeyondM"]),
    )
    uid = item["id"]
    d = drawings[uid]
    i = item["after"]["surveyMark"]
    ref = model.parent.geom.base.path(refs[uid][1][i])
    g = d["g"]
    direction = model.parent.unit(ref[1] - ref[0])
    slot = next(
        j for j, line in enumerate(d["before"]) if line["points"] == item["after"]["points"]
    )
    arms = {}
    for arm in ("before", "after"):
        curve = model.parent.geom.base.path(d[arm][slot])
        if (curve[1] - curve[0]) @ direction < 0:
            curve = curve[::-1]
        displacement = (curve - ref) * g
        arms[arm] = dict(
            points=curve.tolist(),
            signedBeyondM=[float(-displacement[0] @ direction), float(displacement[1] @ direction)],
            errorM=np.linalg.norm(displacement, axis=1).tolist(),
        )
    if abs(min(arms["before"]["signedBeyondM"]) + 1.10020108) > 0.001:
        raise ValueError("Wrong ridge for the merge recheck")
    first = old.read(data.PARENT / "paired-confirmation/true-stop.json")
    originalguard = drawings[first["id"]]
    p = old.read(data.PARENT / "regressions.json")
    preserved = {
        q["id"]: drawings[q["id"]]["after"][q["slot"]]["points"]
        == drawings[q["id"]]["before"][q["slot"]]["points"]
        for q in p["falseParallelRidges"]
    }
    local = drawings[p["greenville"]["id"]]
    sl = next(
        j for j, line in enumerate(local["before"]) if line["points"] == p["greenville"]["current"]
    )
    old.corpus.save(
        OUT / "short-ridge.json",
        dict(
            id=uid,
            source=item["original"],
            survey=ref.tolist(),
            scale=g,
            changes=[e for e in d["moves"] if e["inputToParentSlot"] == slot],
            priorStopPreserved=originalguard["after"][first["afterSlot"]]["points"]
            == first["automaticLine"]["points"],
            falseParallelGeometryPreserved=preserved,
            greenvillePreserved=local["after"][sl]["points"] == local["before"][sl]["points"],
            **arms,
        ),
    )
    print("skipped", groups["skipped"], "1.10 m ridge", arms, flush=True)


def score(panel):
    frozen(panel)
    jobs, registry = corpus(panel)
    if panel in NATIVE:
        base.check_pixels(registry)
    refs = base.previous.previous.survey_refs(registry)
    if panel == "history":
        refs.update(
            base.previous.roofs.parent.roofs.parent.judge.references(
                [(k, r) for _, k, r, _ in jobs if r["id"] not in refs]
            )
        )
    directory = OUT / panel
    draws = {r["id"]: r for r in old.corpus.records(directory / "drawings.jsonl")}
    with ProcessPoolExecutor(5) as workers:
        metrics = list(
            workers.map(base.adjudicate, [(r, refs[r["id"]]) for r in draws.values()], chunksize=3)
        )
    agg = defaultdict(lambda: defaultdict(Counter))
    counts = Counter()
    per = []
    end_deltas = []
    moves = []
    for group, uid, measures in metrics:
        d = draws[uid]
        counts[group] += 1
        for arm, x in measures.items():
            agg[group][arm].update(x)
            per.append(dict(id=uid, group=group, arm=arm, **x))
        if d["moves"]:
            end_deltas.extend(endpoint_changes(d, refs[uid][1]))
            moves.extend(moved_ends(d, refs[uid][1]))
    with (directory / "per-roof.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in per for k in r)))
        w.writeheader()
        w.writerows(per)
    old.corpus.save(
        directory / "scores.json",
        dict(
            counts=counts,
            metrics=agg,
            photosVerified=len(registry) if panel in NATIVE else None,
            upstreamFailures=old.read(OUT / (panel + "-upstream-failures.json"))
            if panel in NATIVE
            else {},
            endpointChanges=end_deltas,
            movedEnds=moves,
            newOvershoots=sum(r["newOver"] for r in end_deltas),
        ),
    )
    if panel == "history":
        audit_cases(draws, refs)
    print(
        panel,
        {
            k: {
                a: [
                    round(v[line], 3)
                    for line in (
                        "missed",
                        "confirmedFalse",
                        "coveredM",
                        "overshootCount",
                        "shortCount",
                    )
                ]
                for a, v in arms.items()
            }
            for k, arms in agg.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=("freeze", "score"))
    a.add_argument("panel", choices=("history", *NATIVE))
    args = a.parse_args()
    {"freeze": freeze, "score": score}[args.stage](args.panel)
