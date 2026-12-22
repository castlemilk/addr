"""Freeze inference independently of interior survey marks; score all roof lines and distinct ridge ends."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import ridge_continuation as model
from . import crest_continuation_roofs as data

prior = data.prior
old, OUT, WORK = data.old, data.OUT, data.WORK
sha = model.core.parent.whole.sha


def inputs(panel):
    if panel == "fresh":
        reg = data.rows()
        base = {v["id"]: v for v in old.corpus.records(WORK / "fresh-baseline.jsonl")}
        return [
            (panel, data.data.roofs.ROLE, data.data.roofs.clean(r), base[r["id"]], None)
            for r in reg
        ], reg
    jobs, reg = prior.corpus("history" if panel == "cases" else "blind")
    if panel == "cases":
        jobs = [
            x
            for x in jobs
            if x[0] != "prior-902"
            or x[2]["id"] == old.read(data.data.OUT / "short-ridge.json")["id"]
        ]
    selected = {j[2]["id"] for j in jobs}
    reg = [r for r in reg if r["id"] in selected]
    prev = {
        d["id"]: d["after"]
        for d in old.corpus.records(
            data.data.OUT / ("history" if panel == "cases" else "blind") / "drawings.jsonl"
        )
        if d["id"] in selected
    }
    return [(*job, prev[job[2]["id"]]) for job in jobs], reg


def draw(job):
    group, role, r, b, earlier = job
    cv2.setNumThreads(1)
    im, poly, g = old.fit.field.photo_roof(role, r)
    if g != b["g"] or old.roofs.source.vectors.chip(role, r) != b["chip"]:
        raise ValueError("Prior and photo mismatch")
    base = b["lines"], b["edits"], b["mapping"]
    if earlier is None:
        earlier = model.prior.refine(im, poly, g, b["upstream"], base)[0]
    lines, changes, _, slots = model.refine(im, poly, g, b["upstream"], base, earlier)
    return dict(
        id=r["id"],
        role=role,
        group=group,
        g=g,
        chip=b["chip"],
        before=earlier,
        after=lines,
        actions=changes,
        slots=slots,
    )


def signature(panel):
    return dict(
        weights=sha(OUT / "selection.json"),
        ownership=sha(OUT / "contained-selection.json"),
        support=sha(OUT / "support-selection.json"),
        detailCode={
            k: sha(Path(model.__file__).with_name(k + ".py"))
            for k in ("ridge_crest_ownership", "ridge_extension_support")
        },
        physicalWeights=sha(OUT / "joint-selection.json"),
        physicalCode=sha(Path(model.__file__).with_name("ridge_joint_crest.py")),
        model=sha(Path(model.__file__)),
        program=sha(Path(__file__)),
        prior=sha(data.data.PARENT.parent / "5c77eeb67e89a9b7/manifest.json"),
        photos=sha(OUT / "registration.json"),
        drawings=sha(OUT / panel / "drawings.jsonl"),
    )


def freeze(panel):
    jobs, reg = inputs(panel)
    used = {r["id"] for k in ("train", "dev") for r in data.data.photos(k)}
    chips = {r["image"]["sha256"] for k in ("train", "dev") for r in data.data.photos(k)}
    if panel == "fresh":
        for s in prior.NATIVE:
            seen = data.data.native_rows(s)
            used.update(r["id"] for r in seen)
            chips.update(r["image"]["sha256"] for r in seen)
        for d in old.corpus.records(data.data.OUT / "history/drawings.jsonl"):
            used.add(d["id"])
            chips.add(d["chip"])
    for _, _, r, b, _ in jobs:
        if r["id"] in used or b["chip"] in chips:
            raise ValueError("Repeated roof or original pixels")
        used.add(r["id"])
        chips.add(b["chip"])
    (OUT / panel).mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        draws = list(pool.map(draw, jobs, chunksize=3))
    old.corpus.jsonl(OUT / panel / "drawings.jsonl", draws)
    old.corpus.save(OUT / panel / "seal.json", signature(panel))
    print("Frozen", panel, len(draws), sum(len(d["actions"]) for d in draws), flush=True)


def case_table(draws, refs):
    flagged = [
        r
        for r in csv.DictReader((data.data.OUT / "18-skipped-ends.csv").open())
        if r["localWinnerWithinHalfM"] == "True" and float(r["afterM"]) > 0.5
    ]
    old_q = old.read(data.data.OUT / "recheck.json")["trials"]
    scores = []
    for f in flagged:
        d = draws[f["id"]]
        slot = int(f["line"])
        side = int(f["end"])
        q = next(v for v in old_q if (v["id"], v["outputSlot"], v["end"]) == (f["id"], slot, side))
        target = np.array(q["targetPixels"])
        u = prior.model.parent.unit(
            target
            - prior.model.parent.geom.base.path(refs[d["id"]][1][q["mark"]])[1 - q["markEnd"]]
        )
        row = dict(
            id=d["id"],
            slot=slot,
            end=side,
            mark=q["mark"],
            markEnd=q["markEnd"],
            actions=d["actions"],
        )
        match = {}
        for arm in ("before", "after"):
            routed = slot if arm == "before" else int(d["slots"][str(slot)])
            path = model.geom.base.path(d[arm][routed])
            tip = path[np.argmax(path @ u)]
            row[arm + "M"] = float(np.linalg.norm(tip - target) * d["g"])
            row[arm + "BeyondM"] = float((tip - target) @ u * d["g"])
            bound, _ = prior.base.previous.test.ridge_matches(d[arm], refs[d["id"]][1], d["g"])
            best = next((i for i, m in bound.items() if m == q["mark"]), None)
            match[arm] = None
            if best is not None:
                bp = model.geom.base.path(d[arm][best])
                t = bp[np.argmax(bp @ u)]
                match[arm] = float(np.linalg.norm(t - target) * d["g"])
        if abs(row["beforeM"] - float(f["afterM"])) > 0.002:
            raise ValueError("Flagged end has changed")
        row["oneToOne"] = match
        scores.append(row)
    old.corpus.save(OUT / "nine-endpoints.json", scores)


def score(panel):
    if old.read(OUT / panel / "seal.json") != signature(panel):
        raise ValueError("Drawing changed")
    jobs, reg = inputs(panel)
    if panel != "cases":
        prior.base.check_pixels(reg)
    refs = prior.base.previous.previous.survey_refs(reg)
    if panel == "cases":
        refs.update(
            prior.base.previous.roofs.parent.roofs.parent.judge.references(
                [(k, r) for _, k, r, _, _ in jobs if r["id"] not in refs]
            )
        )
    draws = {r["id"]: r for r in old.corpus.records(OUT / panel / "drawings.jsonl")}
    with ProcessPoolExecutor(5) as pool:
        result = list(
            pool.map(
                prior.base.adjudicate, [(d, refs[d["id"]]) for d in draws.values()], chunksize=3
            )
        )
    totals = defaultdict(lambda: defaultdict(Counter))
    counts = Counter()
    rows = []
    changes = []
    for group, uid, s in result:
        d = draws[uid]
        counts[group] += 1
        for arm, ms in s.items():
            totals[group][arm].update(ms)
            rows.append(dict(id=uid, group=group, arm=arm, **ms))
        if d["actions"]:
            changes.extend(prior.endpoint_changes(d, refs[uid][1]))
    with (OUT / panel / "per-roof.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    old.corpus.save(
        OUT / panel / "scores.json",
        dict(
            counts=counts,
            metrics=totals,
            pairedEndpointChanges=changes,
            newOvershoots=sum(c["newOver"] for c in changes),
            nativePhotosChecked=len(reg) if panel != "cases" else None,
        ),
    )
    if panel == "cases":
        case_table(draws, refs)
    print(
        panel,
        {
            k: {
                a: [
                    round(v[key], 2)
                    for key in (
                        "missed",
                        "confirmedFalse",
                        "coveredM",
                        "shortCount",
                        "overshootCount",
                    )
                    + (("unsupportedRidgeM",) if "unsupportedRidgeM" in v else ())
                ]
                for a, v in arms.items()
            }
            for k, arms in totals.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    p.add_argument("panel", choices=("cases", "audit", "fresh"))
    a = p.parse_args()
    {"freeze": freeze, "score": score}[a.stage](a.panel)
