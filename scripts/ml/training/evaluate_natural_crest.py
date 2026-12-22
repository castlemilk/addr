"""Pair new and previous drawings on the same unmodified photo, seal, then score."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import natural_crest as geom
from .. import natural_crest_model as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import natural_crest_roofs as roofs

old, OUT, WORK, parent = roofs.old, roofs.OUT, roofs.WORK, roofs.parent


def cohorts():
    recent, canopy, _, local = parent.inputs()
    fresh = [(roofs.ROLE, r) for r in roofs.photos("fresh")]
    return {"fresh": fresh, "previous-174": recent + canopy, "mooroolbark": local}


def baseline():
    base = {b["id"]: b for b in old.corpus.records(WORK / "fresh-baseline.jsonl")}
    for v in old.corpus.records(roofs.bound("drawings.jsonl")):
        if v["id"] in base:
            raise ValueError("Prior test example enrolled as fresh")
        base[v["id"]] = dict(id=v["id"], chip=v["chip"], g=v["g"], lines=v["after"])
    return base


def draw(job):
    group, role, row, b = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(role, row)
    if (
        row["id"] != b["id"]
        or abs(g - b["g"]) > 1e-7
        or old.roofs.source.vectors.chip(role, row) != b["chip"]
    ):
        raise ValueError("Photo or source drawing changed")
    lines, edits, locations = model.trace(im, roof, g, b["lines"])
    return dict(
        id=row["id"],
        role=role,
        group=group,
        g=g,
        chip=b["chip"],
        before=b["lines"],
        after=lines,
        edits=edits,
        locations=locations,
    )


def binding():
    return {
        k: model.sha(OUT / k)
        for k in (
            "enrollment.json",
            "axis.npz",
            "extent.npz",
            "training.json",
            "policy.json",
            "drawings.jsonl",
        )
    } | {
        "baseline": model.sha(roofs.PARENT / "manifest.json"),
        "generator": model.sha(Path(geom.__file__)),
        "selector": model.sha(Path(model.__file__)),
    }


def freeze():
    enrolled = old.read(OUT / "enrollment.json")
    base = baseline()
    sets = cohorts()
    jobs = [(group, k, r, base[r["id"]]) for group, items in sets.items() for k, r in items]
    evaluation = {j[2]["id"] for j in jobs}
    if len(evaluation) != len(jobs) or evaluation & {
        r["id"] for key in ("train", "dev") for r in enrolled[key]
    }:
        raise ValueError("Duplicate roof or test exposure")
    with ProcessPoolExecutor(6) as workers:
        rows = list(workers.map(draw, jobs, chunksize=2))
    old.corpus.jsonl(OUT / "drawings.jsonl", rows)
    old.corpus.save(OUT / "seal.json", binding())
    print("Sealed", len(rows), "unaltered roof drawings", flush=True)


def frozen():
    if old.read(OUT / "seal.json") != binding():
        raise ValueError("Drawings, weights or photos changed after seal")


def ridge_matches(lines, marks, g):
    ref = [
        (i, geom.base.path(r) * g)
        for i, r in enumerate(marks)
        if r["kind"] == "ridge" and len(r["points"]) == 2
    ]
    pred = [
        (i, geom.base.path(r) * g)
        for i, r in enumerate(lines)
        if r["kind"] == "ridge" and len(r["points"]) == 2
    ]
    pairs = line_match_pairs([v.tolist() for _, v in ref], [v.tolist() for _, v in pred])
    mapping = {}
    ends = {}
    for i, j in pairs:
        ix, r = ref[i]
        slot, p = pred[j]
        length, u = geom.base.axes(r[None])
        size = length[0]
        u = u[0]
        t = np.sort((p - r[0]) @ u)
        delta = np.array([-t[0], t[1] - size])
        mapping[slot] = ix
        ends[ix] = delta
    return mapping, ends


def end_metrics(before, after):
    shared = before.keys() & after.keys()
    res = {}
    for arm, arr in (("before", before), ("after", after)):
        delta = np.concatenate([arr[i] for i in shared]) if shared else np.empty(0)
        res[arm] = dict(
            pairedTips=len(delta),
            overshootCount=int((delta > 0.5).sum()),
            overshootM=float(np.maximum(0, delta).sum()),
            shortCount=int((delta < -0.5).sum()),
            shortM=float(np.maximum(0, -delta).sum()),
        )
    return res


def evaluate(directory=OUT, sets=None, extra_refs=None, readback=frozen):
    readback()
    sets = cohorts() if sets is None else sets
    extra_refs = {} if extra_refs is None else extra_refs
    inputs = [q for ls in sets.values() for q in ls]
    refs = (
        parent.roofs.parent.judge.references(
            [(k, r) for k, r in inputs if r["id"] not in extra_refs]
        )
        | extra_refs
    )
    by_id = {r["id"]: (k, r) for k, r in inputs}
    metrics = defaultdict(lambda: defaultdict(list))
    ridges = defaultdict(lambda: defaultdict(list))
    tips = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    per = []
    for d in old.corpus.records(directory / "drawings.jsonl"):
        group = d["group"]
        k, marks, complete = refs[d["id"]]
        g = d["g"]
        groups = [group]
        if k != d["role"]:
            raise ValueError("Reference role mismatch")
        if group in ("fresh", "confirmation", "junction-confirmation"):
            role, r = by_id[d["id"]]
            im, roof, _ = old.fit.field.photo_roof(role, r)
            frame = geom.Frame(im, roof, g)
            ridge_ends = [geom.base.path(v) for v in marks if v["kind"] == "ridge"]
            if (
                ridge_ends
                and geom.sample(frame.crown_distance, np.concatenate(ridge_ends)).min() <= 2.2
            ):
                groups.append(group + "-near-canopy")
        counts.update(groups)
        extent = {}
        for arm in ("before", "after"):
            typed, total = old.earlier.ends.moves.first.score(marks, complete, d[arm], g)
            _, extent[arm] = ridge_matches(d[arm], marks, g)
            for name in groups:
                metrics[name][arm].append(total)
                ridges[name][arm].append(typed["ridge"])
            per.append(
                dict(
                    id=d["id"],
                    group=group,
                    nearCanopy=len(groups) > 1,
                    arm=arm,
                    **total,
                )
            )
        ends = end_metrics(extent["before"], extent["after"])
        for name in groups:
            for arm, measured in ends.items():
                tips[name][arm].append(measured)

    def agg(m):
        return {
            key: {arm: parent.roofs.parent.accumulated(vals) for arm, vals in arms.items()}
            for key, arms in m.items()
        }

    all_scores = agg(metrics)
    prior = old.read(roofs.bound("scores.json"))["all"]
    reference174 = parent.roofs.parent.accumulated(
        [prior[k]["after"] for k in ("new-135", "new-canopy")]
    )
    checks = {"previous-174": reference174, "mooroolbark": prior["local-human"]["after"]}
    for key, ref in checks.items():
        for name, n in ref.items():
            if abs(all_scores[key]["before"][name] - n) > 0.011:
                raise ValueError(f"Prior scores did not replay for {key}/{name}")
    old.corpus.save(
        directory / "scores.json",
        dict(
            roofs=dict(counts), all=all_scores, ridges=agg(ridges), sameMatchedRidgeEnds=agg(tips)
        ),
    )
    with (directory / "per-roof.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per[0].keys())
        w.writeheader()
        w.writerows(per)
    print(all_scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    args = p.parse_args()
    {"freeze": freeze, "score": evaluate}[args.stage]()
