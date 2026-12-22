"""On frozen predictions, distinguish missed valley marks with and without a matching candidate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import evaluate_valleys as human
from .. import roof_aerial_valleys as model
from .. import scene_roof_network as scenes
from ..scene_training import atomic_json
from . import confirm_aerial_valleys as final

first = final.first
OUTPUT = final.OUT / "remaining-misses.json"


@cache
def scored_rows():
    result = final.read(final.RESULTS)
    if result["perRoof"] != final.digest(final.PER_ROOF):
        raise ValueError("Frozen measurements changed")
    return {(r["panel"], r["region"], r["id"]): r for r in final.saved(final.PER_ROOF)}


def audit(key, im, roof, g, truth):
    r = final.drawings()[key]
    scored = scored_rows()[key]["measurements"]["automatic"]["v29.1"]
    predicted = [
        (np.asarray(v["points"]) * g).tolist()
        for v in r["versions"]["v29.1"]["automatic"]["lines"]
        if v["kind"] == "valley"
    ]
    caught = {i for i, _ in human.line_match_pairs(truth, predicted)}
    if len(truth) - len(caught) != scored["missed"]:
        raise ValueError("Audited references differ from the scored misses")
    baseline = first.data.baseline(r["id"], r["region"], im, roof, g)
    props, _ = model.ev.pool(im, roof, g, baseline)
    out = []
    for i, ref in enumerate(truth):
        if i in caught:
            continue
        types = sorted(
            {p.kind for p in props if human.line_match_pairs([ref], [p.points.tolist()])}
        )
        out.append(dict(mark=i + 1, matchingCandidateTypes=types))
    return dict(panel=key[0], region=key[1], id=key[2], misses=out)


def regional(job):
    cv2.setNumThreads(1)
    city = first.data.region(job)
    rows = []
    for uid, im, roof, g, refs, _ in first.fit.old.cases(job):
        key = ("regional", city, uid)
        if (
            key in scored_rows()
            and scored_rows()[key]["measurements"]["automatic"]["v29.1"]["missed"]
        ):
            rows.append(audit(key, im, roof, g, (np.asarray(refs["valley"]) * g).tolist()))
    return rows


def surveys(uid):
    fresh = uid in final.panel.roster()[1]
    key = ("confirmation" if fresh else "new", "Christchurch", uid)
    if not scored_rows()[key]["measurements"]["automatic"]["v29.1"]["missed"]:
        return []
    ds = final.panel if fresh else first.panel
    ref = (final.confirmation_references() if fresh else first.confirmation_references())[uid]
    im, roof, g, refs, _ = first.survey_truth(final.drawings()[key], ref, ds)
    return [audit(key, im, roof, g, (np.asarray(refs) * g).tolist())]


def new_automatic_conflicts():
    conflicts = []
    for r in final.drawings().values():
        before, after = (r["versions"][v]["automatic"]["lines"] for v in final.VERSIONS)
        if before == after:
            continue
        old = {v["id"]: v for v in before}
        for a, b in combinations(after, 2):
            prior_a, prior_b = old.get(a["id"]), old.get(b["id"])
            if a == prior_a and b == prior_b:
                continue
            if not model.seams.conflict(np.asarray(a["points"]), [np.asarray(b["points"])], r["g"]):
                continue
            if (
                prior_a
                and prior_b
                and model.seams.conflict(
                    np.asarray(prior_a["points"]), [np.asarray(prior_b["points"])], r["g"]
                )
            ):
                continue
            conflicts.append(dict(roof=r["id"], lines=[a["id"], b["id"]]))
    return conflicts


def run(workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = [
            r for group in pool.map(regional, sorted(first.fit.old.jobs("test"))) for r in group
        ]
        rows.extend(
            r
            for group in pool.map(
                surveys, sorted(first.panel.roster()[1]) + sorted(final.panel.roster()[1])
            )
            for r in group
        )
    for _, scene, obj, marks, _, im in human.human_cases(Path("data")):
        frame, g = scenes.grid(scene)
        truth = [(np.c_[p, [1, 1]] @ frame * g).tolist() for kind, p in marks if kind == "valley"]
        rows.append(
            audit(
                ("human", "Mooroolbark", obj["id"]),
                im,
                Polygon(obj["ring"], obj.get("holes") or []),
                g,
                truth,
            )
        )
    totals = {}
    for name, local in (("Mooroolbark", True), ("All holdouts", False)):
        missed = [m for r in rows if (r["panel"] == "human") == local for m in r["misses"]]
        available = sum(bool(m["matchingCandidateTypes"]) for m in missed)
        if len(missed) != final.read(final.RESULTS)["groups"][name]["automatic"]["v29.1"]["missed"]:
            raise ValueError("Missing part of the held-out evaluation")
        totals[name] = dict(
            missed=len(missed), withCandidate=available, withoutCandidate=len(missed) - available
        )
    atomic_json(
        OUTPUT,
        dict(
            model=final.digest(final.model.REGISTRATION),
            results=final.digest(final.RESULTS),
            definition="Individual missed reference with any matching aerial candidate before selection",
            groups=totals,
            newAutomaticCrossingsOrDuplicates=new_automatic_conflicts(),
            roofs=rows,
        ),
    )
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    run(p.parse_args().workers)
