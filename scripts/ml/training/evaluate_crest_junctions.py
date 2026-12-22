"""Confirm the final junction-preserving model on a second batch of original, native-grid photos."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .. import crest_junction as junction
from . import test_crest_endpoints_native as previous

old, roofs, test, OUT = previous.old, previous.roofs, previous.test, junction.OUT
GROUP = "junction-confirmation"


def inputs():
    cohorts, first = previous.complete_inputs()
    second = previous.registered_photos(GROUP)
    return cohorts | {GROUP: [(roofs.ROLE, roofs.clean(r)) for r in second]}, first + second


def draw(job):
    group, role, row, baseline, earlier = job
    cv2.setNumThreads(1)
    im, shell, g = old.fit.field.photo_roof(role, row)
    if (
        baseline["id"] != row["id"]
        or baseline["g"] != g
        or baseline["chip"] != old.roofs.source.vectors.chip(role, row)
    ):
        raise ValueError("Roof photograph mismatch")
    if earlier is not None:
        if earlier["before"] != baseline["lines"]:
            raise ValueError("Baseline changed")
        pred = (
            earlier["after"],
            earlier["edits"],
            {int(k): v for k, v in earlier["locations"].items()},
        )
        after, edits, loc = junction.protect(
            test.geom.Frame(im, shell, g), baseline["lines"], g, pred, junction.policy()
        )
    else:
        after, edits, loc = junction.trace(im, shell, g, baseline["lines"])
    return dict(
        id=row["id"],
        group=group,
        role=role,
        g=g,
        chip=baseline["chip"],
        before=baseline["lines"],
        after=after,
        edits=edits,
        locations=loc,
    )


def binding():
    sha = test.model.sha
    return dict(
        policy=sha(OUT / "junctions.json"),
        priorSelection=sha(previous.OUT / "seal.json"),
        program=sha(Path(junction.__file__)),
        photos=sha(test.OUT / GROUP / "photos.json"),
        eligible=sha(test.OUT / GROUP / "eligible.json"),
        drawings=sha(OUT / "drawings.jsonl"),
    )


def frozen():
    previous.frozen()
    if old.read(OUT / "seal.json") != binding():
        raise ValueError("Final native model or predictions changed")


def freeze():
    previous.frozen()
    cohorts, _ = inputs()
    base = test.baseline()
    first = {r["id"]: r for r in old.corpus.records(previous.OUT / "drawings.jsonl")}
    for group in ("confirmation", GROUP):
        additions = {
            r["id"]: r for r in old.corpus.records(test.WORK / (group + "-baseline.jsonl"))
        }
        if base.keys() & additions.keys():
            raise ValueError("Reused confirmation roof")
        base.update(additions)
    jobs = [
        (group, k, r, base[r["id"]], first.get(r["id"]))
        for group, items in cohorts.items()
        for k, r in items
    ]
    reg = old.read(test.OUT / "enrollment.json")
    seen = {r["id"] for k in ("train", "dev") for r in reg[k]}
    chips = {r["chip"] for k in ("train", "dev") for r in reg[k]}
    for _, _, r, b, _ in jobs:
        if r["id"] in seen or b["chip"] in chips:
            raise ValueError("Roof or image leakage")
        seen.add(r["id"])
        chips.add(b["chip"])
    with ProcessPoolExecutor(6) as pool:
        drawings = list(pool.map(draw, jobs, chunksize=3))
    old.corpus.jsonl(OUT / "drawings.jsonl", drawings)
    old.corpus.save(OUT / "seal.json", binding())
    print("Sealed final draws", len(jobs), flush=True)


def score():
    frozen()
    sets, registered = inputs()
    test.evaluate(OUT, sets, previous.survey_refs(registered), frozen)
    previous.audit.audit(OUT, frozen, previous.tip.options)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    a = p.parse_args()
    {"freeze": freeze, "score": score}[a.stage]()
