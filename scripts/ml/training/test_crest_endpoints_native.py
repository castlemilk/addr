"""Freeze the one-end model and grade the first review panel and independent native confirmation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import crest_tip as tip
from . import audit_natural_crest as audit
from . import crest_confirmation_photos as native
from . import evaluate_natural_crest as test
from .prepare_roof_crests import surveyed_crests

old, roofs, OUT = test.old, test.roofs, tip.OUT


def registered_photos(group):
    allowed = set(old.read(test.OUT / group / "eligible.json")["ids"])
    return [r for r in native.photos(group) if r["id"] in allowed]


def complete_inputs():
    extra = registered_photos("confirmation")
    return test.cohorts() | {"confirmation": [(roofs.ROLE, roofs.clean(r)) for r in extra]}, extra


def signature():
    return (
        {
            k: tip.whole.sha(OUT / k)
            for k in ("training.json", "tip.npz", "selection.json", "drawings.jsonl")
        }
        | {
            k: tip.whole.sha(test.OUT / k)
            for k in ("seal.json", "confirmation/photos.json", "confirmation/eligible.json")
        }
        | {
            "engine": tip.whole.sha(Path(tip.__file__)),
            "sourcePrior": tip.whole.sha(roofs.PARENT / "manifest.json"),
        }
    )


def frozen():
    test.frozen()
    if old.read(OUT / "seal.json") != signature():
        raise ValueError("The native confirmation changed")


def draw(job):
    group, role, row, b = job
    cv2.setNumThreads(1)
    im, shell, g = old.fit.field.photo_roof(role, row)
    if (
        b["id"] != row["id"]
        or old.roofs.source.vectors.chip(role, row) != b["chip"]
        or abs(g - b["g"]) > 1e-7
    ):
        raise ValueError("Native photo mismatch")
    after, edits, loc = tip.trace(im, shell, g, b["lines"])
    return dict(
        group=group,
        role=role,
        id=row["id"],
        chip=b["chip"],
        g=g,
        before=b["lines"],
        after=after,
        edits=edits,
        locations=loc,
    )


def freeze():
    sets, _ = complete_inputs()
    base = test.baseline()
    confirmed = {r["id"]: r for r in old.corpus.records(test.WORK / "confirmation-baseline.jsonl")}
    if base.keys() & confirmed.keys():
        raise ValueError("Confirmation reused earlier roof")
    base.update(confirmed)
    jobs = [(cohort, role, r, base[r["id"]]) for cohort, items in sets.items() for role, r in items]
    enroll = old.read(test.OUT / "enrollment.json")
    learned = {r["id"] for key in ("train", "dev") for r in enroll[key]}
    chips = {r["chip"] for key in ("train", "dev") for r in enroll[key]}
    if any(j[2]["id"] in learned or j[3]["chip"] in chips for j in jobs):
        raise ValueError("Fitting asset in evaluation")
    with ProcessPoolExecutor(6) as workers:
        pred = list(workers.map(draw, jobs, chunksize=2))
    old.corpus.jsonl(OUT / "drawings.jsonl", pred)
    old.corpus.save(OUT / "seal.json", signature())
    print("Sealed", len(pred), "native drawings", flush=True)


def survey_refs(registered):
    refs = {}
    for r in registered:
        mesh = np.asarray(native.source.survey(r["spatialGroup"])[r["id"]])
        folds = surveyed_crests(mesh)
        folds["valley"] = native.source.bank.aerial.surveyed_valleys(mesh)
        g = r["metresPerPixel"]
        org = np.asarray(r["pixelOrigin"])
        marks = [
            dict(kind=k, points=(np.asarray(p) * [1, -1] / g + org).round(6).tolist())
            for k in ("ridge", "hip", "valley")
            for p in folds[k]
        ]
        refs[r["id"]] = (roofs.ROLE, marks, True)
    return refs


def score():
    frozen()
    sets, registered = complete_inputs()
    test.evaluate(OUT, sets, survey_refs(registered), frozen)
    audit.audit(OUT, frozen, tip.options)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    a = p.parse_args()
    {"freeze": freeze, "score": score}[a.stage]()
