"""Independently confirm a two-end, finite-fragment model on a further unaltered photo batch."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .. import crest_fragment_merge as model
from . import evaluate_merged_crest as prior

data, old, OUT = prior.data, prior.old, model.OUT
SPLITS = (*prior.FRESH, "extension")


def draw(job):
    group, role, row, b, first = job
    cv2.setNumThreads(1)
    if first is None:
        first = prior.draw((group, role, row, b))
    im, shell, g = old.fit.field.photo_roof(role, row)
    if g != first["g"] or first["chip"] != old.roofs.source.vectors.chip(role, row):
        raise ValueError("Native grid changed")
    lines = first["after"]
    frame = model.ends.Frame(im, shell, g)
    mapping = {int(k): v for k, v in b["mapping"].items()}
    protected = model.constraints(lines, b["edits"], mapping, g)
    after, joined, locations = model.apply(
        frame, lines, model.pairs(frame, lines), model.policy(), protected
    )
    touched = {i for q in joined for i in q["sourceSlots"]}
    checks = [
        dict(q, outputSlot=locations[q["outputSlot"]])
        for q in first["checks"]
        if q["outputSlot"] not in touched
    ] + joined
    return dict(
        first,
        after=after,
        checks=checks,
        joined=joined,
        parentLocations=locations,
        locations={i: locations[v] for i, v in mapping.items()},
    )


def signature():
    sha = model.ends.whole.sha
    return dict(
        previous=sha(data.OUT / "seal.json"),
        stage=sha(Path(model.__file__)),
        training=sha(OUT / "training.json"),
        selection=sha(OUT / "selection.json"),
        confirmationPhotos=sha(data.OUT / "extension-photos.json"),
        eligibility=sha(data.OUT / "extension-eligibility.json"),
        confirmationInputs=sha(data.WORK / "extension-parent.jsonl"),
        failures=sha(data.OUT / "extension-upstream-failures.json"),
        draws=sha(OUT / "drawings.jsonl"),
    )


def frozen():
    prior.frozen()
    if old.read(OUT / "seal.json") != signature():
        raise ValueError("Model or blind geometry changed")
    model.weights()
    model.policy()


def freeze():
    prior.frozen()
    sets, _ = prior.sources(SPLITS)
    before = prior.parent_rows(SPLITS)
    first = {d["id"]: d for d in old.corpus.records(data.OUT / "drawings.jsonl")}
    training = old.read(data.roofs.OUT / "enrollment.json")
    ids = {r["id"] for k in ("train", "dev") for r in training[k]}
    chips = {r["chip"] for k in ("train", "dev") for r in training[k]}
    jobs = []
    for group, rows in sets.items():
        for role, r in rows:
            uid = r["id"]
            b = before[uid]
            if uid in ids or b["chip"] in chips:
                raise ValueError("Repeated evaluation roof or chip")
            ids.add(uid)
            chips.add(b["chip"])
            jobs.append((group, role, r, b, first.get(uid)))
    with ProcessPoolExecutor(6) as workers:
        lines = list(workers.map(draw, jobs, chunksize=4))
    old.corpus.jsonl(OUT / "drawings.jsonl", lines)
    old.corpus.save(OUT / "seal.json", signature())
    print(
        "Sealed",
        len(lines),
        "roof drawings",
        sum(len(r["joined"]) for r in lines),
        "observed joins",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    if p.parse_args().stage == "freeze":
        freeze()
    else:
        prior.score(OUT, SPLITS, frozen)
