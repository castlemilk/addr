"""Geographically held-out aerials reserved for testing complete roof graphs."""

import argparse
import os
from functools import partial

from ..scene_training import atomic_json
from . import automatic_roof_roster as prior

source = prior.source
OUT = prior.OUT.parent / "roof-faces-v32"
WORK = prior.WORK.parent / "roof-faces-v32"
FOLDER = WORK / "bern"
MANIFEST, SHAPES, LATE, BERN, SWISS_IDS = (
    OUT / name
    for name in (
        "christchurch.json",
        "footprints.json.gz",
        "verification-flight.json",
        "bern.json",
        "bern-roofs.json",
    )
)
TILES = ("2595-1200", "2596-1200", "2597-1201")
PRIOR = (*prior.PRIOR, prior.SHAPES)
roster = partial(source.roster, MANIFEST, SHAPES)
inputs = partial(source.inputs, manifest=MANIFEST, shapes=SHAPES)


def swiss():
    source_info = source.read(prior.swiss_prior.swiss.MANIFEST)
    previous = [
        prior.BERN,
        prior.swiss_prior.BERN,
        *prior.swiss_prior.swiss.MANIFEST.parent.glob("bern-2021*.json"),
    ]
    if any(set(source.read(file)["tiles"]) & set(TILES) for file in previous):
        raise ValueError("A source tile was already used")
    first, spec = next(iter(source_info["tiles"].items()))
    if not BERN.is_file():
        tiles = {
            t: {**prior.swiss_prior.swiss.asset(spec["url"].replace(first, t)), "split": "test"}
            for t in TILES
        }
        atomic_json(BERN, {**source_info, "tiles": tiles})
    FOLDER.mkdir(parents=True, exist_ok=True)
    common = prior.swiss_prior.swiss.DIRECTORY / "bern.citygml.zip"
    survey = prior.swiss_prior.swiss.survey
    survey.verify(common, source_info["buildings"])
    if not (FOLDER / common.name).exists():
        os.link(common, FOLDER / common.name)
    original = survey.MANIFEST
    try:
        survey.MANIFEST = BERN
        survey.sources(FOLDER, fetch=True)
        survey.ensure_partitions(FOLDER)
    finally:
        survey.MANIFEST = original
    result = {}
    for t, s in source.read(BERN)["tiles"].items():
        ids = [str(uid) for uid, *_ in prior.swiss_prior.registered_roofs(FOLDER, t, s)]
        result[t] = sorted(
            ids, key=lambda uid: prior.swiss_prior.training.old.stable(("roof-faces-v32", uid))
        )[:48]
    card = dict(source=source.digest(BERN), tiles=result)
    if SWISS_IDS.is_file() and source.read(SWISS_IDS) != card:
        raise ValueError("Swiss reservation changed")
    atomic_json(SWISS_IDS, card)
    print("Reserved Swiss roofs", {t: len(v) for t, v in result.items()}, flush=True)


def run(stage):
    if stage == "swiss":
        return swiss()
    if stage == "reserve":
        return source.reserve_set(
            MANIFEST, SHAPES, prior=PRIOR, tag="face-graph-v32/", per_group=5
        )
    seal = source.read(OUT / "drawing-seal.json")
    if seal["drawings"] != source.digest(OUT / "drawings.json.gz") or seal["nz"] != source.digest(
        MANIFEST
    ):
        raise ValueError("Freeze drawings before opening the laser flight")
    return source.parent.old.src.last.verification.prepare(
        10, rows=list(roster()[1].values()), register=LATE, reservation=MANIFEST
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("swiss", "reserve", "later"))
    run(p.parse_args().stage)
