"""Reserve untouched imagery before training the automatic valley and summit models."""

import argparse
import os
from functools import partial

import numpy as np

from ..scene_training import atomic_json
from . import confirm_seam_valley_roofs as previous
from . import seam_valley_roofs as swiss_prior
from .prepare_roof_crests import surveyed_crests

source = previous.source
OUT = swiss_prior.OUT.parent / "automatic-roof-v31"
WORK = swiss_prior.WORK.parent / "automatic-roof-v31"
SHAPES = OUT / "footprints.json.gz"
MANIFEST = OUT / "christchurch.json"
LATE = OUT / "verification-flight.json"
BERN = OUT / "bern.json"
SWISS_IDS = OUT / "bern-roofs.json"
FOLDER = WORK / "bern"
TILES = ("2602-1200", "2602-1201", "2602-1202")
PRIOR = (*previous.PRIOR, previous.SHAPES)
roster = partial(source.roster, MANIFEST, SHAPES)
inputs = partial(source.inputs, manifest=MANIFEST, shapes=SHAPES)


def swiss_data():
    prior = source.read(swiss_prior.BERN)
    for path in [swiss_prior.BERN, *swiss_prior.swiss.MANIFEST.parent.glob("bern-2021*.json")]:
        if set(source.read(path).get("tiles", {})).intersection(TILES):
            raise ValueError("A Swiss confirmation tile was already used")
    first, template = next(iter(prior["tiles"].items()))
    if not BERN.exists():
        tiles = {
            t: {
                **swiss_prior.swiss.asset(template["url"].replace(first, t)),
                "split": "confirmation",
            }
            for t in TILES
        }
        atomic_json(BERN, {**prior, "tiles": tiles})
    FOLDER.mkdir(parents=True, exist_ok=True)
    common = swiss_prior.WORK / "swiss-1166-24" / "bern.citygml.zip"
    if common.is_file() and not (FOLDER / common.name).exists():
        swiss_prior.swiss.survey.verify(common, prior["buildings"])
        os.link(common, FOLDER / common.name)
    survey = swiss_prior.swiss.survey
    original = survey.MANIFEST
    try:
        survey.MANIFEST = BERN
        survey.sources(FOLDER, fetch=True)
        survey.ensure_partitions(FOLDER)
    finally:
        survey.MANIFEST = original
    by_tile = {}
    for tile, spec in source.read(BERN)["tiles"].items():
        ids = [str(uid) for uid, *_ in swiss_prior.registered_roofs(FOLDER, tile, spec)]
        by_tile[tile] = sorted(
            ids, key=lambda uid: swiss_prior.training.old.stable(("automatic-valley-apex-v31", uid))
        )[:64]
    card = dict(sources=source.digest(BERN), tiles=by_tile)
    if SWISS_IDS.exists() and source.read(SWISS_IDS) != card:
        raise ValueError("Changed preselected Swiss buildings")
    atomic_json(SWISS_IDS, card)
    print(
        "Selected Swiss roofs by footprint ID", {t: len(v) for t, v in by_tile.items()}, flush=True
    )


def swiss_cases(tile, *, labels=False):
    roster = source.read(SWISS_IDS)
    if roster["sources"] != source.digest(BERN):
        raise ValueError("Swiss survey identity differs")
    if labels:
        seal = source.read(OUT / "drawing-seal.json")
        if seal["swissIds"] != source.digest(SWISS_IDS) or seal["drawings"] != source.digest(
            OUT / "drawings.json.gz"
        ):
            raise ValueError("Seal original drawings before extracting Swiss labels")
    for uid, im, roof, g, shift, tri in swiss_prior.registered_roofs(
        FOLDER, tile, source.read(BERN)["tiles"][tile]
    ):
        if str(uid) not in roster["tiles"][tile]:
            continue
        refs = None
        if labels:
            raw = {**surveyed_crests(tri), "valley": swiss_prior.surveyed_valleys(tri)}
            refs = {}
            for kind, val in raw.items():
                xy = np.array(val, float).reshape(-1, 2)
                xy[:, 1] = 1000 - xy[:, 1]
                pix = xy / g - 0.5 + shift
                refs[kind] = (pix if kind == "apex" else pix.reshape(-1, 2, 2)).tolist()
        yield str(uid), im, roof, g, refs


def prepare(stage):
    if stage == "swiss":
        return swiss_data()
    if stage == "reserve":
        return source.reserve_set(
            MANIFEST, SHAPES, prior=PRIOR, tag="automatic-drainage-crest-v31/", per_group=24
        )
    card, rows = roster()
    seal = source.read(OUT / "drawing-seal.json")
    if (
        seal["nz"] != source.digest(MANIFEST)
        or card["excludedShapes"] != [source.digest(p) for p in PRIOR]
        or seal["drawings"] != source.digest(OUT / "drawings.json.gz")
    ):
        raise ValueError("Changed reservation or unsealed confirmation drawings")
    return source.parent.old.src.last.verification.prepare(
        10, rows=list(rows.values()), register=LATE, reservation=MANIFEST
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("reserve", "swiss", "later"))
    prepare(cli.parse_args().stage)
