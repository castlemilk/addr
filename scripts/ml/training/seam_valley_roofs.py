"""Reserve new Swiss survey tiles and Christchurch photographs for an aerial-only valley test."""

import argparse
import os
from functools import partial

import numpy as np

from ..scene_training import atomic_json
from . import confirm_aerial_valley_roofs as preceding
from . import reserve_line_continuity as swiss
from . import train_aerial_valleys as training
from .heldout_valley_roofs import surveyed_valleys
from .train_valley_junctions import registered_roofs

source = preceding.source
OUT = preceding.OUT.parent.parent / "seam-valleys-v30"
WORK = training.data.WORK.parent / "seam-valleys-v30"
MANIFEST = OUT / "christchurch.json"
SHAPES = OUT / "footprints.json.gz"
LATE = OUT / "confirmation-flight.json"
BERN = OUT / "bern.json"
BERN_ROOFS = OUT / "bern-roofs.json"
TILES = ("2599-1200", "2600-1200", "2601-1200")
PRIOR = (*preceding.PRIOR, preceding.SHAPES)
roster = partial(source.roster, MANIFEST, SHAPES)
inputs = partial(source.inputs, manifest=MANIFEST, shapes=SHAPES)


def reserve_bern():
    folder = WORK / "swiss-1166-24"
    folder.mkdir(parents=True, exist_ok=True)
    template = source.read(swiss.MANIFEST.with_name("bern-2021-fold-consensus-confirmation.json"))
    for path in swiss.MANIFEST.parent.glob("bern-2021*.json"):
        if set(TILES) & source.read(path).get("tiles", {}).keys():
            raise ValueError("Bern confirmation includes an earlier tile")
    if not BERN.exists() or (
        not BERN_ROOFS.exists() and source.read(BERN)["buildings"] != template["buildings"]
    ):
        spec = next(iter(template["tiles"].values()))["url"]
        atomic_json(
            BERN,
            {
                **template,
                "tiles": {
                    t: {
                        **swiss.asset(spec.replace(next(iter(template["tiles"])), t)),
                        "split": "confirmation",
                    }
                    for t in TILES
                },
            },
        )
    previous = swiss.survey.MANIFEST
    try:
        swiss.survey.MANIFEST = BERN
        shared = WORK.parent / "fold-consensus-v17/swiss-sources/bern.citygml.zip"
        if shared.exists() and not (folder / shared.name).exists():
            swiss.survey.verify(shared, template["buildings"])
            os.link(shared, folder / shared.name)
        swiss.survey.sources(folder, fetch=True)
        swiss.survey.ensure_partitions(folder)
    finally:
        swiss.survey.MANIFEST = previous
    sets = {}
    for tile, spec in source.read(BERN)["tiles"].items():
        # Commit at most 72 eligible footprints per tile, using only hashed building IDs.
        ids = [str(uid) for uid, _, _, _, _, _ in registered_roofs(folder, tile, spec)]
        sets[tile] = sorted(
            ids, key=lambda uid: training.old.stable(("seam-valley-confirmation", uid))
        )[:72]
    if any(len(ids) != 72 for ids in sets.values()):
        raise ValueError("Each reserved Bern tile needs 72 complete roofs")
    result = dict(sources=source.digest(BERN), tiles=sets)
    if BERN_ROOFS.exists() and source.read(BERN_ROOFS) != result:
        raise ValueError("Bern roof selection changed")
    atomic_json(BERN_ROOFS, result)
    print("Bern", {t: len(v) for t, v in sets.items()}, flush=True)


def bern_cases(tile, *, labels=False):
    reg = source.read(BERN_ROOFS)
    if reg["sources"] != source.digest(BERN):
        raise ValueError("Bern source identity changed")
    if labels:
        seal_path = OUT / "drawing-seal.json"
        if not seal_path.exists():
            raise ValueError("Freeze unseen drawings before extracting their surveyed folds")
        seal = source.read(seal_path)
        if (
            seal["bern"] != reg["sources"]
            or seal["bernFootprints"] != source.digest(BERN_ROOFS)
            or seal["drawings"] != source.digest(OUT / "drawings.json.gz")
        ):
            raise ValueError("These survey faces do not belong to the frozen Bern drawings")
    allowed = set(reg["tiles"][tile])
    for uid, im, roof, g, shift, tri in registered_roofs(
        WORK / "swiss-1166-24", tile, source.read(BERN)["tiles"][tile]
    ):
        if str(uid) not in allowed:
            continue
        refs = []
        if labels:
            xy = np.array(surveyed_valleys(tri), float).reshape(-1, 2)
            xy[:, 1] = 1000 - xy[:, 1]
            refs = (xy / g - 0.5 + shift).reshape(-1, 2, 2).tolist()
        yield str(uid), im, roof, g, refs


def prepare(stage):
    if stage == "bern":
        return reserve_bern()
    if stage == "reserve":
        return source.reserve_set(
            MANIFEST, SHAPES, prior=PRIOR, tag="open-aerial-valleys-v30/", per_group=24
        )
    card, roofs = roster()
    seal = source.read(OUT / "drawing-seal.json")
    if card["excludedShapes"] != [source.digest(p) for p in PRIOR] or seal[
        "christchurch"
    ] != source.digest(MANIFEST):
        raise ValueError("New survey roster changed")
    return source.parent.old.src.last.verification.prepare(
        9, rows=list(roofs.values()), register=LATE, reservation=MANIFEST
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["reserve", "bern", "later"])
    prepare(p.parse_args().stage)
