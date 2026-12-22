"""Reserve a second independent roof sample for testing adjustments to existing valleys."""

import argparse
from functools import partial

from . import valley_placement_roofs as first

source = first.source
OUT = first.OUT / "confirmation"
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
EARLY = OUT / "earlier-flight.json"
LATE = OUT / "confirmation-flight.json"
PRIOR = (*first.PRIOR, first.SHAPES)
roster = partial(source.roster, MANIFEST, SHAPES)
inputs = partial(source.inputs, manifest=MANIFEST, shapes=SHAPES)


def prepare(stage):
    if stage == "reserve":
        return source.reserve_set(
            MANIFEST, SHAPES, prior=PRIOR, tag="valley-tips-v28.1/", per_group=20
        )
    card, roofs = roster()
    if card["excludedShapes"] != [source.digest(p) for p in PRIOR]:
        raise ValueError("A previously evaluated panel has changed")
    surveys = source.parent.old.src.last
    rows = list(roofs.values())
    if stage == "earlier":
        return surveys.raw.prepare(
            3, roofs={r["id"]: r["bounds"] for r in rows}, register=EARLY, reservation=MANIFEST
        )
    if not (OUT / "drawing-seal.json").is_file():
        raise ValueError("Freeze the confirmation drawings before opening the later laser flight")
    return surveys.verification.prepare(4, rows=rows, register=LATE, reservation=MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["reserve", "earlier", "later"])
    prepare(parser.parse_args().stage)
