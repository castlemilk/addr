"""Reserve a second independent aerial panel to check review-layer consistency and full spans."""

import argparse
from functools import partial

from . import aerial_valley_roofs as first

source = first.source
OUT = first.OUT / "confirmation"
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
LATE = OUT / "confirmation-flight.json"
PRIOR = (*first.PRIOR, first.SHAPES)
roster = partial(source.roster, MANIFEST, SHAPES)
inputs = partial(source.inputs, manifest=MANIFEST, shapes=SHAPES)


def prepare(stage):
    if stage == "reserve":
        return source.reserve_set(
            MANIFEST, SHAPES, prior=PRIOR, tag="aerial-junction-continuity-v29.1/", per_group=16
        )
    card, rows = roster()
    seal = source.read(OUT / "drawing-seal.json")
    if card["excludedShapes"] != [source.digest(p) for p in PRIOR] or seal[
        "roster"
    ] != source.digest(MANIFEST):
        raise ValueError("Independent roof registration changed")
    return source.parent.old.src.last.verification.prepare(
        8, rows=list(rows.values()), register=LATE, reservation=MANIFEST
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reserve", "later"))
    prepare(parser.parse_args().stage)
