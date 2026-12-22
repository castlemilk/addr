"""Register an independent Christchurch image-only panel before opening the verification flight."""

import argparse
from functools import partial

from . import confirm_valley_placement_roofs as earlier

source = earlier.source
OUT = earlier.first.OUT.parent / "aerial-valleys-v29"
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
LATE = OUT / "confirmation-flight.json"
PRIOR = (*earlier.PRIOR, earlier.SHAPES)
roster = partial(source.roster, MANIFEST, SHAPES)
inputs = partial(source.inputs, manifest=MANIFEST, shapes=SHAPES)


def reserve():
    return source.reserve_set(
        MANIFEST, SHAPES, prior=PRIOR, tag="aerial-valley-returns-v29/", per_group=18
    )


def later():
    card, roofs = roster()
    seal = source.read(OUT / "drawing-seal.json")
    if card["excludedShapes"] != [source.digest(p) for p in PRIOR] or seal[
        "roster"
    ] != source.digest(MANIFEST):
        raise ValueError("Confirmation footprints changed")
    return source.parent.old.src.last.verification.prepare(
        8, rows=list(roofs.values()), register=LATE, reservation=MANIFEST
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("reserve", "later"))
    (reserve if cli.parse_args().stage == "reserve" else later)()
