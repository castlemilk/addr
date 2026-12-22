"""Reserve a further unopened Christchurch panel for the symmetric drawing check."""

import argparse
from functools import partial

from . import seam_valley_roofs as earlier

source = earlier.source
OUT = earlier.OUT / "confirmation"
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
LATE = OUT / "confirmation-flight.json"
PRIOR = (*earlier.PRIOR, earlier.SHAPES)
roster = partial(source.roster, MANIFEST, SHAPES)
inputs = partial(source.inputs, manifest=MANIFEST, shapes=SHAPES)


def run(stage):
    if stage == "reserve":
        return source.reserve_set(
            MANIFEST, SHAPES, prior=PRIOR, tag="symmetric-valley-roofs-v30.1/", per_group=8
        )
    card, rows = roster()
    seal = source.read(OUT / "drawing-seal.json")
    if seal["roster"] != source.digest(MANIFEST) or card["excludedShapes"] != [
        source.digest(p) for p in PRIOR
    ]:
        raise ValueError("Changed independent drawing roster")
    return source.parent.old.src.last.verification.prepare(
        9, rows=list(rows.values()), register=LATE, reservation=MANIFEST
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("reserve", "later"))
    run(cli.parse_args().stage)
