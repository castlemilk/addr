"""Reserve new Christchurch footprints before training and keep the confirmation survey sealed."""

import argparse
from functools import partial

from . import confirm_topology_roofs as preceding
from . import topology_roofs as source

OUT = source.OUT.parent / "valley-placement-v28"
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
EARLY = OUT / "earlier-flight.json"
LATE = OUT / "confirmation-flight.json"
PRIOR = (source.SHAPES, preceding.SHAPES)
roster = partial(source.roster, MANIFEST, SHAPES)
inputs = partial(source.inputs, manifest=MANIFEST, shapes=SHAPES)


def prepare(stage):
    if stage == "reserve":
        return source.reserve_set(
            MANIFEST, SHAPES, prior=PRIOR, tag="valley-placement-v28/", per_group=15
        )
    card, roofs = roster()
    if card["excludedShapes"] != [source.digest(p) for p in PRIOR]:
        raise ValueError("Earlier evaluation regions changed")
    surveys = source.parent.old.src.last
    rows = list(roofs.values())
    if stage == "earlier":
        return surveys.raw.prepare(
            10, roofs={r["id"]: r["bounds"] for r in rows}, register=EARLY, reservation=MANIFEST
        )
    if not (OUT / "drawing-seal.json").is_file():
        raise ValueError("Seal both model drawings before opening the confirmation flight")
    surveys.verification.prepare(12, rows=rows, register=LATE, reservation=MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["reserve", "earlier", "later"])
    prepare(parser.parse_args().stage)
