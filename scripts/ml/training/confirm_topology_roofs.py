"""Reserve another spatially separate panel for confirming crest continuity on hip-ended roofs."""

import argparse
from functools import partial

from . import topology_roofs as initial

OUT = initial.OUT / "confirmation"
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
EARLY = OUT / "earlier-flight.json"
LATE = OUT / "confirmation-flight.json"
roster = partial(initial.roster, MANIFEST, SHAPES)
inputs = partial(initial.inputs, manifest=MANIFEST, shapes=SHAPES)


def prepare(stage):
    if stage == "reserve":
        return initial.reserve_set(
            MANIFEST, SHAPES, prior=(initial.SHAPES,), tag="topology-v27-confirm/", per_group=12
        )
    data, roofs = roster()
    if data["excludedShapes"] != [initial.digest(initial.SHAPES)]:
        raise ValueError("The confirmation panel no longer excludes the first test regions")
    rows = list(roofs.values())
    sources = initial.parent.old.src.last
    if stage == "earlier":
        return sources.raw.prepare(
            10, roofs={r["id"]: r["bounds"] for r in rows}, register=EARLY, reservation=MANIFEST
        )
    if not (OUT / "drawing-seal.json").is_file():
        raise ValueError("Freeze all three drawings before accessing this confirmation flight")
    sources.verification.prepare(12, rows=rows, register=LATE, reservation=MANIFEST)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "earlier", "later"))
    prepare(p.parse_args().stage)
