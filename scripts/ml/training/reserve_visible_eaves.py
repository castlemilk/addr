"""Pin the unchanged local evaluation and development rosters by roof, tile and image."""

import hashlib
import json
from pathlib import Path

from . import audit_whole_eaves as previous
from . import freeze_whole_eaves as parent
from . import stress_whole_eaves as noisy
from .collect_eave_shadow_join import archive, digest, read, save

OUT = Path("docs/roof-model-loops/visible-eaves")
WORK = Path(".run/roof-model-loop/visible-eaves")
SEED = 163915
DECISION = "2fe31c3ebe04ba1d5b0b56646ba1fefcb9121e7e5167b0fda62ca5d1ebdfa323"
SPLIT = OUT / "split.json"


def reserve():
    if digest(previous.DECISION) != DECISION:
        raise ValueError("Unexpected parent")
    groups = read(archive.HOLD)["groups"]
    seen = [set() for _ in range(3)]
    rows = {}
    for group in ("train", "calibration", "confirmation", "local"):
        selected = groups[group]
        for j in range(3):
            current = {r[j] for r in selected if r[j]}
            if current & seen[j]:
                raise ValueError((group, "Split collision", j))
            seen[j].update(current)
        rows[group] = dict(
            n=len(selected),
            tiles=len({t for _, t, _ in selected if t}),
            signature=hashlib.sha256(json.dumps(selected).encode()).hexdigest(),
        )
    old = read(archive.GROUPS["holdout"].MANIFEST)["cases"]
    for j in range(3):
        if {z[j] for z in old} & seen[j]:
            raise ValueError(("replay collision", j))
    return dict(
        groups=rows,
        files={
            str(p): digest(p)
            for p in [
                archive.HOLD,
                archive.GROUPS["holdout"].MANIFEST,
                previous.DECISION,
                parent.REG,
                parent.LOCAL,
                noisy.DATA,
                parent.LOCK,
                Path(__file__),
            ]
        },
    )


def check():
    if read(SPLIT) != reserve():
        raise ValueError("Input drift")


if __name__ == "__main__":
    save(SPLIT, reserve())
    print([(k, v["n"], v["tiles"]) for k, v in read(SPLIT)["groups"].items()])
