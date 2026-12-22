"""Pin only inputs to the realignment model. Previous comparisons remain read-only."""

import hashlib
import json
from pathlib import Path

from . import audit_visible_eaves as parent
from . import confirm_visible_eaves as previous
from . import freeze_whole_eaves as source
from .collect_eave_shadow_join import archive, digest, read, save

OUT = Path("docs/roof-model-loops/eave-realignment")
WORK = Path(".run/roof-model-loop/eave-realignment")
SPLIT = OUT / "split.json"
SEED = 161512
BASE = "862bdd39fca6859e898ea6e1cd0bec2e2f28a2d5969394a52cf8acee5636665c"


def reserve():
    if digest(parent.DECISION) != BASE or previous.files() != read(previous.LOCK):
        raise ValueError("Parent drift")
    cases = read(archive.PRE / "splits.json")
    used = [set(), set(), set()]
    groups = {}
    for group, rows in cases.items():
        for k in range(3):
            ids = {r[k] for r in rows if r[k]}
            if ids & used[k]:
                raise ValueError((group, "overlap", k))
            used[k].update(ids)
        groups[group] = dict(
            n=len(rows),
            tiles=len({r[1] for r in rows if r[1]}),
            signature=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        )
    return dict(
        groups=groups,
        files={
            str(p): digest(p)
            for p in [
                Path(__file__),
                archive.PRE / "splits.json",
                parent.DECISION,
                previous.PRED,
                previous.LOCK,
                source.REG,
                source.LOCAL,
            ]
        },
    )


def check():
    if read(SPLIT) != reserve():
        raise ValueError("Changed partitions")


def data(group):
    rows = [r for _, r in archive.bank.roster(group)]
    ids = [[x["input"]["id"], x["input"]["tile"], x["input"]["image"]["sha256"]] for x in rows]
    if ids != read(archive.PRE / "splits.json")[group]:
        raise ValueError("Unbound partition")
    return rows


if __name__ == "__main__":
    save(SPLIT, reserve())
    print([(k, v["n"], v["tiles"]) for k, v in reserve()["groups"].items()])
