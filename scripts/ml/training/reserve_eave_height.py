"""Disjoint building, photo and map sheets. All local records are evaluation-only."""

from pathlib import Path

from . import gate_eave_layers as gate
from . import holdout_eave_ownership as first
from . import replica_eave_ownership as other
from . import stable_eave_layers as prior
from .reserve_eave_layers import HOLD, PRE, PRIOR, bank, data, digest, maps, read, save
from .reserve_eave_layers import OUT as OLD
from .reserve_eave_layers import WORK as CACHE

OUT = OLD.parent / "eave-height"
WORK = CACHE.parent / "eave-height"
SPLIT = OUT / "split.json"
GROUPS = {"holdout": first, "replica": other}
__all__ = [
    "OUT",
    "WORK",
    "SPLIT",
    "OLD",
    "CACHE",
    "GROUPS",
    "PRE",
    "PRIOR",
    "bank",
    "data",
    "read",
    "save",
    "digest",
    "maps",
    "prior",
    "verify",
]


def verify():
    if digest(gate.judge.REPORT) != gate.PIN or prior.signature() != read(prior.LOCK):
        raise ValueError("Stale base")
    known = read(HOLD)["groups"]
    groups = {**known, **prior.roster()}
    for name, source in GROUPS.items():
        items = read(source.MANIFEST)
        if digest(source.CONTEXT) != items["context"]:
            raise ValueError("Neighbour data changed")
        groups[name] = items["cases"]
    for col in range(3):
        seen = set()
        for key, rows in groups.items():
            fields = {row[col] for row in rows if row[col] is not None}
            if seen & fields:
                raise ValueError(("Overlap", key, col))
            seen.update(fields)
    return dict(
        sources={
            str(p): digest(p)
            for p in [
                HOLD,
                prior.OUTPUT,
                prior.LOCK,
                OUT / "packet.json",
                PRE / "splits.json",
                Path(__file__),
                *(s.MANIFEST for s in GROUPS.values()),
            ]
        },
        counts={k: len(v) for k, v in groups.items()},
        parent=gate.PIN,
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    save(SPLIT, verify())
    print(read(SPLIT)["counts"])
