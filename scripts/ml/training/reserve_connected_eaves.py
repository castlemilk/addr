"""Bind pre-existing disjoint image groups and the previous inference outputs."""

from pathlib import Path

from . import audit_eave_realign as audit
from . import reserve_eave_realign as previous
from . import square_eave_realign as parent
from .reserve_eave_realign import archive, data, digest, read, save

OUT = Path("docs/roof-model-loops/connected-eaves")
WORK = Path(".run/roof-model-loop/connected-eaves")
SPLIT = OUT / "split.json"
SEED = 161648
BASE = "0144ea857198aceeeb0a1844a03df6fc30f3af7a79f7197231918cddf02c0b86"
__all__ = [
    "OUT",
    "WORK",
    "SEED",
    "SPLIT",
    "read",
    "save",
    "archive",
    "data",
    "digest",
    "check",
    "parent",
    "previous",
]


def reserve():
    previous.check()
    if digest(audit.DECISION) != BASE or parent.signature() != read(parent.LOCK):
        raise ValueError("Invalid baseline")
    for f, h in read(audit.DECISION)["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    return dict(
        groups=read(previous.SPLIT)["groups"],
        files={
            str(f): digest(f)
            for f in [Path(__file__), previous.SPLIT, parent.LOCK, audit.DECISION]
        },
    )


def check():
    if reserve() != read(SPLIT):
        raise ValueError("Split drift")


if __name__ == "__main__":
    save(SPLIT, reserve())
