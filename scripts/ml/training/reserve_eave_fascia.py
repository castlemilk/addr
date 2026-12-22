"""Pin the previously disjoint cohorts and lock the protocol before fitting."""

from pathlib import Path

from . import audit_eave_shadow_join as guard
from .collect_eave_shadow_join import OUT as PARENT
from .collect_eave_shadow_join import WORK as PREVIOUS
from .collect_eave_shadow_join import digest, old, read, save

OUT = PARENT.parent / "eave-fascia"
WORK = PREVIOUS.parent / "eave-fascia"
SPLIT = OUT / "split.json"
REPLAY = ("additional", "holdout", "replica")
CHECK = ("cities", "audit", "confirmation", "steps", "returns")
DECISION = "422553f6b73cae8ccb54e3deb60c722bc24266f9d4321c1ad330ec6a55d793bf"
CHALLENGE = "ddaf32f272272e6e584963495752e1ef9989f4d172ac450eed0372ce2c70e444"


def verify():
    if (
        digest(guard.DECISION) != DECISION
        or digest(guard.extra.REPORT) != CHALLENGE
        or guard.check() != read(guard.DECISION)
    ):
        raise ValueError("Parent changed")
    parent = old.reserve()
    if parent != read(old.SPLIT) or set(parent["groups"]) != {
        "train",
        "calibration",
        "local",
        *REPLAY,
        *CHECK,
    }:
        raise ValueError("Changed cohort")
    return dict(
        files={
            str(p): digest(p)
            for p in (
                Path(__file__),
                old.SPLIT,
                guard.extra.OUTPUT,
                guard.DECISION,
                guard.extra.REPORT,
                guard.extra.LOCK,
                WORK / "packet.json",
            )
        },
        groups=parent["groups"],
        replay=list(REPLAY),
        paired=list(CHECK),
    )


def check():
    for p, expected in read(SPLIT)["files"].items():
        if digest(Path(p)) != expected:
            raise ValueError(p)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    save(SPLIT, verify())
    print(read(SPLIT)["groups"])
