"""Seal an independent check for missing corners and intact counterexamples."""

from pathlib import Path

from . import judge_visible_eaves as first
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_eave_layers import files
from .reserve_visible_eaves import OUT, SPLIT, check

LOCK = OUT / "corners-split.json"


def roster():
    check()
    data = read(archive.HOLD)["groups"]
    replay = read(archive.GROUPS["holdout"].MANIFEST)["cases"]
    rows = data["audit"]
    for j in range(3):
        keys = {x[j] for x in rows if x[j]}
        if keys & {x[j] for k, v in data.items() if k != "audit" for x in v} or keys & {
            x[j] for x in replay
        }:
            raise ValueError("Split overlap")
    return dict(
        count=len(rows),
        tiles=len(set(x[1] for x in rows)),
        files={
            str(p): digest(p)
            for p in [
                Path(__file__),
                first.REPORT,
                first.frozen.LOCK,
                SPLIT,
                *files("audit"),
            ]
        },
    )


if __name__ == "__main__":
    save(LOCK, roster())
    print(roster()["count"], roster()["tiles"])
