"""Replay the two preceding frozen selectors on the reserved population before scoring."""

from unittest.mock import patch

from . import reserve_surface_edges as alloc
from .reserve_surface_edges import NAME, OUT, bank, last, read, write

DEST = OUT / "previous"
BASE = DEST / ("baseline-" + NAME) / (NAME + ".json")
PRED = DEST / (NAME + ".json")


def pair(g):
    baseline, parts = (BASE, PRED) if g == NAME else (last.path(g), last.OUT / (g + ".json"))
    return baseline, parts


def freeze():
    if (OUT / "locked.json").exists() or PRED.exists():
        raise ValueError("Preserve baseline")
    last.verify()
    DEST.mkdir(parents=True, exist_ok=True)
    models = last.model.load()
    meta = read(last.OUT / "training.json")
    seen = {k: set(meta[k]) for k in ("ids", "photos", "tiles")}
    for g in last.GROUPS:
        batch = [row for job in bank.jobs(g) for row in bank.load(job)]
        for r in batch:
            if r["uid"] in seen["ids"] or r["sha"] in seen["photos"]:
                raise ValueError("Prior experiment overlaps training")
        seen["ids"].update(r["uid"] for r in batch)
        seen["photos"].update(r["sha"] for r in batch)
        seen["tiles"].update(job[1] for job in bank.jobs(g))
    with (
        patch.multiple(last, OUT=DEST, LOCK=DEST / "locked.json", TEST=(NAME,), trial=alloc),
        patch.object(bank, "jobs", alloc.jobs),
    ):
        last.baseline(NAME, models[0])
        last.draw(NAME, models, seen)
    write(
        DEST / "manifest.json",
        dict(
            checkpoint=last.digest(last.LOCK),
            baseline=last.digest(BASE),
            predictions=last.digest(PRED),
        ),
    )


if __name__ == "__main__":
    freeze()
