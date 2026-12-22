"""Register a second unused sheet before testing how to resolve competing eave valleys."""

from pathlib import Path
from unittest.mock import patch

from . import connected_pitch_roster as first
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/connected-pitches-v50-1")
WORK = Path(".run/roof-junction-graph-v50-1")
KEY = "outlet-confirmation"
SHEET = type(first.SHEET)(
    "1166-32", tuple(f"{x}-{y}" for x in range(2590, 2593) for y in range(1197, 1200)), OUT, WORK
)


def area(panel):
    return patch.dict(first.previous.earlier.SHEETS, {KEY: SHEET})


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    registry = first.previous.earlier.base.roster.registry
    if not (OUT / "footprints.json.gz").is_file():
        with patch.dict(registry.PANELS, {KEY: SHEET}):
            registry.setup(KEY, "reserve")
    ids = [r["id"] for rs in saved(OUT / "footprints.json.gz").values() for r in rs]
    old = {r["id"] for r in saved(first.OUT / "drawings.json.gz")}
    if not ids or len(ids) != len(set(ids)) or old.intersection(ids):
        raise ValueError("Fresh buildings overlap previous survey")
    print(len(ids), "new buildings reserved", flush=True)


if __name__ == "__main__":
    reserve()
