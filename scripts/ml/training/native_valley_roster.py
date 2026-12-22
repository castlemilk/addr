"""Reserve a fourth survey area before fitting the native valley patch model."""

from pathlib import Path
from unittest.mock import patch

from . import aerial_valley_roster as earlier
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/native-valleys-v49-1")
WORK = Path(".run/native-valleys-v49-1")
KEY = "native-confirmation"
SHEET = earlier.base.roster.registry.registry.Sheet(
    "1166-34", tuple(f"{x}-{y}" for x in range(2590, 2593) for y in range(1194, 1197)), OUT, WORK
)


def context():
    return patch.dict(earlier.SHEETS, {KEY: SHEET})


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with context():
        if not (OUT / "footprints.json.gz").exists():
            with patch.dict(earlier.base.roster.registry.PANELS, {KEY: SHEET}):
                earlier.base.roster.registry.setup(KEY, "reserve")
    before = {r["id"] for r in saved(earlier.ROOT / "drawings.json.gz")}
    ids = [r["id"] for rows in saved(OUT / "footprints.json.gz").values() for r in rows]
    if not ids or len(ids) != len(set(ids)) or before.intersection(ids):
        raise ValueError("Repeated test building")
    print(len(ids), "new buildings reserved by footprint", flush=True)


if __name__ == "__main__":
    reserve()
