"""Reserve an unused survey sheet by footprint before fitting or scoring connected roof layouts."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import native_valley_roster as previous
from .prepare_parallel_folds import saved

OUT = Path("docs/mooroolbark-residential/connected-pitches-v50")
WORK = Path(".run/roof-junction-graph-v50")
KEY = "connected-pitch-confirmation"
SHEET = previous.earlier.base.roster.registry.registry.Sheet(
    "1166-33", tuple(f"{x}-{y}" for x in range(2585, 2588) for y in range(1194, 1197)), OUT, WORK
)


@contextmanager
def area(panel):
    with previous.context(), patch.dict(previous.earlier.SHEETS, {KEY: SHEET}):
        with previous.earlier.area(panel) as key:
            yield key


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if not (OUT / "footprints.json.gz").exists():
        registry = previous.earlier.base.roster.registry
        with patch.dict(registry.PANELS, {KEY: SHEET}):
            registry.setup(KEY, "reserve")
    ids = [r["id"] for rows in saved(OUT / "footprints.json.gz").values() for r in rows]
    earlier = {r["id"] for r in saved(previous.OUT / "drawings.json.gz")}
    if not ids or len(ids) != len(set(ids)) or set(ids) & earlier:
        raise ValueError("Repeated or empty test buildings")
    print(len(ids), "new buildings reserved by footprint", flush=True)


if __name__ == "__main__":
    reserve()
