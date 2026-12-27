"""Made-up inputs for addr's own property importers, and the importers run on them.

Used by 40-captures.mjs to 45-weather.mjs, inside the mock copy only. Every shape comes from scripts/mock/world.mjs.
    python -m scripts.mock.data.property captures|registers|ground|around|weather
"""

import gzip
import hashlib
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
if ROOT.name != "addr" or not (ROOT.parent / "MOCK-DATA.txt").is_file():
    raise SystemExit(
        "This only writes to the mock copy of addr. Run it with scripts/mock/cli.mjs seed."
    )
PLAN = json.loads((ROOT / "data/mock/property.json").read_text())
NOW = datetime.fromisoformat(PLAN["now"].replace("Z", "+00:00"))
CREDIT = "Mock source, made up"
CENTRE = (145.3125, -37.7904)
EAST, NORTH = 111320 * math.cos(math.radians(CENTRE[1])), 110990
HOMES, EXTRAS = PLAN["homes"], PLAN["extras"]


def at(x, y):
    return round(CENTRE[0] + x / EAST, 8), round(CENTRE[1] + y / NORTH, 8)


def metres(lon, lat):
    return (lon - CENTRE[0]) * EAST, (lat - CENTRE[1]) * NORTH


def box_ring(x, y, w, h):
    return [at(x, y), at(x + w, y), at(x + w, y + h), at(x, y + h), at(x, y)]


def polygon(points):
    return {"type": "Polygon", "coordinates": [[list(p) for p in points]]}


def dice(name):
    return np.random.default_rng(
        int(hashlib.sha256(("addr mock " + name).encode()).hexdigest()[:12], 16)
    )


def stamp(days=2):
    return (NOW - timedelta(days=days)).isoformat().replace("+00:00", "Z")


def text(value):
    return json.dumps(value, separators=(",", ":"))


def save(file, value):
    file = ROOT / file
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(value if isinstance(value, str) else text(value))
    return file


def packed(file, rows):
    file = ROOT / file
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(gzip.compress(rows.encode(), mtime=0))


def main():
    from scripts.mock.data import (
        property_around,
        property_captures,
        property_ground,
        property_registers,
        property_weather,
    )

    jobs = {
        "captures": property_captures.build,
        "registers": property_registers.build,
        "ground": property_ground.build,
        "around": property_around.build,
        "weather": property_weather.build,
    }
    for name in sys.argv[1:]:
        jobs[name]()


if __name__ == "__main__":
    main()
