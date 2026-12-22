"""Reserve the independent confirmation sample after the first 400 roofs."""

from . import plane_intersection_sources as first
from .validate_valley_geographies import read

FRESH = first.WORK / "confirmation"
SALT = "addr-plane-confirm-2026-12"


def separate(rows):
    first.separate(rows)
    old = read(first.FRESH / "roster.json")
    if len(rows) != 4 * first.QUOTA:
        raise ValueError("Incomplete sample")
    for key in [lambda v: v["id"], lambda v: v["image"]["sha256"]]:
        ids = set(map(key, rows))
        if len(ids) != len(rows) or ids.intersection(map(key, old)):
            raise ValueError("Earlier sample")


if __name__ == "__main__":
    first.collect(FRESH, SALT, "confirmation.json", separate)
