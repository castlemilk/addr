"""Fresh, disjoint confirmation after testing the provisional decision rule."""

from unittest.mock import patch

from . import shadow_plane_sources as first
from .validate_valley_geographies import read

FRESH = first.WORK / "confirmation"
SALT = "shadow-planes/2"
LIMITS = {"Lugano": 145, "Bellinzona": 110, "LaChauxDeFonds": 145}
BASE = first.FRESH
ORIGINAL = first.separate


def reserve(city):
    source = first.source
    exclude = {
        q["id"] for path in (first.earlier.FRESH, BASE) for q in read(path / city / "inputs.json")
    }

    def filtered(path):
        rows = read(path)
        return (
            [r for r in rows if r[0] not in exclude] if path.name.endswith(".roofs.json") else rows
        )

    with patch.object(source, "QUOTA", LIMITS[city]), patch.object(source, "read", filtered):
        return source.reserve(city, root=FRESH, salt=SALT)


def separate(rows):
    ORIGINAL(rows)
    prior = read(BASE / "roster.json")
    for key in (lambda q: q["id"], lambda q: q["image"]["sha256"]):
        if set(map(key, rows)).intersection(map(key, prior)):
            raise ValueError("Reused sample")


def collect():
    with patch.multiple(
        first,
        FRESH=FRESH,
        LIMITS=LIMITS,
        SALT=SALT,
        reserve=reserve,
        separate=separate,
        OUT=first.OUT / "confirmation",
    ):
        first.collect()


if __name__ == "__main__":
    collect()
