"""Reserve unused tiles for a single test of full eave runs, independently of the labels."""

import sys
from contextlib import contextmanager
from unittest.mock import patch

from . import reserve_shelter_check as prior

NAME = "eaves"
SECOND = "sidewalls"
OUT = prior.OUT / "eaves"
CACHE = prior.prev.CACHE / "extension"


@contextmanager
def active(group):
    if group in (NAME, SECOND):
        with (
            patch.multiple(prior, NAME=group, OUT=OUT if group == NAME else OUT / SECOND),
            prior.active(),
        ):
            yield
    elif group == prior.NAME:
        with prior.active():
            yield
    else:
        yield


if __name__ == "__main__":
    if sys.argv[1:] == ["outer"]:
        from . import outer_wall_roofs as outer

        sites = prior.prev.SITES
        with patch.dict(outer.SITES, sites):
            for town in sites:
                if not (outer.ROOT / (town + "Outer") / "mesh.json").exists():
                    outer.extract(town)
        with (
            patch.multiple(prior, NAME=SECOND, OUT=OUT / SECOND),
            patch.object(
                prior.prev, "SITES", {name + "Outer": site for name, site in sites.items()}
            ),
        ):
            prior.prepare()
    else:
        with patch.multiple(prior, NAME=NAME, OUT=OUT):
            prior.prepare()
