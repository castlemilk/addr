"""Take the next two populated, unused tiles each in Langenthal and Locarno."""

from contextlib import contextmanager
from unittest.mock import patch

from . import reserve_eave_transfer as previous

OUT = previous.OUT / "structures"
NAME = "sectionRoles"
SITES = {name: previous.SITES[name] for name in ("Langenthal", "Locarno")}


@contextmanager
def active(g):
    if g == NAME:
        with patch.multiple(previous, NAME=NAME, OUT=OUT, SITES=SITES), previous.active(g):
            yield
    else:
        with previous.active(g):
            yield


if __name__ == "__main__":
    with patch.multiple(previous, NAME=NAME, OUT=OUT, SITES=SITES):
        previous.reserve()
