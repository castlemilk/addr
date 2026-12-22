"""Take another allocation of unused tiles for checking the corner and cover rules."""

from contextlib import contextmanager
from unittest.mock import patch

from . import reserve_section_roles as first

NAME = "sectionCheck"
OUT = first.OUT / "check"


@contextmanager
def active(g):
    if g == NAME:
        with patch.multiple(first, NAME=NAME, OUT=OUT), first.active(g):
            yield
    else:
        with first.active(g):
            yield


if __name__ == "__main__":
    with patch.multiple(first.previous, NAME=NAME, OUT=OUT, SITES=first.SITES):
        first.previous.reserve()
    from concurrent.futures import ProcessPoolExecutor

    from . import collect_section_roles as bank

    with active(NAME), ProcessPoolExecutor(3) as pool:
        print(NAME, sum(pool.map(bank.collect, bank.data.jobs(NAME))))
