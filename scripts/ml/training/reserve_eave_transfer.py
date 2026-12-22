"""A further locked check on towns unused for the attachment experiments.

Use only matching public aerial and mesh vintages. As in the parent check, choose
by mapped building count before deciding whether a roof has a withheld level.
"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

from . import collect_eave_runs as data
from .reserve_contact_check import bank
from .reserve_eave_runs import OUT as parent
from .reserve_eave_runs import active as older
from .reserve_eave_runs import prior

SITES = {
    "Chur": (2759, 1191, 2022, "1195-22"),
    "Langenthal": (2626, 1229, 2021, "1128-12"),
    "Sion": (2593, 1119, 2020, "1306-21"),
    "Locarno": (2704, 1114, 2024, "1312-42"),
}
OUT = parent / "transfer"
NAME = "eaveTransfer"


@contextmanager
def active(g):
    if g == NAME:
        with (
            patch.multiple(prior, NAME=NAME, OUT=OUT),
            patch.object(prior.prev, "SITES", SITES),
            prior.active(),
        ):
            yield
    else:
        with older(g):
            yield


def setup(site):
    with patch.dict(bank.SITES, SITES):
        try:
            return bank.prepare_site(site)
        except (ValueError, OSError) as exc:
            print(site, str(exc), flush=True)
            return []


def reserve():
    if not (OUT / "allocation.json").exists():
        with ProcessPoolExecutor(2) as pool:
            print(list(pool.map(setup, SITES)), flush=True)
    with patch.multiple(prior, NAME=NAME, OUT=OUT), patch.object(prior.prev, "SITES", SITES):
        prior.prepare()
    with active(NAME), ProcessPoolExecutor(3) as pool:
        print(sum(pool.map(data.collect, prior.prev.jobs(NAME))))


if __name__ == "__main__":
    reserve()
