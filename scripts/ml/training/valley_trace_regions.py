"""Reserve new Swiss survey tiles and non-overlapping LINZ windows for the valley trace trial."""

import argparse
import json
from pathlib import Path

from shapely.geometry import box

from . import valley_review_confirmation as prior
from .valley_endpoint_cases import bern_sets, nz_sets

WORK = Path(".run/valley-traces-v7")
SWISS = prior.SWISS.with_name("bern-2021-valley-traces-verification.json")
LINZ = prior.LINZ.with_name("christchurch-valley-traces-verification.json")
BERN_KEYS = ("2594-1197", "2595-1197", "2596-1197", "2597-1197")


def old_windows():
    return [
        w
        for path in (prior.LINZ, prior.SEALED_LINZ)
        for w in json.loads(path.read_bytes())["windows"].values()
    ]


def reserve(region):
    if region == "bern":
        previous = set(bern_sets())
        for path in (prior.SWISS, prior.SEALED_SWISS):
            previous.update(json.loads(path.read_bytes())["tiles"])
        if previous.intersection(BERN_KEYS):
            raise ValueError("Swiss validation areas overlap previous work")
        prior.bern(manifest=SWISS, directory=WORK / "bern", keys=BERN_KEYS, exclude=previous)
        if set(json.loads(SWISS.read_bytes())["tiles"]) != set(BERN_KEYS):
            raise ValueError("Swiss validation area changed")
        return
    old = old_windows()
    prior.christchurch(
        registry=LINZ, root=WORK / "nz", exclude=[w["bounds"] for w in old], clearance=60
    )
    used = set().union(*(j[2] for j in nz_sets().values()), *(set(w["buildings"]) for w in old))
    windows = json.loads(LINZ.read_bytes())["windows"].values()
    for w in windows:
        if used.intersection(w["buildings"]) or any(
            box(*w["bounds"]).intersects(box(*v["bounds"])) for v in old
        ):
            raise ValueError("Christchurch validation areas overlap previous work")
        used.update(w["buildings"])


def jobs():
    return [(k, "v7-bern") for k in json.loads(SWISS.read_bytes())["tiles"]] + [
        (k, "v7-nz") for k in json.loads(LINZ.read_bytes())["windows"]
    ]


def roofs(job):
    bern = job[1] == "v7-bern"
    return prior.fresh_roofs(
        job, registry=SWISS if bern else LINZ, directory=WORK / ("bern" if bern else "nz")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region", choices=("bern", "nz"))
    reserve(parser.parse_args().region)
