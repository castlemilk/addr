"""A new set of Swiss eave tiles reserved for the step experiment."""

from . import eave_return_samples as previous
from .train_eave_steps import WORK

OUT = previous.OUT.parent / "eave-steps"
REGIONS = (
    "roof-crest-repair-v41",
    "roof-joint-topology-v40",
    "roof-plane-network-v38/joined",
    "roof-shapes-v47/valley-check",
)
SEAL = "10af0ceaba3c632362835449605f1a69f99e91e3933ab273062e8287b250bc93"


def reserved():
    tiles, ids, hashes = previous.reserved()
    tiles.update(v["tile"] for v in previous.read(previous.OUT / "sources.json")["sources"])
    for r in previous.holdout():
        tiles.add(r["tile"])
        ids.add(r["id"])
        hashes.add(r["image"]["sha256"])
    return tiles, ids, hashes


def holdout():
    return previous.holdout(output=OUT, seal=SEAL, reserve=reserved)


if __name__ == "__main__":
    previous.build(regions=REGIONS, output=OUT, workspace=WORK, reserve=reserved)
