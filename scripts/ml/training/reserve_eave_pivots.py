"""Freeze parent inputs. No labels or previously assessed scores in the prediction packet."""

from . import reserve_run_offsets as base
from .mooroolbark_vicmap_corpus import tile_keys
from .reserve_run_offsets import digest, read, seal

PIN = "32c1efe36ec454f934c437bbc45b4e49073901c099a04598cb92e4bce6c9e0c7"
PARENT = base.OUT / "decision.json"
OUT = base.OUT.parent / "eave-pivots"
WORK = base.WORK.parent / "eave-pivots"
ROOT = base.ROOT.parent / "20261222-eave-pivots"
PLAN = OUT / "plan.md"
SPLIT = OUT / "split.json"
INPUT = WORK / "inputs.json"


def files(*paths):
    return {str(p): digest(p) for p in paths}


def confirm(sig):
    for name, h in sig.items():
        if digest(name) != h:
            raise ValueError(name)


def verify():
    if digest(PARENT) != PIN:
        raise ValueError("Parent changed")
    confirm(read(SPLIT)["files"])


def main():
    if digest(PARENT) != PIN:
        raise ValueError("Wrong parent")
    confirm(read(PARENT)["files"])
    inventory = read(base.PRIOR / "split.json")["rows"] | read(base.SPLIT)["archive"]
    scores = read(base.WORK / "protected.json")
    before = read(base.WORK / "offers.json")["rows"]
    tiles = {}
    hashes = {}
    roles = {}
    for k, z in inventory.items():
        role = z["role"] if z["role"] in ("train", "calibration") else "check"
        roles[k] = role
        for xy in tile_keys(z["bounds"]):
            if tiles.setdefault(xy, role) != role:
                raise ValueError("Tile leak")
        if hashes.setdefault(z["sha"], role) != role:
            raise ValueError("Photo leak")
    rows = {}
    for k, v in scores.items():
        s = before[k]
        if roles[s["source"]] != "check":
            raise ValueError("Development item on benchmark")
        rows[k] = dict(source=s["source"], start=v["final"], peers=s["peers"], g=s["g"])
    assert len(rows) == 405
    ROOT.mkdir(exist_ok=True, parents=True)
    seal(INPUT, dict(rows=rows, photos={k: v for k, v in inventory.items() if roles[k] == "check"}))
    seal(
        SPLIT,
        dict(
            parent=PIN,
            roles=roles,
            nTiles=len(tiles),
            photos=len(hashes),
            files=files(
                PARENT,
                INPUT,
                PLAN,
                __file__,
                base.SPLIT,
                base.PRIOR / "split.json",
                base.CACHE / "actual.json",
                base.WORK / "protected.json",
            ),
        ),
    )
    print("Reserved", len(tiles), len(hashes), len(rows))


if __name__ == "__main__":
    main()
