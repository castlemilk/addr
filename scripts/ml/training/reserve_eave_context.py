"""Pin native aerials, the same geographic split and pre-judgment proposal coordinates."""

from . import data_level_contours as data
from . import reserve_eave_bearings as base
from . import train_run_offsets as src
from .mooroolbark_vicmap_corpus import tile_keys
from .reserve_eave_bearings import confirm, digest, files, read, seal

PIN = "49ffeb82f1362ad48bc42917eaee60a7db29352a518be3ed1c6b3d73b81931e5"
PREV = base.OUT / "decision.json"
OUT = base.OUT.parent / "eave-context"
WORK = base.WORK.parent / "eave-context"
ROOT = base.ROOT.parent / "20261222-eave-context"
SPLIT = OUT / "split.json"
INPUT = WORK / "inputs.json"
DEV = WORK / "development.json"
BANKS = [base.WORK / x for x in ["sides.pkl", "options.pkl", "corners.pkl", "bridges.pkl"]] + [
    base.parent.WORK / "proposals.pkl"
]
ACTUAL = base.parent.base.CACHE / "actual.json"


def verify():
    if digest(PREV) != PIN:
        raise ValueError("wrong parent")
    confirm(read(SPLIT)["files"])


def sam(r):
    p = r["sha"] + ".npz"
    return next(root / "sam" / p for root in [data.WORK, data.BASE] if (root / "sam" / p).is_file())


def main():
    if digest(PREV) != PIN:
        raise ValueError("wrong parent")
    confirm(read(PREV)["files"])
    base.verify()
    packet = read(base.INPUT)
    prior = read(base.WORK / "protected.json")
    rows = {
        k: r
        for k, r in packet["rows"].items()
        if k == r["source"] and packet["photos"][k]["role"] == "local"
    }
    photos = {k: packet["photos"][k] for k in rows}
    assert len(rows) == 190 and all(rows[k]["start"] == prior[k]["final"] for k in rows)
    inventory = read(base.parent.base.PRIOR / "split.json")["rows"]
    roles = read(base.SPLIT)["roles"]
    dev = {role: src.sources(role) for role in ["train", "calibration"]}
    tiles = {}
    hashes = {}
    masks = set()
    for role, items in list(dev.items()) + [
        ("check", [dict(id=k, **p) for k, p in photos.items()])
    ]:
        for r in items:
            assert roles[r["id"]] == role and digest(r["photo"]) == r["sha"]
            if hashes.setdefault(r["sha"], role) != role:
                raise ValueError("photo leak")
            for xy in tile_keys(inventory[r["id"]]["bounds"]):
                if tiles.setdefault(xy, role) != role:
                    raise ValueError("tile leak")
            masks.add(sam(r))
    seal(INPUT, dict(rows=rows, photos=photos))
    seal(DEV, dev)
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(
        SPLIT,
        dict(
            parent=PIN,
            tiles=len(tiles),
            photos=len(hashes),
            roles={
                k: roles[k] for k in list(rows) + [r["id"] for group in dev.values() for r in group]
            },
            files=files(
                PREV,
                base.SPLIT,
                __file__,
                OUT / "plan.md",
                INPUT,
                DEV,
                ACTUAL,
                *BANKS,
                *sorted(masks),
            ),
        ),
    )
    print(len(rows), [len(group) for group in dev.values()], len(tiles), len(hashes))


if __name__ == "__main__":
    main()
