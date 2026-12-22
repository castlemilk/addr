"""Keep the whole held photo group out of training after the earlier eave comparison."""

from . import reserve_eave_pivots as parent
from .reserve_eave_pivots import confirm, digest, files, read, seal

PIN = "c0296e1b6c0cdfe51aa04cb0a00b90e0d5b07f62022eeacbe493f5fccffc6911"
PREV = parent.OUT / "decision.json"
OUT = parent.OUT.parent / "roof-axes"
WORK = parent.WORK.parent / "roof-axes"
ROOT = parent.ROOT.parent / "20261222-roof-axes"
SPLIT = OUT / "split.json"
INPUT = WORK / "inputs.json"


def verify():
    if digest(PREV) != PIN:
        raise ValueError("Wrong baseline")
    confirm(read(SPLIT)["files"])


def main():
    if digest(PREV) != PIN:
        raise ValueError("Wrong baseline")
    confirm(read(PREV)["files"])
    parent.verify()
    split = read(parent.SPLIT)
    packet = read(parent.INPUT)
    more = parent.WORK / "extra-inputs.json"
    final = parent.WORK / "revised.json"
    starts = read(final)
    rows = packet["rows"] | read(more)
    assert set(rows) == set(starts) and len(rows) == 623
    for k, r in rows.items():
        assert split["roles"][r["source"]] == "check"
        r["start"] = starts[k]["final"]
    photos = packet["photos"]
    for w in photos.values():
        if digest(w["photo"]) != w["sha"]:
            raise ValueError(w["photo"])
    seal(INPUT, dict(rows=rows, photos=photos))
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(
        SPLIT,
        dict(
            parent=PIN,
            files=files(
                PREV,
                INPUT,
                __file__,
                OUT / "plan.md",
                parent.SPLIT,
                parent.INPUT,
                more,
                final,
                parent.base.CACHE / "actual.json",
            ),
            roles=split["roles"],
            nTiles=split["nTiles"],
            photos=split["photos"],
        ),
    )
    print(len(rows), len(photos), split["nTiles"])


if __name__ == "__main__":
    main()
