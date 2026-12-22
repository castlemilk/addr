"""Pin the active outline and the previous offline candidate. Neither supplies training labels."""

from collections import Counter
from pathlib import Path

from shapely import Polygon

from . import apply_surface_roles as latest
from . import reserve_surface_roles as old
from .data_level_contours import dump
from .reserve_surface_roles import confirm, digest, files, read, seal, tile_keys

PIN = "02a7736c744ec61eb20d016032173f670e2ef94d91f68ab19049f434e4bc085f"
PARENT = old.OUT / "decision.json"
OUT = old.OUT.parent / "canopy-spans"
WORK = old.WORK.parent / "canopy-spans"
ROOT = old.ROOT.parent / "20261222-canopy-spans"
SPLIT = OUT / "split.json"
INPUT = WORK / "inputs.json"
DEV = WORK / "development.json"
HOME = Path("docs/mooroolbark-residential/roof-redraw/frames.json")
REF = OUT.parent / "level-contours/check-levels.json"


def verify():
    if digest(PARENT) != PIN:
        raise ValueError("Different parent")
    confirm(read(SPLIT)["files"])


def main():
    if digest(PARENT) != PIN:
        raise ValueError("Different parent")
    confirm(read(PARENT)["files"])
    old.verify()
    ROOT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    initial = read(old.PACKET)
    baseline = read(latest.RESULT)["local"]
    photos = initial["photos"]
    for k, r in initial["rows"].items():
        r["base"] = r["start"]
        r["start"] = baseline[k]["final"]
        r["alignment"] = baseline[k]["alignment"]
    assert sum(r["base"] != r["start"] for r in initial["rows"].values()) == 1
    source = read(old.prev.base.INPUT)["photos"]
    inventory = read(old.prev.base.parent.base.PRIOR / "split.json")["rows"]
    dev = read(old.LABELS)
    splits = read(old.SPLIT)["roles"]
    for k in dev["rows"]:
        photos[k] = inventory[k]
    for k, v in source.items():
        if v["role"] == "previous":
            photos[k] = v
            splits[k] = "archive"
    # Neither the image nor the footprint of an extra case may straddle an older block.
    busy = {
        t for w in list(source.values()) + list(inventory.values()) for t in tile_keys(w["bounds"])
    }
    frames = {str(z["n"]): z for z in read(HOME)["cases"]}
    extra = read(OUT / "setbacks.json")["items"]
    new = {}
    for k, item in extra.items():
        a = frames[k]
        c = a["context"]
        if set(tile_keys(c["bounds"])) & busy:
            raise ValueError("Extra case touches a previous block")
        new[k] = dump(Polygon(item["corners"]))
        photos[k] = dict(
            bounds=c["bounds"],
            g=a["g"],
            photo=f".run/roof-redraw/chips/{k}.png",
            sha=c["chipSha256"],
        )
        splits[k] = "setback"
    assert Counter(splits.values()) == dict(
        train=73, calibration=11, check=190, archive=14, setback=2
    )
    tiles = {}
    chips = {}
    paths = set()
    for k, v in photos.items():
        role = splits[k]
        h = v["sha"]
        if digest(v["photo"]) != h or chips.setdefault(h, role) != role:
            raise ValueError("Shared chip")
        paths.add(Path(v["photo"]))
        for t in tile_keys(v["bounds"]):
            if tiles.setdefault(t, role) != role:
                raise ValueError(f"Tile intersects {role}")
        if role != "setback":
            paths.add(old.prev.sam(v))
    seal(DEV, dev)
    seal(INPUT, dict(rows=initial["rows"], photos=photos, extra=new))
    seal(
        SPLIT,
        dict(
            parent=PIN,
            roles=splits,
            photos=dict(Counter(chips.values())),
            tiles=dict(Counter(tiles.values())),
            files=files(
                PARENT,
                old.PACKET,
                old.LABELS,
                latest.RESULT,
                HOME,
                old.SPLIT,
                old.prev.base.INPUT,
                old.prev.base.parent.base.PRIOR / "split.json",
                OUT / "setbacks.json",
                OUT / "plan.md",
                __file__,
                INPUT,
                DEV,
                *sorted(paths),
            ),
        ),
    )
    print(Counter(chips.values()), Counter(tiles.values()))


if __name__ == "__main__":
    main()
