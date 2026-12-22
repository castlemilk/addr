"""Reserve the fixed map, Vicmap chips and independent component readings."""

from collections import Counter

from shapely import Polygon, get_parts

from . import embed_eave_context as emb
from . import reserve_eave_context as prev
from .data_level_contours import dump
from .mooroolbark_vicmap_corpus import tile_keys
from .reserve_eave_context import confirm, digest, files, read, seal

PIN = "e2ee6ab2e1f77a3ffd3733a0538bc688e35cf95f40242997b92faf17a913efbb"
PARENT = prev.OUT / "decision.json"
OUT = prev.OUT.parent / "surface-roles"
WORK = prev.WORK.parent / "surface-roles"
ROOT = prev.ROOT.parent / "20261222-surface-roles"
SPLIT = OUT / "split.json"
PACKET = WORK / "inputs.json"
LABELS = ROOT / "development.json"
USE = {"G": "garage", "P": "patio", "E": "extension", "L": "pergola", "?": "unknown"}


def label(r, names):
    if r["id"].startswith("prior-"):
        pieces = sorted(
            (
                s
                for s in get_parts(Polygon(*r["full"]) - Polygon(*r["primary"]))
                if s.area * r["g"] ** 2 > 2
            ),
            key=lambda p: -p.area,
        )
    else:
        pieces = [Polygon(q) for q in r["parts"][1:]]
    if len(pieces) != len(names):
        raise ValueError(r["id"])
    return dict(
        **r,
        readings=[
            dict(
                shape=dump(p),
                appearance=USE[n.upper()],
                weight=0 if n == "?" else (1 if n.isupper() else 0.5),
            )
            for p, n in zip(pieces, names, strict=True)
        ],
    )


def verify():
    if digest(PARENT) != PIN:
        raise ValueError("Unexpected parent")
    confirm(read(SPLIT)["files"])


def main():
    if digest(PARENT) != PIN:
        raise ValueError("Unexpected parent")
    confirm(read(PARENT)["files"])
    prev.verify()
    confirm(read(emb.RECORD)["files"])
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    notes = read(OUT / "readings.json")
    dev = read(prev.DEV)
    packet = read(prev.INPUT)
    split = read(prev.SPLIT)["roles"]
    inventory = read(prev.base.parent.base.PRIOR / "split.json")["rows"]
    tiles, photos, roles, devrows = {}, {}, {}, {}
    inputs = set()
    for group, rs in list(dev.items()) + [
        ("check", [dict(id=k, **p) for k, p in packet["photos"].items()])
    ]:
        for r in rs:
            k = r["id"]
            if split[k] != group or digest(r["photo"]) != r["sha"] or k in roles:
                raise ValueError(k)
            roles[k] = group
            if photos.setdefault(r["sha"], group) != group:
                raise ValueError("Photo crosses sets")
            for t in tile_keys(inventory[k]["bounds"]):
                if tiles.setdefault(t, group) != group:
                    raise ValueError("Tile crosses sets")
            inputs.update([prev.sam(r), r["photo"]])
            if group != "check":
                devrows[k] = label(r, notes[group].get(k, ""))
    assert Counter(roles.values()) == dict(train=73, calibration=11, check=190)
    actual = [
        {key: r[key] for key in ("id", "mode", "role", "start")} for r in read(prev.ACTUAL)["rows"]
    ]
    for r in actual:
        if devrows[r["id"]]["role"] != r["role"]:
            raise ValueError("Unexpected raw mask")
    seal(LABELS, dict(rows=devrows, raw=actual))
    seal(PACKET, packet)
    paths = [
        PARENT,
        prev.SPLIT,
        prev.INPUT,
        prev.DEV,
        prev.ACTUAL,
        OUT / "plan.md",
        OUT / "readings.json",
        emb.RECORD,
        emb.first.META,
        emb.__file__,
        __file__,
        PACKET,
        LABELS,
        *[emb.weights(k, i) for i in range(4) for k in emb.HEADS],
    ]
    counts = {
        group: dict(
            Counter(
                o["appearance"]
                for r in devrows.values()
                if r["role"] == group
                for o in r["readings"]
            )
        )
        for group in dev
    }
    seal(
        SPLIT,
        dict(
            parent=PIN,
            roles=roles,
            photos=dict(Counter(photos.values())),
            tiles=dict(Counter(tiles.values())),
            readings=counts,
            files=files(*paths, *sorted(inputs, key=str)),
        ),
    )
    print(counts, Counter(photos.values()))


if __name__ == "__main__":
    main()
