"""Freeze all four comparisons from model evidence alone, keeping the old shapes immutable."""

from pathlib import Path

from shapely import from_wkt

from . import calibrate_cover_roles as gate
from . import collect_cover_options as data
from . import score_extension_check as source
from .reserve_contact_check import digest, prev, read, write
from .reserve_cover_roofs import CACHE, NAME, OUT

GROUPS = ("veranda", "abut", "offset", NAME)
MODES = ("previous", "untyped", "single", "roles")


def signature():
    return [
        digest(Path(f))
        for f in (
            __file__,
            OUT / "fit.json",
            OUT / "policy.json",
            source.OUT / "locked.json",
            OUT / "allocation.json",
            source.first.OUT / "local.json",
        )
    ] + [digest(CACHE / (g + "-options.json")) for g in GROUPS]


def isolate():
    used = set()
    photos = set()
    tiles = set()

    def add(t, items, check=False):
        cur = {r["uid"] for r in items}
        images = {r["sha"] for r in items}
        if check and (t in tiles or used & cur or photos & images):
            raise ValueError("Test leakage")
        tiles.add(t)
        used.update(cur)
        photos.update(images)

    for split in prev.SPLITS:
        for t, stamp, *_ in prev.manifest(split):
            add(t, prev.inputs(t, stamp)[0])
    for g in (*source.SETS, NAME):
        for t, items, _, _ in data.old.prior.inputs(data.old.prior.DEST / g):
            add(t, items, g == NAME)


def check():
    source.check()
    lock = read(OUT / "locked.json")
    if signature() != lock["signature"] or any(
        digest(OUT / (g + ".json")) != v for g, v in lock["results"].items()
    ):
        raise ValueError("Prediction drift")


def main():
    if (OUT / "locked.json").exists():
        check()
        return
    source.check()
    isolate()
    rule = gate.rule()
    outputs = {}
    for g in GROUPS:
        entries = {}
        for r in data.load(g):
            if r["auto"] or (not r["offers"] and not r["baseline"]):
                continue
            versions = gate.variants(from_wkt(r["p"]), r["baseline"], r["offers"], rule)
            if any(versions.values()):
                entries[str(r["index"])] = dict(uid=r["uid"], **versions)
        path = OUT / (g + ".json")
        print(g, len(entries), flush=True)
        write(path, entries)
        outputs[g] = digest(path)
    write(OUT / "locked.json", dict(signature=signature(), results=outputs))


if __name__ == "__main__":
    main()
