"""Reserve source blocks and the previous output before learning or scoring."""

from collections import Counter
from pathlib import Path

from .mooroolbark_vicmap_corpus import tile_keys
from .reserve_eave_intersections import (
    OUT as PRIOR,
)
from .reserve_eave_intersections import (
    ROOT as OLD_ROOT,
)
from .reserve_eave_intersections import (
    WORK as CACHE,
)
from .reserve_eave_intersections import (
    digest,
    read,
    seal,
)

PIN = "8fa99f8807077fcd7728c6304732ed8ebd311d80a176d0270b1d2b24e0fade88"
OUT = PRIOR.parent / "run-offsets"
WORK = CACHE.parent / "run-offsets"
ROOT = OLD_ROOT.parent / "20261222-run-offsets"
SPLIT = OUT / "split.json"
ARCHIVE = Path("docs/mooroolbark-residential/roof-redraw/current.json")
PLAN = OUT / "plan.md"
LOCK = PRIOR / "decision.json"


def verify(full=False):
    if digest(LOCK) != PIN:
        raise ValueError("Changed parent")
    for k, h in read(LOCK)["files"].items():
        if (
            full
            or k.endswith(
                ("/split.json", "/canopy.json", "/final-checked.json", "/canopy-items.json")
            )
        ) and digest(k) != h:
            raise ValueError(k)


def reserve():
    verify()
    rows = read(PRIOR / "split.json")["rows"]
    sets = {}
    hashes = {}
    for r in rows.values():
        role = r["role"] if r["role"] in ("train", "calibration") else "replay"
        for xy in tile_keys(r["bounds"]):
            if sets.setdefault(xy, role) != role:
                raise ValueError("Shared tile")
        if hashes.setdefault(r["sha"], role) != role:
            raise ValueError("Shared image")
    avoid = set(sets)
    sites = {}
    for case in read(ARCHIVE)["cases"]:
        if case["scope"] != "unlabelled-address" or case["split"] != "train":
            continue
        c = case["context"]
        block = set(tile_keys(c["bounds"]))
        if block & avoid:
            continue
        k = "A" + str(case["n"])
        photo = Path(".run/roof-redraw/chips") / (str(case["n"]) + ".png")
        if not photo.exists() or digest(photo) != c["chipSha256"] or c["chipSha256"] in hashes:
            raise ValueError(k)
        sites[k] = dict(
            role="archive", photo=str(photo), sha=c["chipSha256"], g=case["g"], bounds=c["bounds"]
        )
    # Record any linked windows as one spatial unit rather than crediting each separately.
    spatial = {}
    for k, r in sorted(sites.items()):
        t = set(tile_keys(r["bounds"]))
        touching = [label for label, s in spatial.items() if s & t]
        for label in touching:
            t.update(spatial.pop(label))
        spatial[k] = t
    for r in sites.values():
        (r["block"],) = [b for b, s in spatial.items() if set(tile_keys(r["bounds"])) & s]
    assert len(sites) == 16
    slots = Counter(r["role"] for r in rows.values())
    print(slots, len(sets), len(sites), len(spatial))
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(
        SPLIT,
        dict(
            pin=PIN,
            prior=digest(PRIOR / "split.json"),
            plan=digest(PLAN),
            extras=digest(ARCHIVE),
            archive=sites,
            roles=dict(slots),
            tiles=len(sets),
            blocks=len(spatial),
            reserve=digest(__file__),
        ),
    )


if __name__ == "__main__":
    reserve()
