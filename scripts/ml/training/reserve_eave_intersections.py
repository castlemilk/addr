"""Recheck the prior decision and reserve whole windows before generating alternatives."""

from . import hold_roof_context as fresh
from . import reserve_roof_context as prev
from . import windows_roof_context as windows
from .mooroolbark_vicmap_corpus import tile_keys
from .reserve_level_contours import digest, read, seal

OUT = prev.OUT.parent / "eave-intersections"
WORK = prev.WORK.parent / "eave-intersections"
ROOT = prev.ROOT.parent / "20261222-eave-intersections"
PARENT = prev.OUT / "decision.json"
PARENT_SHA = "501f0d11e061ec81fa0e0d4469acdb7c8ce20ded450658dd3b8e4310b96a792f"
PLAN = OUT / "plan.md"
SPLIT = OUT / "split.json"


def verify():
    if digest(PARENT) != PARENT_SHA:
        raise ValueError("Parent changed")
    for k, d in read(PARENT)["files"].items():
        if digest(k) != d:
            raise ValueError(k)
    prev.verify()


def reserve():
    verify()
    groups = read(prev.SPLIT)["groups"]
    fixed = {str(x["id"]): x for x in read(prev.FIXED)}
    query = read(windows.WINDOWS) + read(fresh.EXT)
    bounds = {x["id"]: x["bounds"] for group in groups.values() for x in group}
    output = {}
    used = {}
    images = {}
    common = set()
    for r in query:
        k = r["id"]
        role = r["role"]
        fold = role if role in ("train", "calibration") else "replay"
        if r["sha"] != digest(r["photo"]):
            raise ValueError(k)
        if k in fixed:
            s = fixed[k]
            a, b = s["origin"]
            extent = [a, b, a + s["w"], b + s["h"]]
        elif role == "external":
            extent = r["bounds"]
        else:
            extent = bounds[k[:3] if role == "previous" else k]
        if k in output or images.setdefault(r["sha"], fold) != fold:
            raise ValueError("Image collision")
        for u in tile_keys(extent):
            if used.setdefault(u, fold) != fold:
                common.add((fold, used[u], u))
        output[k] = dict(role=role, photo=r["photo"], sha=r["sha"], g=r["g"], bounds=extent)
    if common:
        raise ValueError(sorted(common)[:4])
    targets = [
        k for k, r in read(prev.OUT / "alignment-limits.json")["rows"].items() if r["allWrongSpan"]
    ]
    assert len(targets) == 27
    print(len(output), len(used), len(images), "No shared source tiles across roles")
    seal(
        SPLIT,
        dict(parent=PARENT_SHA, plan=digest(PLAN), targets=targets, unshared=True, rows=output),
    )


if __name__ == "__main__":
    reserve()
