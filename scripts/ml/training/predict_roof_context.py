"""Freeze alternate shapes for replay without consulting any test outlines."""

import sys
from pathlib import Path

from shapely import Polygon
from shapely.affinity import translate

from . import join_roof_context as guard
from . import train_roof_context as train
from .data_level_contours import dump
from .focus_roof_context import CACHE
from .reserve_roof_context import (
    BASE,
    FIXED,
    FRAMES,
    OUT,
    PREVIOUS,
    SPLIT,
    WORK,
    digest,
    read,
    seal,
    verify,
)
from .windows_roof_context import WINDOWS

sys.setrecursionlimit(max(4096, sys.getrecursionlimit()))
DATA = WORK / "score-assembly.json"
LOCK = OUT / "lock.json"
PRED = WORK / "predictions.json"
ARCHIVE = FRAMES.parent / "current.json"
PHOTO = PREVIOUS.parent / "landmark-eaves/dashboard.json"


def adjacent(a, b, catalog):
    if a["role"] != b["role"] or a["id"] == b["id"]:
        return None
    if a["role"] == "local":
        f = catalog[a["id"]]
        s = catalog[b["id"]]
        if f["base"] != s["base"]:
            return None
        return tuple(z - y for y, z in zip(f["origin"], s["origin"], strict=True))
    if a["sha"] == b["sha"]:
        return (0, 0)
    return None


def nearby(a, rows, catalog):
    p = Polygon(*a["anchor"])
    for b in rows:
        offset = adjacent(a, b, catalog)
        if offset is None or not b["anchor"]:
            continue
        q = translate(Polygon(*b["anchor"]), *offset)
        if p.distance(q) * a["g"] < 22 and p.intersection(q).area < 0.03 * min(p.area, q.area):
            yield b, offset, q


def bind():
    files = [
        WORK / "predictions.json",
        DATA,
        WINDOWS,
        SPLIT,
        guard.CHOICE,
        train.MODEL,
        train.RULES,
        ARCHIVE,
        PHOTO,
        FIXED,
        BASE / "check-levels.json",
        PREVIOUS / "items.json",
        OUT / "plan.md",
        FRAMES,
    ]
    for name in ("capture", "reserve", "windows", "train", "focus", "features", "join", "predict"):
        files.append(Path(__file__).with_name(name + "_roof_context.py"))
    inputs = set()
    for s in read(WINDOWS):
        inputs.update((s["photo"], s["mask"], CACHE / (s["id"] + ".npz")))
    return {str(f): digest(f) for f in files + sorted(inputs, key=str)}


def main():
    verify()
    net, threshold = train.reload()
    t = guard.threshold()
    windows = {z["id"]: z for z in read(WINDOWS)}
    catalog = {str(z["id"]): z for z in read(FIXED)}
    assembly = read(DATA)
    if (
        assembly["model"] != digest(train.geom.__file__)
        or assembly["features"] != digest(train.features.__file__)
        or assembly["queries"] != digest(WINDOWS)
    ):
        raise ValueError("assembly mismatch")
    rows = assembly["rows"]
    expected = {k for k, v in windows.items() if v["role"] in ("local", "challenge", "previous")}
    if len(rows) != len(expected) or {r["id"] for r in rows} != expected:
        raise ValueError("queries")
    for r in rows:
        w = windows[r["id"]]
        if r["sha"] != digest(w["photo"]) or not r["options"]:
            raise ValueError("missing anchor " + r["id"])
        r["anchor"] = r["options"][0]["shape"]
    results = {}
    for r in rows:
        opts = r["options"]
        w = windows[r["id"]]
        start = w["initial"] or r["native"]
        raw, safe, why, m = train.selection(net, opts, threshold)
        simple = max(
            (i for i, o in enumerate(opts) if o["src"] == "detail"),
            key=lambda i: opts[i]["score"],
            default=0,
        )
        near = list(nearby(r, rows, catalog))
        proposal, reason = guard.join(opts, raw, m, r["g"], [v for b, offset, v in near])
        if proposal and m[raw] < t:
            proposal, reason = None, "low gain"
        drawn = dict(
            before=start,
            anchor=r["anchor"],
            simple=opts[simple]["shape"],
            draft=opts[raw]["shape"],
            strict=opts[safe]["shape"],
            after=dump(proposal) if proposal else r["anchor"],
        )
        results[r["id"]] = dict(
            id=r["id"],
            role=r["role"],
            drawings=drawn,
            reason=reason,
            index=raw,
            source=opts[raw]["src"],
            margin=float(m[raw]),
            strictReason=why[raw],
            count=len(opts),
            near=[z["id"] for z, _, _ in near],
        )
    # Check collisions between concurrent proposals, not only against the starting map.
    refused = set()
    for r in rows:
        a = results[r["id"]]
        if a["reason"] != "shared eave":
            continue
        extra = Polygon(*a["drawings"]["after"]) - Polygon(*r["anchor"])
        for b, offset, _ in nearby(r, rows, catalog):
            d = results[b["id"]]
            if (
                d["reason"] == "shared eave"
                and translate(Polygon(*d["drawings"]["after"]), *offset).distance(extra) * r["g"]
                < 0.20
            ):
                refused.update([r["id"], b["id"]])
    for k in refused:
        v = results[k]
        v["drawings"]["after"] = v["drawings"]["anchor"]
        v["reason"] = "competing additions"
    seal(PRED, results)
    seal(LOCK, dict(files=bind(), selected=t, sources=len(windows), total=len(results)))
    print(len(results), digest(LOCK))


if __name__ == "__main__":
    main()
