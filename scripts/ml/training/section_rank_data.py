"""Frozen feature groups for alternative section selection. Measurements are judge-only."""

from pathlib import Path

import numpy as np
from shapely import area, from_wkb, from_wkt, intersection, polygons

from . import blind_lower_sections as large
from . import collect_lower_sections as bank
from .lower_section_neighbours import exclusions
from .predict_shadow_eaves import digest, read

PREV = bank.OUT
OUT = PREV / "colour"
CACHE = bank.WORK / "colour"
TESTS = bank.GROUPS[2:]
WIDE = ("wide-train", "wide-calibration", "wide")


def folder(name):
    return bank.WORK / name


def tables(group, *, judge=False, context=False):
    """Yields tile or group, rows, the RGB feature matrix, optional labels and exclusions."""
    if group == "additional":
        if not judge:
            raise ValueError("Training only")
        meta = read(bank.WORK / "additional.json")
        path = bank.WORK / "additional.npz"
        if meta["sha"] != digest(path):
            raise ValueError("Changed additional training")
        with np.load(path) as t:
            rows = []
            i = 0
            for record in meta["data"]:
                j = i + record["count"]
                flag = t["y"][i:j, 2]
                if (np.diff(flag) < 0).any():
                    raise ValueError("Changed grouping")
                for k in (0, 1):
                    n = int((flag == k).sum())
                    if n:
                        rows.append(dict(count=n, uid=record["uid"]))
                i = j
            yield group, rows, t["x"], t["y"][:, :2], {}
        return
    if group not in WIDE:
        rows, x = bank.load(group)
        y = bank.labels(group, rows) if judge else None
        other = exclusions(group) if context else {}
        if context:
            items = read(bank.SOURCE / (group + ".json"))["items"]
            for r in rows:
                r["p"] = items[int(r["key"])]["start"]
        yield group, rows, x, y, other
        return
    folder = bank.WORK / group
    info = read(folder / "manifest.json")
    if info.get("code", info.get("source")) != digest(Path(large.__file__)):
        raise ValueError("Changed wide source")
    for tile, checks, _, _ in info["tiles"]:
        paths = [folder / (tile + t) for t in (".npy", "-inputs.json", "-labels.json")]
        for p, h in zip(paths, checks, strict=True):
            if (judge or p != paths[2]) and digest(p) != h:
                raise ValueError("Changed tile")
        data = read(paths[1])
        rows = data["items"]
        for j, r in enumerate(rows):
            r.update(count=len(r["q"]), key=tile + "-" + str(j))
        y = None
        if judge:
            targets = read(paths[2])
            parts = []
            for r, v in zip(rows, targets, strict=True):
                if v["uid"] != r["uid"]:
                    raise ValueError("Wrong roof")
                r["kind"] = v["kind"]
                r["reference"] = v["reference"]
                if not r["count"]:
                    continue
                if v["kind"] == "intact":
                    parts.append(np.zeros((r["count"], 2)))
                    continue
                a = from_wkt(v["reference"]).difference(from_wkt(r["p"]))
                q = polygons(r["q"])
                hit = area(intersection(q, a))
                parts.append(np.column_stack([hit / area(q), hit / a.area]))
            y = np.vstack(parts)
        other = (
            {
                uid: [from_wkb(w) for name, w in ns if name != uid]
                for uid, ns in data["neighbours"].items()
            }
            if context
            else {}
        )
        yield tile, rows, np.load(paths[0]), y, other


def train_table():
    x = []
    ys = []
    size = []
    stats = {}
    for group in ("train", "additional", "wide-train"):
        uids = set()
        n = 0
        for _, rows, xx, y, _ in tables(group, judge=True):
            if not len(xx):
                continue
            x.append(xx)
            ys.append(y)
            size.extend(r["count"] for r in rows if r["count"])
            uids.update(r["uid"] for r in rows if r["count"])
            n += len(xx)
        stats[group] = dict(buildings=len(uids), candidates=n)
    if sum(size) != sum(map(len, x)):
        raise ValueError("Row mismatch")
    return np.vstack(x), np.vstack(ys), np.array(size), stats
