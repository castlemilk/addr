"""Encode AI eave interpretations, excluding ambiguous buildings and keeping adjacent levels separate."""

from pathlib import Path

import numpy as np
from shapely import Polygon, unary_union
from shapely.geometry import mapping

from .reserve_local_returns import OUT, SPLIT, check, digest, read, save

DRAFT = OUT / "drafts.json"
LABELS = OUT / "annotations.json"


def vertices(p):
    xy = np.asarray(p.exterior.coords)[:-1]
    u = xy - np.roll(xy, 1, 0)
    v = np.roll(xy, -1, 0) - xy
    a = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    return (a if p.exterior.is_ccw else -a) < 0


def outline(window, text):
    z = np.array(text.split(), float).reshape(-1, 2)
    if len(z) == 2:
        (x, y), (r, b) = z
        z = np.array([(x, y), (r, y), (r, b), (x, b)])
    p = Polygon(z)
    if p.is_empty or not p.is_valid or z.min() < 0 or z.max() > 100:
        raise ValueError(text)
    return p


def world(window, p):
    from shapely.affinity import affine_transform

    x, y, w, t = window
    c, s = np.cos(t) * w / 100, np.sin(t) * w / 100
    return affine_transform(p, [c, -s, s, c, x - 50 * (c - s), y - 50 * (c + s)])


def encode(draft, split):
    rows = {}
    for k, ring, bands, conf, note in draft["labels"]:
        src = k if k.isnumeric() else k[0]
        r = split[src]
        win = r["window"] if k.isnumeric() else draft["windows"][k]
        if k in rows:
            raise ValueError("Duplicate")
        info = rows[k] = dict(
            source=src,
            sha=r["sha"],
            frame=win,
            role=r["role"],
            confidence=conf,
            note=note,
            eligible=conf in ("high", "medium"),
        )
        if not info["eligible"]:
            continue
        primary = outline(win, ring)
        whole = primary
        covers = []
        for txt in filter(bool, bands.split("|")):
            piece = outline(win, txt).difference(whole)
            if piece.area <= 0:
                raise ValueError(k)
            covers.append(mapping(world(win, piece)))
            whole = unary_union((whole, piece))
        if whole.geom_type != "Polygon" or whole.interiors:
            raise ValueError(k)
        full = world(win, whole.simplify(0.01))
        top = world(win, primary.simplify(0.01))
        info.update(full=mapping(full), primary=mapping(top), attached=covers)
        for key, p in [("full", full), ("primary", top)]:
            xy = list(p.exterior.coords)[:-1]
            info[key + "Corners"] = [
                dict(point=a, setback=bool(b), ends=[xy[i - 1], xy[(i + 1) % len(xy)]])
                for i, (a, b) in enumerate(zip(xy, vertices(p), strict=True))
            ]
        if any(
            min(full.bounds[:2]) < 0 or full.bounds[i + 2] > r["bounds"][i + 2] - r["bounds"][i]
            for i in range(2)
        ):
            raise ValueError("Cropped input " + k)
    return rows


def main():
    check()
    drafts = read(DRAFT)
    rows = encode(drafts, read(SPLIT)["rows"])
    stats = {}
    for role in ["train", "calibration", "check"]:
        batch = [r for r in rows.values() if r["role"] == role and r["eligible"]]
        pts = [a for r in batch for a in r["fullCorners"]]
        stats[role] = dict(
            n=len(batch),
            covers=sum(len(r["attached"]) for r in batch),
            multiple=sum(bool(r["attached"]) for r in batch),
            corners=len(pts),
            setbacks=sum(a["setback"] for a in pts),
            groups=len({r["source"] for r in batch}),
        )
    print(stats)
    save(
        LABELS,
        dict(
            rows=rows,
            counts=stats,
            excludedSources=["2", "67"],
            role="Provisional Vicmap interpretations only. Full exterior, primary, and visible attachments in source pixels.",
            files={str(f): digest(f) for f in [Path(__file__), DRAFT, SPLIT]},
        ),
    )


if __name__ == "__main__":
    main()
