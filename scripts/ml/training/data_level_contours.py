"""The only reader for native photos and ungraded prompts. Roles are assigned per window."""

import cv2
import numpy as np
from PIL import Image
from shapely import Polygon, box, union_all

from .. import level_contours as geom
from .reserve_level_contours import (
    CAT,
    OLD,
    OUT,
    ROOT,
    SPLIT,
    WORK,
    blocked,
    digest,
    read,
    seal,
    vic,
)
from .sam_corner_anchors import PROMPTS, WEIGHT

BASE = WORK.parent / "corner-anchors"
LABEL = OUT / "levels.json"


def annotations(f, role):
    src = read(CAT)
    assigned = read(SPLIT)["rows"]
    occupied = blocked()
    for k, r in src.items():
        if any(r[key] != v for key, v in assigned[k].items()):
            raise ValueError(k)
        keys = set(vic.tile_keys(r["bounds"]))
        if keys & occupied or r["sha"] != digest(r["photo"]):
            raise ValueError(k)
        occupied.update(keys)
    rows = []
    for x in read(f):
        k = x["src"]
        source = src[k]
        if source["role"] not in role:
            raise ValueError(k)
        pieces = [Polygon(p) for p in x["parts"]]
        frame = box(0, 0, 767, 767)
        if not all(p.is_valid and frame.covers(p) for p in pieces):
            raise ValueError(x["id"])
        # Reconcile a subpixel hand-trace gap only across surfaces explicitly marked as touching.
        full = union_all(pieces)
        if len(pieces) > 1:
            if any(pieces[0].distance(q) > 1.6 for q in pieces[1:]):
                raise ValueError(x["id"])
            full = (
                full.buffer(1.05, join_style="mitre")
                .buffer(-1.05, join_style="mitre")
                .simplify(0.45)
            )
        if full.geom_type != "Polygon" or not full.is_valid or full.interiors:
            raise ValueError(x["id"])
        rows.append(
            dict(
                **x,
                role=source["role"],
                primary=dump(pieces[0]),
                full=dump(full),
                sha=source["sha"],
                photo=source["photo"],
                g=source["g"],
                tileBounds=source["bounds"],
            )
        )
    for a in rows:
        for b in rows:
            if (
                a["src"] == b["src"]
                and a["id"] != b["id"]
                and Polygon(*a["full"]).intersection(Polygon(*b["full"])).area > 60
            ):
                raise ValueError((a["id"], b["id"]))
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate")
    return dict(
        reviewer="Assistant self-review of native imagery",
        authority="AI interpretation, heights and ownership unverified",
        revision=1,
        format="Native pixels. First part is the primary roof. Subsequent parts are separately visible contiguous covers or pitches. Use group by src.",
        split=digest(SPLIT),
        rows=rows,
    )


def dump(p):
    return [
        np.asarray(p.exterior.coords).tolist(),
        [np.asarray(h.coords).tolist() for h in p.interiors],
    ]


def scene(path, key, legacy=False):
    if digest(path) != key:
        raise ValueError(path)
    infile = (BASE if legacy else WORK) / "sam" / (key + ".npz")
    with np.load(infile) as a:
        if str(a["checkpoint"]) != WEIGHT or list(a["prompts"]) != list(PROMPTS):
            raise ValueError(key)
        fields = {k: a[k] for k in ("p0", "p1", "p2", "s0", "s1", "s2")}
    with Image.open(path) as f:
        rgb = np.array(f.convert("RGB"))
    return geom.Scene(rgb, fields)


def records():
    for r in read(BASE / "predictions.json"):
        if r["kind"] == "local":
            yield (
                r["code"],
                r["photo"]["path"],
                r["photo"]["sha256"],
                r["g"],
                Polygon(*r["shapes"]["before"]),
            )


def cuts(p, g):
    """A deterministic missing corner. The unaffected returns and cover provenance are hidden from inference."""
    a, t, n, d = geom.spans(p)
    seen = set()
    for style in range(3):
        for i in np.argsort(-np.minimum(d, np.roll(d, 1))):
            if i in seen or geom.cross(t[i - 1], t[i]) < 0.965:
                continue
            v = a[i]
            depth = min(d[i - 1] * 0.42, 3.5 / g)
            span = min(d[i] * 0.39, 4 / g)
            if min(depth, span) * g < 1:
                continue
            x, y = -t[i - 1] * depth, t[i] * span
            chain = [v + x]
            if style == 0:
                chain.extend(
                    [
                        v + x + 0.31 * y,
                        v + 0.50 * x + 0.28 * y,
                        v + 0.39 * x + 0.64 * y,
                        v + 0.18 * x + 0.91 * y,
                    ]
                )
            if style == 1:
                chain.append(v + x + y)
            chain.append(v + y)
            q = Polygon(np.vstack((a[:i], chain, a[i + 1 :])))
            if not q.is_valid or not 0.64 < q.area / p.area < 0.999 or (q - p).area > 0.03:
                continue
            seen.add(i)
            yield ["jagged", "step", "chamfer"][style], q
            break


def examples(row):
    raw = Polygon(*row["primary"])
    y = Polygon(*row["full"])
    yield "intact", y, y
    if len(row["parts"]) > 1:
        yield "primary", raw, y
    yield from ((kind, q, y) for kind, q in cuts(y, row["g"]))


def development(role):
    rows = read(LABEL)["rows"]
    if role == "train":
        # Retain earlier spatially disjoint labelled primary/complete pairs.
        from shapely.geometry import shape

        sites = read(OLD / "split.json")["rows"]
        for id_, r in read(OLD / "annotations.json")["rows"].items():
            if not r["eligible"] or r["role"] != "train":
                continue
            s = sites[r["source"]]
            if not (BASE / "sam" / (s["sha"] + ".npz")).exists():
                raise ValueError(id_)
            full = shape(r["full"])
            p = shape(r["primary"])
            if full.geom_type != "Polygon" or p.geom_type != "Polygon":
                continue
            rows.append(
                dict(
                    id="prior-" + id_,
                    src="prior-" + r["source"],
                    role="train",
                    photo=s["photo"],
                    sha=s["sha"],
                    g=s["g"],
                    primary=dump(p),
                    full=dump(full),
                    parts=[0, 1] if full.area - p.area > 60 else [0],
                    confidence=r["confidence"],
                )
            )
    return [r for r in rows if r["role"] == role]


def bind():
    cv2.setNumThreads(1)
    payload = annotations(OUT / "drawings.json", ("train", "calibration"))
    seal(LABEL, payload)
    seal(
        ROOT / "development.json",
        dict(
            payload,
            rows=[
                {**r, "photo": "chips/" + r["src"] + ".png"}
                for r in payload["rows"]
                if r["role"] == "train"
            ],
        ),
    )
    for role in ["train", "calibration"]:
        rows = development(role)
        print(role, len(rows), sum(len(r["parts"]) > 1 for r in rows))


if __name__ == "__main__":
    bind()
