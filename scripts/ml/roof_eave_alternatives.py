"""Compare local eave alternatives. Only propose a drawing for visual review."""

import numpy as np
from shapely import Polygon

from . import roof_eave_evidence as edges
from . import roof_photo_alignment as pixel
from .roof_oblique_eaves import samples

RULE_VERSION = 1


def displacement(frame, polygon, g):
    """Outward moves are positive. Support distances do not depend on corner numbering."""
    xy, n, _ = frame
    coords = np.asarray(polygon.exterior.coords)
    return ((coords @ n.T).max(0) - (xy[:-1] * n).sum(1)) * g


def returns(rgb, frame, i, d, g):
    # Check the two short returns independently. At a false parallel shadow the
    # corners often continue well beyond the physical end of the material.
    xy, n, _ = frame
    ends = np.asarray(edges.slide(frame, g, i, d).exterior.coords)[[i, i + 1]]
    tangent = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    across = np.arange(-8, 9) * 0.1
    along = np.arange(-6, 7) * 0.1
    grid = (
        ends[:, None, None, :]
        + (
            tangent[None, None, None, :]
            * np.array([1, -1])[:, None, None, None]
            * along[None, :, None, None]
            + n[i] * across[None, None, :, None]
        )
        / g
    )
    v = samples(rgb, grid).astype("f4")
    # Contrast on the returning wall should peak up to the new corner.
    cross = np.linalg.norm(v[:, 8:11] - v[:, 2:5][:, ::-1], axis=-1).mean(1).clip(0, 120)
    inside = cross[:, :7].mean(1)
    outside = cross[:, 10:].mean(1)
    # Difference along the proposed lip at the ends less than 60 cm from each corner.
    face = np.linalg.norm(v[:, 8:12, 10:13] - v[:, 8:12, 4:7], axis=-1).mean((1, 2))
    return [
        min(inside),
        max(inside),
        min(outside),
        max(outside),
        min(inside - outside),
        max(inside - outside),
        min(face),
        max(face),
    ]


def profile(raw, i, d):
    j = int(round(30 + 10 * d))
    return raw[i, :, j - 1 : j + 2].max(1)


def features(frame, rgb, g, raw, before, i, d, actions):
    old = profile(raw, i, 0.0)
    new = profile(raw, i, d)
    mode = actions["combined"]
    photo = actions["colour"]
    drift = photo["expected"][i]
    proposed = mode["expected"][i]
    span = mode["span"][i]
    height = span is not None
    peak = before["off"][i]
    pos = (i + 2) % 4
    ends = new[[0, 3]]
    x = [
        abs(d),
        np.sign(d),
        abs(d - drift),
        abs(d - proposed),
        abs(d - peak),
        photo["strength"][i],
        photo["current"][i],
        mode["strength"][i],
        mode["current"][i],
        abs(drift + photo["expected"][pos]),
        abs(photo["expected"][pos]),
        float(height),
        abs(span - d) if height else 0.0,
        abs(span) if height else 0.0,
        before["profile"][i],
        before["profile"][pos],
        before["margin"][i],
        before["peak"][i],
        old.min(),
        old.mean(),
        old.max(),
        new.min(),
        new.mean(),
        new.max(),
        ends.min(),
        ends.mean(),
        (new - old).mean(),
        (new - old).min(),
        *returns(rgb, frame, i, d, g),
        *returns(rgb, frame, i, 0.0, g),
    ]
    return np.array(x, dtype="f4")


def options(p, rgb, g, near, actions):
    """Use all previous shift decisions unchanged. Only offer local alternatives."""
    old = actions["parent"]
    trial = actions["review"]
    if trial["status"] == "offset" or trial["reason"] == "neighbour conflict":
        return []
    if near is None or any("expected" not in actions[k] for k in ("colour", "combined")):
        return []
    frame = edges.frame(p, g, rgb.shape)
    if frame is None:
        return []
    raw = pixel.scan(rgb, g, *frame, np.zeros(2))
    before = pixel.inspect(raw, *frame[1:])
    candidates = []
    for label, out in (("prior", old), ("trial", trial)):
        if out["status"] != "edge_fit" or not out["proposal"]:
            continue
        q = Polygon(out["proposal"])
        change = displacement(frame, q, g)
        i = int(abs(change).argmax())
        if (abs(change) > 0.04).sum() != 1:
            continue
        candidates.append((label, i, float(change[i]), q))
    # Short offsets could have a clear endpoint while falling under the old
    # minimum. Never grow two sides to force a rectangle around a corner.
    for i, d in enumerate(before["off"]):
        if not 0.29 <= abs(d) <= 0.71 or before["peak"][i] < 0.35:
            continue
        if np.delete(before["ok"], i).sum() < 3:
            continue
        if any(j == i and abs(d - off) < 0.16 for _, j, off, _ in candidates):
            continue
        candidates.append(("small", i, float(d), edges.slide(frame, g, i, d)))
    final = []
    for source, i, d, q in candidates:
        if abs(d) > 1.81 or edges.frame(q, g, rgb.shape) is None:
            continue
        if any(q.difference(p).intersection(b).area * g * g > 0.01 for b in near):
            continue
        x = features(frame, rgb, g, raw, before, i, d, actions)
        final.append(
            dict(
                source=source,
                edge=i,
                move=round(d, 3),
                x=x,
                proposal=np.asarray(q.exterior.coords).tolist(),
            )
        )
    return final
