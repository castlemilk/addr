"""Choose a review drawing on the native overhead image. No label or scene writes.

Pixels are centre-based, positive y down. A registration is the translation already
applied to the supplied map ring, in pixels. Search shifts and edge slips are metres.
"""

import numpy as np
from shapely import Polygon, union_all
from shapely.affinity import translate

from . import roof_eave_evidence as eaves
from . import roof_photo_alignment as photo
from .roof_eave_displacement import scope

OUTER = 5.5
START_RADIUS = 3.7
STARTS = 16
SEPARATION = 0.45
MIN_SHIFT = 0.70  # The two 35 cm tolerance bands must not overlap.


def centres():
    theta = np.arange(STARTS) * (2 * np.pi / STARTS)
    return START_RADIUS * np.column_stack((np.cos(theta), np.sin(theta)))


def result(status, reason, proposal=None, **facts):
    return dict(
        status=status,
        reason=reason,
        proposal=list(map(list, proposal.exterior.coords)) if proposal is not None else None,
        **facts,
    )


def valid_photo(rgb, g):
    return (
        isinstance(rgb, np.ndarray)
        and rgb.ndim == 3
        and rgb.shape[2] == 3
        and rgb.dtype == np.uint8
        and min(rgb.shape[:2]) >= 12
        and isinstance(g, (int, float, np.number))
        and np.isfinite(g)
        and 0.025 <= g <= 0.30
    )


def assess_at(frame, rgb, g, offset):
    return photo.inspect(photo.scan(rgb, g, *frame, offset), *frame[1:])


def whole(frame, rgb, g, start, original, threshold, wide):
    """Test the inverse registration before the wider sweep. Require both halves
    to agree, and compare the fit with the best single-edge drawing.
    """
    xy, n, lens = frame
    sources = [("submitted", np.zeros(2))]
    if original is not None and np.linalg.norm(original) > 0.6:
        sources.append(("source", original))
    proposals = []

    def scout(origin, seed):
        # Do not extend border pixels into missing search strips.
        if eaves.frame(Polygon(xy + seed / g), g, rgb.shape) is None:
            return
        profiles = photo.scan(rgb, g, *frame, seed)
        local, margin, spread = photo.search(profiles, n, lens)
        d = seed + local
        dist = np.linalg.norm(d)
        if (
            not MIN_SHIFT < dist < OUTER
            or spread > 0.5
            or margin <= 0.02
            or np.linalg.norm(local) >= photo.WINDOW - 0.05
        ):
            return
        q = Polygon(xy + d / g)
        if eaves.frame(q, g, rgb.shape) is None:
            return
        fit = assess_at(frame, rgb, g, d)
        if (
            not fit["opposed"]
            or fit["sides"] != 4
            or fit["support"] < 0.56
            or fit["support"] <= max(start["support"] + 0.15, threshold + 0.04)
        ):
            return
        # Either a pair of displaced eaves agrees on the same vector, or a
        # large displacement improves opposing faces at the destination.
        aligned = (
            (abs(start["off"]) > 0.4) & (abs(n @ d - start["off"]) < 0.5) & (start["peak"] > 0.34)
        )
        improves = fit["profile"] - start["profile"] > 0.09
        if not (aligned & np.roll(aligned, 2)).any() and not (
            dist >= 2.45 and (improves & np.roll(improves, 2)).any()
        ):
            return
        proposals.append((d, fit["support"], origin, q))

    for source, seed in sources:
        scout(source, seed)
    if wide and (start["sides"] <= 2 or any(np.linalg.norm(x[0]) >= 2.45 for x in proposals)):
        for seed in centres():
            scout("wide", seed)
    if not proposals:
        return None
    d, best, _, q = max(proposals, key=lambda x: x[1])
    agree = {
        k: int(sum(o == k and np.linalg.norm(h - d) < SEPARATION for h, _, o, _ in proposals))
        for k in ("submitted", "source", "wide")
    }
    rival = any(
        np.linalg.norm(h - d) > 0.7 and best - support < 0.08 for h, support, _, _ in proposals
    )
    if rival or (np.linalg.norm(d) >= 2.45 and agree["wide"] < 2):
        return result("review", "competing or unconfirmed whole shift", votes=agree)
    return result(
        "offset",
        "opposing eaves agree at destination",
        q,
        shift=d.round(4).tolist(),
        votes=agree,
        support=round(best, 4),
    )


def side(frame, rgb, g, start):
    """Try a small slip on the only weak side. Demand both ends, three anchors
    and an unchanged opposite side to avoid stretching a misplaced footprint."""
    if start["sides"] != 3:
        return None
    i = int(np.argmin(start["ok"]))
    d = start["off"][i]
    ends = start["blocks"][i]
    if (
        not 0.29 <= abs(d) <= 0.51
        or start["profile"][i] > 0.2
        or start["peak"][i] - start["profile"][i] < 0.45
        or ends.min() < 0.53
        or abs(start["off"][(i + 2) % 4]) > 0.21
    ):
        return None
    q = eaves.slide(frame, g, i, d)
    candidate = eaves.frame(q, g, rgb.shape)
    if candidate is None:
        return None
    fit = assess_at(candidate, rgb, g, np.zeros(2))
    if not fit["opposed"] or fit["support"] < start["support"] + 0.06:
        return None
    return result(
        "edge_fit", "one weak side with two supported ends", q, edge=i, move=round(float(d), 3)
    )


def route(p, rgb, g, near, *, prior=None, registration_px=None, wide=True):
    """Run after an alignment suggestion. None means no neighbour assessment.
    [] explicitly means the surrounding map was checked and was empty.
    """
    if not valid_photo(rgb, g):
        return result("unavailable", "invalid aerial or scale")
    frame = eaves.frame(p, g, rgb.shape)
    if frame is None:
        return result("review", "complex or clipped outline")
    if near is None:
        return result("review", "neighbour evidence missing")
    near = list(near)
    if any(
        not q.is_valid or q.is_empty or q.geom_type not in ("Polygon", "MultiPolygon")
        for q in near
    ):
        return result("review", "invalid neighbour geometry")
    original = None
    if registration_px is not None:
        original = -np.asarray(registration_px, dtype=float) * g
        if (
            original.shape != (2,)
            or not np.isfinite(original).all()
            or np.linalg.norm(original) > OUTER
        ):
            return result("unavailable", "unverified registration")
    exclusions = union_all(near)
    if scope(p, near, g)["adjoining"] or p.intersection(exclusions).area * g * g > 1:
        return result("review", "shared boundary or existing overlap")
    if original is not None:
        exclusions = exclusions.union(translate(exclusions, *(original / g)))

    def checked(a):
        if a.get("proposal") is None:
            return a
        q = Polygon(a["proposal"])
        if eaves.frame(q, g, rgb.shape) is None:
            return result("review", "clipped or invalid proposal")
        added = q.difference(p).intersection(exclusions).area * g * g
        if added > 0.01:
            return result("review", "neighbour conflict", blockedM2=round(added, 3))
        return a

    if prior is None:
        prior = photo.assess(rgb, p, g)
    base = result(prior["status"], prior["reason"])
    if prior["proposal"] is not None:
        base = checked(dict(base, proposal=prior["proposal"]))
    if base["status"] == "offset" or base["reason"] == "neighbour conflict":
        return base
    start = assess_at(frame, rgb, g, np.zeros(2))
    threshold = start["support"]
    if base["proposal"]:
        q = Polygon(base["proposal"])
        fit = assess_at(eaves.frame(q, g, rgb.shape), rgb, g, np.zeros(2))
        # In particular, avoid growing a roof to a bright path outside its end.
        if q.area > p.area:
            xy, n, _ = frame
            moves = ((np.asarray(q.exterior.coords) @ n.T).max(0) - (xy[:-1] * n).sum(1)) * g
            i = int(moves.argmax())
            off_peak = abs(start["off"][i] - moves[i]) > 0.4
            if moves[i] > MIN_SHIFT and (
                fit["sides"] < 4 or (off_peak and fit["profile"][i] < 0.55)
            ):
                base = result("review", "unconfirmed outward extension")
        if base["proposal"]:
            threshold = max(threshold, fit["support"])
    if start["opposed"]:
        return base
    shift = whole(frame, rgb, g, start, original, threshold, wide)
    if shift is not None:
        return checked(shift)
    if base["proposal"]:
        return base
    if sum(abs(x) >= 0.3 for x in prior.get("expected", [])) > 1:
        return base
    candidate = side(frame, rgb, g, start)
    if candidate is None:
        return base
    safe = checked(candidate)
    if safe["proposal"] is None:
        return safe
    # A short offset can be a gutter, a wall or a true lip. Do not let a
    # high-contrast strip alone replace a registered edge.
    return result(
        "review",
        "small edge requires confirmation",
        alternative=safe["proposal"],
        edge=safe["edge"],
        move=safe["move"],
    )
