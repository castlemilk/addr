"""Revisit an existing return and repair only an anchored corner. No map identifiers."""

import numpy as np
from shapely import LineString, Point, Polygon

from .. import roof_eave_height as photo
from .. import roof_eave_ownership as edges
from ..roof_eave_layers import ccw
from ..roof_eave_routing import valid_photo


def traces(im, g, arcs, heads):
    return photo.probabilities(photo.signals(im, arcs, g), heads)


def canopy(im, c, g):
    yy, xx = np.mgrid[-0.7:0.71:0.14, -0.7:0.71:0.14]
    pixels = photo.sample(im, c + np.stack([xx, yy], axis=-1) / g)
    vegetation = (pixels[:, :, 1] - pixels[:, :, 0] > 0.018) & (
        pixels[:, :, 1] - pixels[:, :, 2] > 0.025
    )
    return float(vegetation.mean()), float(pixels.mean())


def anchored(p, im, g, guide, heads):
    # Recover a single corner from two long incident directions. The older
    # contour may corroborate the vertex but cannot replace the other sides.
    results = []
    support = (
        guide is not None
        and guide.is_valid
        and not guide.interiors
        and len(guide.exterior.coords) == 5
        and p.difference(guide).area * g * g < 0.01
    )
    for e in edges.edits(p, im, g):
        if e.kind != "corner" or e.cut > 0.01 or not 0.55 <= e.added <= 4.5:
            continue
        u, v = e.old[1] - e.old[0], e.old[-1] - e.old[-2]
        gap = e.new[1]
        if (
            min(photo.mag(u), photo.mag(v)) * g < 1.15
            or abs(photo.unit(u) @ photo.unit(v)) > 0.36
        ):
            continue
        if min(photo.mag(e.old[1] - gap), photo.mag(e.old[-2] - gap)) * g < 0.25:
            continue
        veg, brightness = canopy(im, gap, g)
        x = traces(im, g, [[e.old[1], e.old[-2]], [e.old[0], gap], [gap, e.old[-1]]], heads)
        score = dict(
            vegetation=round(veg, 3), light=round(brightness, 3), probe=x.round(4).tolist()
        )
        if support:
            pts = ccw(guide)
            j = np.argmin(photo.mag(pts - gap))
            if (
                photo.mag(pts[j] - gap) * g <= 0.55
                and min(x[1:, 1]) > 0.25
                and max(x[1:, 1]) > 0.6
                and e.added < 0.08 * p.area * g * g
            ):
                out = ccw(e.shape)
                out[np.argmin(photo.mag(out - gap))] = pts[j]
                q = Polygon(out)
                if (
                    q.is_valid
                    and p.difference(q).area * g * g < 0.01
                    and q.difference(guide).area * g * g < 0.01
                ):
                    # Several collinear flanks can lead to the same vertex.
                    # Keep the smallest displacement for a shared source corner.
                    score["corner"] = int(j)
                    others = [r for r in results if r[2].get("corner") == j]
                    if not others or others[0][1].area > q.area:
                        results = [r for r in results if r[2].get("corner") != j]
                        results.append(("anchored vertex", q, score))
                    continue
        # A short blocked view is safe only with long flanking lines, no bright opening
        # or supported boundary across the turn and a narrow, irregular indentation.
        chain = e.old[1:-1]
        flank = min(photo.mag(u), photo.mag(v)) * g
        residual = photo.mag(chain - gap).max() * g
        if (
            veg > 0.68
            and brightness < 0.4
            and flank > 3
            and len(chain) >= 3
            and residual < 5
            and max(x[0, :2]) < 0.25
            and max(x[1:, 1]) < 0.45
            and np.min(photo.mag(np.diff(chain, axis=0))) * g < 0.3
        ):
            results.append(("canopy corner", e.shape, score))
    if results and all(
        results[0][1].symmetric_difference(o[1]).area * g * g < 0.12 for o in results
    ):
        return results[0]
    return None


def extend(p, im, g, evidence, guide, heads):
    if not evidence or not p.equals_exact(Polygon(evidence["outline"]), 1e-4):
        return None
    patch = np.array(evidence["patch"][:4])
    starts = []
    if evidence["path"] == "turn":
        starts.append((patch[1:3], True))
    elif evidence["path"] == "bay":
        starts.extend([(patch[2:4], False), (patch[:2], False)])
    candidates = []
    for beam, strip in starts:
        u = photo.unit(beam[1] - beam[0])
        v = u[::-1] * [1, -1]
        width = photo.mag(beam[1] - beam[0]) * g
        if not 1.5 < width < 12:
            continue
        travel = np.arange(0, min(16, 3 * width), 0.20)
        lines = beam + travel[:, None, None] * v / g
        ok = ((lines > 1.9 / g) & (lines < np.array(im.shape[1::-1]) - 1.9 / g)).all((1, 2))
        n = int(np.cumprod(ok).sum())
        if n < 5:
            continue
        z = traces(im, g, lines[:n], heads)
        if z[0, 0] > 0.10 or z[0, 1] > 0.35 or z[0, 2] < 0.52:
            continue
        # One-sided evidence supports a minimum extent, not a final height boundary.
        # Show the photometric stop as a separate proposal. Cap the tentative run
        # at one supported section width whenever the other side widens out.
        route = "bounded run"
        stop = None
        if strip:
            ends = np.flatnonzero((z[:, 1] > 0.67) & (z[:, 2] < 0.4) & (travel[:n] > 0.8))
            if not len(ends):
                continue
            j = int(ends[0])
            stop = float(travel[j])
            # Samples right beside a terminal edge already see beyond it.
            body = z[: j - 2]
            if np.quantile(body[:, 2], 0.15) < 0.66 or np.max(body[:, 0]) > 0.20:
                continue
            dist = min(stop, width)
        else:
            if guide is None or not guide.is_valid:
                continue
            # Use the supported reach of the first unedited contour behind
            # the obstruction, in the same frame as the original suggestion.
            runs = []
            for t in np.linspace(0.1, 0.9, 13):
                start = beam[0] + (beam[1] - beam[0]) * t
                ray = LineString([start, start + v * width / g])
                part = ray.intersection(guide)
                if (
                    isinstance(part, LineString)
                    and not part.is_empty
                    and part.distance(Point(start)) * g < 0.02
                ):
                    runs.append(part.length * g)
            if len(runs) < 3:
                continue
            dist = float(np.quantile(runs, 0.8))
            if not 0.55 < dist < width * 0.85 or dist >= travel[n - 1]:
                continue
            j = int(np.ceil(dist / 0.2))
            if np.min(z[:j, 2]) < 0.50 or np.max(z[:j, 0]) > 0.15 or np.max(z[:j, 1]) > 0.36:
                continue
            route = "supported run"

        def add(d, beam=beam, v=v, width=width):
            new = ccw(p)
            for pt in beam:
                i = int(np.argmin(photo.mag(new - pt)))
                if photo.mag(new[i] - pt) > 1e-4:
                    return None
                new[i] += v * d / g
            q = Polygon(new)
            if not q.is_valid or not q.exterior.is_ccw or p.difference(q).area * g * g > 0.01:
                return None
            if abs(q.difference(p).area * g * g - d * width) > 0.02:
                return None
            return q

        q = add(dist)
        if q is None:
            continue
        detail = dict(
            width=float(width),
            distance=dist,
            stop=stop,
            initial=z[0].round(4).tolist(),
            inside=float(np.min(z[:j, 2])),
        )
        if stop and stop > dist:
            end = add(stop)
            if end is not None:
                detail["long"] = list(end.exterior.coords)
        candidates.append((route, q, detail))
    if len(candidates) == 1:
        return candidates[0]


def propose(p, im, g, near, heads, *, guide=None, evidence=None, protected=False):
    if (
        protected
        or not valid_photo(im, g)
        or not isinstance(p, Polygon)
        or not p.is_valid
        or p.is_empty
        or p.interiors
        or near is None
    ):
        return dict(route="protected")
    decision = extend(p, im, g, evidence, guide, heads) or anchored(p, im, g, guide, heads)
    if not decision:
        return dict(route="unchanged")
    route, q, details = decision
    chosen, why = edges.contact(p, q, g, near)
    if chosen is None or not chosen.equals(q):
        return dict(route="blocked", reason=why)
    addition = q.difference(p)
    if p.difference(q).area * g * g > 0.01 or any(
        addition.intersection(z).area * g * g > 1e-6 for z in near
    ):
        raise ValueError("Unsafe local change")
    if "long" in details:
        other = Polygon(details["long"])
        allowed, _ = edges.contact(p, other, g, near)
        if allowed is None or not allowed.equals(other):
            details.pop("long")
    return dict(route=route, full=list(q.exterior.coords), detail=details)
