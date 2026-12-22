"""Verify an outer gable end when two diagonal hip proposals cut its ridge short."""

import numpy as np
from shapely.geometry import LineString, Point

from . import roof_fold_junctions as earlier
from .roof_valley_weights import pending


def photographed_cap(image, tip, direction):
    """Intersect the crest with a photographed eave close to its mapped boundary."""
    ray = LineString([tip / image.g, (tip + 5 * direction) / image.g])
    hit = image.roof.boundary.intersection(ray)
    hits = [p for p in getattr(hit, "geoms", [hit]) if p.geom_type == "Point" and not p.is_empty]
    if not hits:
        return None
    limit = min(np.linalg.norm(np.asarray(p.coords[0]) * image.g - tip) for p in hits)
    if not 1.5 <= limit <= 4.6:
        return None
    choices = []
    for q in image.lines:
        u, length = earlier.geometry.unit(q)
        if length < 2.2 or abs(direction @ u) > 0.20:
            continue
        point = earlier.intersect(np.array([tip, tip + direction]), q)
        if point is None or (point - q[0]) @ (point - q[1]) > 0:
            continue
        reach = (point - tip) @ direction
        if 1.45 <= reach <= limit + 0.02 and limit - reach <= 0.55:
            choices.append((abs(limit - reach), -length, reach))
    return float(min(choices)[2]) if choices else None


def hip_pair(lines, ridge, tip, direction, reach, image, protected):
    sides = {}
    n = earlier.geometry.perpendicular(direction)
    for row in lines:
        if row["kind"] != "hip":
            continue
        points = np.asarray(row["points"]) * image.g
        i = np.argmin(np.linalg.norm(points - tip, axis=1))
        shoulder, foot = points[[i, 1 - i]] - tip
        if not (
            np.linalg.norm(shoulder) <= 1.05
            and 0.58 * reach <= foot @ direction <= reach + 0.9
            and 1.35 <= abs(foot @ n) <= 2.6 * reach
            and image.roof.boundary.distance(Point(points[1 - i] / image.g)) * image.g <= 1.05
        ):
            continue
        side = int(np.sign(foot @ n))
        if (
            side in sides
            or row["id"] in protected
            or row.get("source") != "directRoofCrests"
            or row.get("typeSource")
            or row.get("positionSource")
        ):
            return None
        sides[side] = row
    if set(sides) != {-1, 1}:
        return None
    pair = list(sides.values())
    moving = {ridge["id"], *(row["id"] for row in pair)}
    # The clipped tip must be free once the two putative hips go away.
    # Preserve attachments to any other crease, including a human edit.
    extension = LineString([tip, tip + reach * direction])
    for row in lines:
        if row["id"] in moving:
            continue
        q = np.asarray(row["points"]) * image.g
        if (
            np.min(np.linalg.norm(q - tip, axis=1)) < 0.65
            or extension.distance(LineString(q)) < 0.20
        ):
            return None
    return pair


def planar_hip(xyz, points):
    fit = earlier.planes.fit(xyz, points)
    if (
        fit
        and fit.count >= 40
        and fit.residual <= 0.065
        and fit.gain <= 0.018
        and fit.left * fit.right > 0
        and min(abs(fit.left), abs(fit.right)) >= 0.09
        and abs(fit.left - fit.right) <= 0.10
    ):
        return fit.record()
    return None


def survey_end(xyz, inward, section, reach):
    span = earlier.spans.measured_span(xyz, inward)
    if span is None or span.bounds[0] > -reach + 0.20:
        return None
    measured = span.states[(span.stations < 0) & (span.stations >= -reach)]
    if np.count_nonzero(measured == 1) < 5 or (measured == 0).any():
        return None
    # Fit only the extension as a second test. A real hip end falls away here.
    fit = earlier.planes.fit(xyz, section, width=1.4, search=0.80)
    if not (
        earlier.planes.crest(fit, 0.075)
        and abs(fit.grade) <= 0.065
        and abs(fit.offset) <= 0.80
        and abs(fit.offset - span.facets.offset) <= 0.33
    ):
        return None
    return dict(
        extensionFaces=fit.record(),
        crestBeyondTipM=round(-span.bounds[0], 3),
        supportedStations=int(np.count_nonzero(measured == 1)),
    )


def complete(layer, image, xyz):
    lines = {r["id"]: r for r in layer["lines"]}
    apexes = {a["id"]: a for a in layer["apexes"]}
    if len(lines) != len(layer["lines"]) or len(apexes) != len(layer["apexes"]):
        return {**layer, "gableEndEdits": []}
    protected = pending(layer)
    for edit in layer.get("junctionEdits", []):
        protected.update(r["after"]["id"] for r in edit.get("lines", []) if r.get("after"))
    edits = []
    for join in layer["gableAbutments"]:
        if join["evidence"] != "aerial_and_heights":
            continue
        centre = np.mean(join["visibleJoinPoints"], axis=0) * image.g
        for ident in join["ridges"]:
            row = lines[ident]
            if (
                row.get("source") not in {"directRoofCrests", "steppedWingRidge"}
                or ident in protected
                or row.get("typeSource")
            ):
                continue
            p = np.asarray(row["points"]) * image.g
            outer = int(np.argmax(np.linalg.norm(p - centre, axis=1)))
            tip = p[outer]
            direction, _ = earlier.geometry.unit(p[[1 - outer, outer]])
            reach = photographed_cap(image, tip, direction)
            if reach is None:
                continue
            pair = hip_pair(lines.values(), row, tip, direction, reach, image, protected)
            if pair is None:
                continue
            hip_fits = [planar_hip(xyz, np.asarray(h["points"]) * image.g) for h in pair]
            new_tip = tip + reach * direction
            if not all(hip_fits) or not image.roof.buffer(0.02 / image.g).covers(
                LineString([p[1 - outer] / image.g, new_tip / image.g])
            ):
                continue
            proof = survey_end(xyz, p[[outer, 1 - outer]], np.array([new_tip, tip]), reach)
            if proof is None:
                continue
            nearby = [
                a
                for a in apexes.values()
                if np.linalg.norm(np.asarray(a["point"]) * image.g - tip) < 0.55
            ]
            if len(nearby) > 1 or any(
                a.get("source") not in (None, "directRoofCrests") for a in nearby
            ):
                continue
            extension = LineString([tip, new_tip])
            if any(
                a not in nearby
                and extension.distance(Point(np.asarray(a["point"]) * image.g)) < 0.20
                for a in apexes.values()
            ):
                continue
            coordinates = list(row["points"])
            coordinates[outer] = np.round(new_tip / image.g, 4).tolist()
            ridge = {**row, "points": coordinates, "endSource": "surveyedGableEnd"}
            relocated = [dict(before=a, after={**a, "point": coordinates[outer]}) for a in nearby]
            lines[ident] = ridge
            for h in pair:
                del lines[h["id"]]
            for change in relocated:
                apexes[change["after"]["id"]] = change["after"]
            edits.append(
                dict(
                    ridgeBefore=row,
                    ridgeAfter=ridge,
                    apexes=relocated,
                    extensionM=round(reach, 4),
                    survey=proof,
                    removedHips=[dict(line=h, fit=f) for h, f in zip(pair, hip_fits, strict=True)],
                )
            )
    return {
        **layer,
        "lines": list(lines.values()),
        "apexes": list(apexes.values()),
        "gableEndEdits": edits,
    }
