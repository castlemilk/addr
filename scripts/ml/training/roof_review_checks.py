"""Score post-review alternatives separately from model trials and human approvals."""

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .roof_redraw import OUT, source, vic, write


def footprint(row, meta):
    """Project the source photo, using just its metadata, into the Vicmap review frame."""
    frame = vic.frame(row["scene"], meta["base"]["modelSignature"], row["frame"])
    width, height = frame["image_width"], frame["image_height"]
    corners = [[0, 0], [width, 0], [width, height], [0, height]]
    return Polygon(vic.world(corners, frame) - row["bounds"][:2])


def agreement(shape, reference, metres_per_pixel):
    unit = metres_per_pixel**2
    return {
        "iou": shape.intersection(reference).area / shape.union(reference).area,
        "excessM2": shape.difference(reference).area * unit,
        "missingM2": reference.difference(shape).area * unit,
    }


def compare(row, edit, proposed, parts, frame, changed):
    original = Polygon(row["annotations"][0]["ring"])
    main = Polygon(proposed["ring"])
    total = unary_union([main, *[Polygon(part["ring"]) for part in parts]])
    if not original.is_valid or not main.is_valid or not edit.intersects(frame):
        raise ValueError(f"Invalid roof or frame for {row['id']}")
    shapes = dict(
        before=original, main=main, includingCovers=total, retained=main if changed else original
    )
    return {
        "number": row["n"],
        "id": row["id"],
        "decision": "revised" if changed else "hold",
        "raw": {name: agreement(p, edit, row["g"]) for name, p in shapes.items()},
        "insidePhoto": {
            name: agreement(p.intersection(frame), edit.intersection(frame), row["g"])
            for name, p in shapes.items()
        },
        "outsidePhotoM2": original.difference(frame).area * row["g"] ** 2,
    }


def save_checks(rows):
    if not rows:
        return

    def summarize(items, field):
        return {
            version: {
                "meanOverlap": float(np.mean([r[field][version]["iou"] for r in items])),
                "excessM2": sum(r[field][version]["excessM2"] for r in items),
                "missingM2": sum(r[field][version]["missingM2"] for r in items),
            }
            for version in ("before", "main", "includingCovers", "retained")
        }

    limited = [v for v in rows if v["outsidePhotoM2"] > 0.01]
    write(
        OUT / "canopy-comparison.json",
        dict(
            reviewOnly=True,
            selection="Targeted visual rechecks. Main and includingCovers include every proposal. Retained reflects review after comparison.",
            count=len(rows),
            all=summarize(rows, "raw"),
            limitedCount=len(limited),
            limited=summarize(limited, "insidePhoto") if limited else None,
            cases=rows,
        ),
    )


def corner_flags(ring, bgr, offset, scale):
    """Find clipped corners and notches near foliage. Never complete them automatically.

    The old and proposed rings stay in source pixels. A flag requires two
    perpendicular support lines, an outward intersection, a clean local addition
    and vegetation in the added strip. A lawn may also trigger this test.
    """
    import cv2

    p = np.asarray(ring, float)
    roof = Polygon(p)
    h, w = bgr.shape[:2]
    flags = []
    for cut in (2, 3):
        if len(p) < cut + 2:
            continue
        for i in range(len(p)):
            idx = np.roll(np.arange(len(p)), -i)
            pts = p[idx]
            a, b = pts[0], pts[cut - 1]
            u, v = a - pts[-1], b - pts[cut]
            lengths = np.linalg.norm([u, v], axis=1)
            if lengths.min() * scale < 1.2:
                continue
            u, v = u / lengths[0], v / lengths[1]
            if abs(u @ v) > np.sin(np.radians(12)):
                continue
            run = np.linalg.solve(np.column_stack([u, -v]), b - a)
            if run.min() * scale < 0.35 or run.max() * scale > 10:
                continue
            tip = a + u * run[0]
            patch = Polygon([*pts[:cut], tip])
            if not patch.is_valid or patch.area * scale**2 < 0.75:
                continue
            if cut == 3 and patch.area < 0.75 * np.prod(run):
                continue
            if patch.intersection(roof).area > 1e-6 or not Polygon([tip, *pts[cut:]]).is_valid:
                continue
            uv = np.rint(np.array([*pts[:cut], tip]) + offset).astype(np.int32)
            x, y = uv.min(axis=0)
            xx, yy = uv.max(axis=0) + 1
            if x < 0 or y < 0 or xx > w or yy > h:
                continue
            mask = cv2.fillPoly(np.zeros((yy - y, xx - x), np.uint8), [uv - uv.min(axis=0)], 1)
            rgb = bgr[y:yy, x:xx][mask.astype(bool)].astype(np.int16)
            blue, green, red = rgb.T
            leafy = (
                (green > 25)
                & (green - red >= 5)
                & (green - blue >= 6)
                & (2 * green - red - blue >= 20)
            )
            fraction = float(leafy.mean())
            if fraction < 0.35:
                continue
            flags.append(
                dict(
                    vertices=idx[:cut].tolist(),
                    corner=tip.round(3).tolist(),
                    greenFraction=round(fraction, 3),
                    addedM2=round(patch.area * scale**2, 2),
                )
            )
    return flags


def screen_corners(row, annotations, reference):
    """Compare one possible extension at a time without using a label to find it."""
    if not annotations:
        return []
    image, offset = source(row, True)
    results = []
    for j, a in enumerate(annotations):
        ring = a["ring"]
        for flag in corner_flags(ring, image, offset, row["g"]):
            indices = flag["vertices"]
            patch = [*[ring[k] for k in indices], flag["corner"]]
            flag.update(index=j, patch=patch)
            if reference is not None and len(annotations) == 1:
                shape = Polygon(ring)
                filled = shape.union(Polygon(patch))
                flag.update(
                    before=agreement(shape, reference, row["g"]),
                    filled=agreement(filled, reference, row["g"]),
                )
            results.append(flag)
    return results


def save_screen(display):
    rows = [
        dict(
            number=r["n"], id=r["key"], scope=r["scope"], rechecked=r["followup"], flags=r["flags"]
        )
        for r in display
        if r["flags"]
    ]
    write(
        OUT / "canopy-screen.json",
        dict(
            reviewOnly=True,
            basis="Reviewed outlines before the second aerial follow-ups. Each corner is tested independently. No automatic edits.",
            records=sum(bool(r["final"]) for r in display),
            outlines=sum(len(r["final"]) for r in display),
            flaggedRecords=len(rows),
            corners=sum(len(r["flags"]) for r in rows),
            cases=rows,
        ),
    )
