"""An explicit, post-judgement review on two roofs. Never import into model code."""

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import assess_eave_context as assessment
from . import judge_eave_context as first
from . import judge_level_contours as judge
from . import offer_eave_context as offer
from .data_level_contours import dump
from .reserve_eave_context import INPUT, OUT, confirm, files, read, seal

DRAFTS = OUT / "agent-drafts.json"


def meet(a, b, c, d):
    t, u = np.linalg.solve(np.column_stack((b - a, c - d)), c - a)
    return a + (b - a) * t


def through_tree(before, selected):
    """Continue the fitted side until it meets the visible short-end return."""
    points = np.array(before[0][:-1])
    mid = points[:, 1].mean()
    start = points[points[:, 1] < mid]
    end = points[points[:, 1] > mid]
    left = start[np.argmin(start[:, 0])]
    bottom = end[np.argmax(end[:, 1])]
    edge = end[np.argmax(end[:, 0])]
    new = np.array(selected[0][:-1])
    hi = new[np.argmin(new[:, 1])]
    lo = new[np.argmax(new[:, 0])]
    if np.linalg.norm(np.array([hi - lo])) < 25:
        raise ValueError("Short side")
    tip = meet(hi, lo, bottom, edge)
    return Polygon([left, hi, tip, bottom])


def along_eave(before, marks, offset, g):
    """In one local image strip only, hold the cross-span coordinates and project the two ends."""
    a, b = np.array(marks) - np.array(offset) / g
    if abs(b[0] - a[0]) < 1:
        raise ValueError("Wrong orientation")
    v = np.array(before[0][:-1])
    for z in v[:2]:
        z[1] = a[1] + (z[0] - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
    return Polygon(v)


def main():
    confirm(read(assessment.RESULT)["files"])
    packet = read(INPUT)
    rows = packet["rows"]
    pred = read(first.pred.PRED)
    refs = read(first.ITEMS)
    marks = OUT.parent / "eave-pivots/photo-check.json"
    alignment = OUT.parent / "eave-pivots/alignment.json"
    assert read(marks)["source"] == packet["photos"]["235"]["sha"]
    parts = {
        "235": [
            ("Pitched roof", [[165, 277], [193, 228], [224, 174], [299, 218], [242, 318]]),
            ("Solar section", [[163, 211], [193, 156], [224, 174], [193, 228]]),
            ("White cover", [[188, 318], [200, 296], [241, 321], [230, 342]]),
            ("Separate upper cover", [[242, 171], [254, 151], [296, 171], [284, 193]]),
        ],
        "217": [
            ("Narrow white roof", [[142, 164], [163, 161], [174, 220], [152, 224]]),
            (
                "Adjoining brown roof",
                [[94, 175], [142, 164], [152, 224], [172, 221], [174, 227], [121, 242]],
            ),
            ("Separate lower cover", [[126, 246], [179, 230], [194, 284], [142, 299]]),
        ],
    }
    reports = {}
    for k, regions in parts.items():
        r = rows[k]
        g = r["g"]
        start = r["start"]
        if k == "235":
            shift = read(alignment)["estimate"]
            p = along_eave(start, read(marks)["points"], shift, g)
            note = "Use the earlier off-roof landmark displacement only at the eave by the bin. Retain four remote corners. The solar section stays in the combined footprint. The white lower cover remains separate. The upper-right side is uncertain."
        else:
            shift = pred[k]["alignment"]["shiftM"]
            p = through_tree(start, pred[k]["first"])
            note = "The narrow white surface has a continuous straight side under the foliage. The visible lower return and the projected side meet at one corner. The brown roof and the lower white cover stay separate. Use and ownership are unresolved."
        if not p.is_valid:
            raise ValueError("Review polygon")
        near = offer.others(rows, r)
        shape = dump(p)
        m = judge.score(dict(before=start, draft=shape), refs[k]["reference"], g, near)
        print(k, m["draft"])
        tracing = Polygon(regions[0][1])
        registered = translate(p, *(np.asarray(shift) / g))
        for _, part in regions:
            if not Polygon(part).is_valid:
                raise ValueError(part)
        reports[k] = dict(
            sha=packet["photos"][k]["sha"],
            mapDraft=shape,
            comparison=m,
            localShiftM=shift,
            layers=[dict(role=name, shape=dump(Polygon(poly))) for name, poly in regions],
            note=note,
            confidence="medium",
            reviewOnly=True,
        )
        if k == "217":
            reports[k]["visibleOverlap"] = first.overlap(registered, tracing)
    seal(
        DRAFTS,
        dict(
            source="Vicmap. Map coordinates and separate native pixel layers. Earlier cross-capture estimate for the 235 eave only.",
            revision=1,
            author="AI after inspection of the edits",
            training=False,
            automatic=False,
            rows=reports,
            files=files(__file__, marks, alignment, first.pred.PRED, INPUT, assessment.RESULT),
        ),
    )


if __name__ == "__main__":
    main()
