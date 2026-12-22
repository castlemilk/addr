"""Post-inspection check of optional review variants. Keep frozen results unchanged."""

from contextlib import nullcontext
from pathlib import Path

import cv2
from shapely import from_wkt

from .. import roof_cover_extension as cover
from .. import roof_wall_sections as wall
from . import outer_wall_roofs as outer
from .freeze_join_review import (
    CHIPS,
    DEST,
    OUT,
    SETS,
    G,
    base,
    digest,
    inputs,
    model,
    raster,
    read,
    scores,
    src,
    weights,
    write,
)
from .score_join_review import active, check, measure, targets


def collect(g, w):
    proposals = read(OUT / (g + "-drawings.json"))
    before = base(g)
    additional = {}
    count = 0
    i = 0
    for job, (_, entries, others, _) in zip(src.jobs(g), inputs(DEST / g), strict=True):
        z = None
        for a, (r, j, x, v) in zip(entries, scores(job, w), strict=True):
            uid = a["uid"]
            assert r["uid"] == uid
            k = str(i)
            old = before[i]
            i += 1
            p = from_wkt(a["p"])
            near = others[uid]
            options = model.candidates(p, r["bank"], G, near, x, j, v, old)
            if not options:
                continue
            top = options[0]
            prior = proposals.get(k, {})
            again = (
                cover.agreement(prior.get("earlier"), top) if not prior.get("proposed") else None
            )
            pick = prior.get("proposed") or again or top
            if z is None:
                z = raster(job[-1])
            rgb = cv2.imread(str(CHIPS / (uid + ".png")))[:, :, ::-1].copy()
            grid = wall.grid(rgb, G, z, r["origin"], 0.5)
            result = cover.extend(rgb, grid, G, pick, near)
            count += 1
            if result or again:
                additional[k] = dict(
                    uid=uid,
                    prior=pick,
                    restore=bool(again),
                    option=result,
                    selected=bool(prior.get("proposed")),
                )
    print(g, count, len(additional))
    return dict(inspected=count, cases=additional)


def compare(g, group):
    with outer.active() if g == outer.NAME else nullcontext(), active(g):
        refs = targets(g)
        entries = (a for _, items, _, _ in inputs(DEST / g) for a in items)
        for i, (a, (truth, near)) in enumerate(zip(entries, refs, strict=True)):
            row = group["cases"].get(str(i))
            if row is None:
                continue
            assert a["uid"] == truth["uid"] == row["uid"]
            initial = from_wkt(a["p"])
            ref = from_wkt(truth["reference"])
            prev = row["prior"]
            values = [
                measure(initial, ref, pick, G, near)
                for pick in (None if row["restore"] else prev, row["option"] or prev)
            ]
            row.update(kind=truth["kind"], before=values[0], after=values[1])
            assert not values[1]["neighbour"]
            print(
                g,
                i,
                a["uid"][3:11],
                truth["kind"],
                "same" if row["restore"] else "cover",
                row["selected"],
                *[round(m["iou"] * 100, 2) for m in values],
            )


if __name__ == "__main__":
    check()
    w = weights()
    result = {g: collect(g, w) for g in SETS}
    for g in SETS:
        compare(g, result[g])
    write(
        OUT / "alternatives.json",
        dict(groups=result, code=digest(Path(cover.__file__)), source=digest(OUT / "sealed.json")),
    )
