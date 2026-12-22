"""Review the saved decisions and locate extent failures after scoring. No prediction writes."""

import csv
import json
import os
from collections import Counter
from pathlib import Path

from shapely import Point, Polygon
from shapely.affinity import translate

from . import canopy_eave_intersections as run
from .reserve_eave_intersections import OUT, SPLIT, digest, fresh, read, seal, windows

TEMPLATE = Path(__file__).with_name("review_eave_intersections.html")
STAGES = ("before", "simple", "after", "verified", "final")


def outward(p, y, g):
    # An outer vertex beyond the convex hull cannot be corrected by a superset.
    hull = y.convex_hull
    return max(Point(v).distance(hull) for v in p.exterior.coords) * g


def diagnosis(p, y, g):
    a = outward(p, y, g)
    b = outward(y, p, g)
    far = a > 0.35005
    short = b > 0.35005
    action = ("both" if short else "inward") if far else ("outward" if short else "internal")
    return dict(
        move=action,
        protrusionM=round(a, 5),
        shortfallM=round(b, 5),
        beyondHull=far,
        missingExtent=short,
    )


def make():
    final = read(run.SCORE)
    if (
        digest(run.ITEMS) != final["items"]
        or digest(run.LOCK) != final["lock"]
        or run.signature() != read(run.LOCK)["files"]
    ):
        raise ValueError("Unverified predictions")
    src = {w["id"]: w for w in read(windows.WINDOWS) + read(fresh.EXT)}
    target = read(OUT / "comparison.json")["target"]
    assert set(target) == set(read(SPLIT)["targets"])
    choices = {z["key"]: z["opts"] for z in read(run.s.HOLD)["rows"]}
    peers = read(run.stage.first.PRED)["archive"]
    table = {}
    diagnostics = {}
    meta = []
    rows = read(run.ITEMS)
    for k, row in rows.items():
        if row["group"] in ("intact", "damaged"):
            continue
        w = src[k]
        if digest(w["photo"]) != w["sha"]:
            raise ValueError(k)
        scores = row["values"]
        values = {s: scores[s] for s in STAGES}
        drawings = {s: row["drawings"][s] for s in STAGES}
        before, after = values["before"], values["final"]
        pred = Polygon(*drawings["final"])
        truth = Polygon(*row["truth"])
        partial = target.get(k, {})
        dis = diagnosis(pred, truth, row["g"])
        if k in target:
            diagnostics[k] = dict(
                **dis,
                result=partial["outcome"],
                options=partial["count"],
                passCount=len(row["passing"]),
            )
            if partial["outcome"] == "selection":
                # For evaluation only. Show the best overlap from the passing set after unblinding.
                i = max(row["passing"], key=lambda h: partial["trials"][h]["iou"])
                drawings["audit"] = choices[k][i]["shape"]
                values["audit"] = partial["trials"][i]
        full = pred.union(truth).union(Polygon(*drawings["before"]))
        delta = Polygon(*drawings.get("audit", drawings["after"])) ^ Polygon(*drawings["before"])
        if delta.is_empty:
            delta = truth ^ pred
        if not delta.is_empty:
            pieces = list(getattr(delta, "geoms", [delta]))
            # Ignore hairline slivers at the distant end of a pivoted eave for framing only.
            patch = max(pieces, key=lambda h: h.area)
            core = patch.buffer(-0.08 / row["g"])
            detail = patch.bounds if core.is_empty else core.bounds
        else:
            detail = full.bounds
        # Compact repeated no-op polygons as links. Use the same source photo in every panel.
        packed = {
            s: v if s == "before" or v != drawings["before"] else None for s, v in drawings.items()
        }
        nearby = []
        growth = pred - Polygon(*drawings["before"])
        for j, dx, dy in peers[k]["peers"]:
            q = translate(Polygon(*rows[j]["drawings"]["final"]), dx, dy)
            gap = round(growth.distance(q) * row["g"], 4) if not growth.is_empty else None
            if gap is not None and gap < 0.2:
                raise ValueError(("new contact", k, j, gap))
            nearby.append(dict(id=j, shape=run.s.dump(q), gap=gap))
        distances = [n["gap"] for n in nearby if n["gap"] is not None]
        clearance = min(distances, default=None)
        table[k] = dict(
            nearby=nearby,
            clearance=clearance,
            title=row["title"],
            group=row["group"],
            path=os.path.relpath(w["photo"], OUT),
            size=w["size"],
            g=row["g"],
            values=values,
            drawings=packed,
            reference=row["truth"],
            alt=row["alt"],
            target=partial.get("outcome"),
            reason=row["reason"],
            evidence=row["evidence"],
            bounds=full.bounds,
            detail=detail,
            check=dis,
        )
        meta.append(
            dict(
                id=k,
                group=row["group"],
                target=partial.get("outcome", ""),
                candidates=row["count"],
                beforeGapM=before["maxM"],
                finalGapM=after["maxM"],
                beforeIoU=before["iou"],
                finalIoU=after["iou"],
                beforeMissingM2=before["missing"],
                finalMissingM2=after["missing"],
                beforeExtraM2=before["extra"],
                finalExtraM2=after["extra"],
                addedM2=after["addedM2"],
                newOutsideM2=after["outsideM2"],
                newFalseAddition=after["falseAdd"],
                falseCut=after["falseCut"],
                neighbourContact=after["contact"],
                mappedNearby=len(nearby),
                newClearanceM=clearance,
                moved=after["changed"],
                passAfter=after["maxM"] <= 0.35,
                **dis,
                decision=row["reason"],
            )
        )
    assert len(meta) == 236 and len(diagnostics) == 27
    remaining = {k: v for k, v in diagnostics.items() if v["result"] != "passed"}
    totals = dict(Counter(v["move"] for v in remaining.values()))
    seal(
        OUT / "reach.json",
        dict(
            role="After scoring only. Exterior convex hull, fixed common frame, 35 cm.",
            scores=digest(run.SCORE),
            remaining=totals,
            cases=diagnostics,
        ),
    )
    with (OUT / "items.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta[0]))
        writer.writeheader()
        writer.writerows(meta)
    data = json.dumps(table, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = TEMPLATE.read_text()
    assert template.count("__CASES__") == 1
    (OUT / "index.html").write_text(template.replace("__CASES__", data))
    print(len(table), len(diagnostics), totals)


if __name__ == "__main__":
    make()
