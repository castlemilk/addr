"""Diagnostic only. Never route on reference-directed upper bounds."""

from collections import Counter
from itertools import combinations

from shapely import Point, Polygon
from shapely.affinity import translate

from .reserve_level_contours import FIXED, OUT, WORK, digest, read, seal


def join_errors(p, truth, g, proposals, prune=True):
    options = []
    for i, entry in enumerate(proposals, 1):
        poly = Polygon(*entry["shape"])
        # The combined drawing must pass both area gates. Prune non-local displacements,
        # and test only pairs with disjoint edits. This is a restricted search.
        if prune and poly.difference(p).difference(truth.buffer(0.35 / g)).area * g * g > 0.01:
            continue
        if prune and (
            truth.difference(poly)
            .difference(truth.difference(p))
            .difference(truth.boundary.buffer(0.35 / g))
            .area
            * g
            * g
            > 0.01
        ):
            continue
        options.append((i, poly, poly - p, p - poly))
    seen = 0
    best = None
    for (i, q, a, b), (j, _r, c, d) in combinations(options, 2):
        if (a.union(b)).intersection(c.union(d)).area * g * g > 1e-6:
            continue
        y = q.union(c).difference(d)
        if y.geom_type != "Polygon" or not y.is_valid:
            continue
        seen += 1
        dist = y.hausdorff_distance(truth) * g
        if round(dist, 4) > 0.35:
            continue
        gain = y - p
        if gain.area * g * g > 0.01 and gain.intersection(truth).area < 0.65 * gain.area:
            continue
        loss = p - y
        if loss.area * g * g > 0.01 and loss.intersection(truth).area > 0.35 * loss.area:
            continue
        if not best or dist < best["gap"]:
            best = dict(pair=[i, j], gap=dist, iou=y.intersection(truth).area / y.union(truth).area)
    return dict(checked=seen, passing=best)


def main():
    summary = read(OUT / "comparison.json")
    pred = {r["code"]: r for r in read(WORK / "predictions.json")}
    catalog = {r["code"]: r for r in read(FIXED)}
    raw = read(WORK / "items.json")
    items = {r["id"]: r for r in raw}
    audit = {}
    for k, x in summary["misses"].items():
        r = items[k]
        p = Polygon(*r["drawings"]["before"])
        truth = Polygon(*r["truth"])
        g = r["g"]
        a = any(Point(v).distance(truth) * g > 0.35 for v in p.exterior.coords)
        b = any(Point(v).distance(p) * g > 0.35 for v in truth.exterior.coords)
        route = "mixed" if a and b else "outside" if a else "short" if b else "edge interior"
        audit[k] = dict(
            direction=route,
            single=bool(x["passing"]),
            **join_errors(p, truth, g, pred[r["code"]]["offers"]),
        )
    contacts = []
    for r in raw[:190]:
        cat = catalog[r["code"]]
        for method in ["fusion", "raw", "checked", "corner"]:
            if not r["values"][method]["contact"]:
                continue
            gain = Polygon(*r["drawings"][method]) - Polygon(*r["drawings"]["before"])
            for other in raw[:190]:
                othercat = catalog[other["code"]]
                if cat["base"] != othercat["base"] or r["id"] == other["id"]:
                    continue
                x, y = [a - b for a, b in zip(othercat["origin"], cat["origin"], strict=True)]
                poly = translate(Polygon(*other["drawings"]["before"]), x, y)
                area = gain.intersection(poly).area * r["g"] ** 2
                if area > 0.01:
                    contacts.append(dict(id=r["id"], other=other["id"], method=method, m2=area))
    new = [k for k, x in audit.items() if x["passing"] and not x["single"]]
    print(Counter(r["direction"] for r in audit.values()), new, contacts)
    seal(
        OUT / "reach.json",
        dict(parent=digest(OUT / "comparison.json"), rows=audit, pairOnly=new, contacts=contacts),
    )

    relaxed = {
        k: join_errors(
            Polygon(*items[k]["drawings"]["before"]),
            Polygon(*items[k]["truth"]),
            items[k]["g"],
            pred[items[k]["code"]]["offers"],
            False,
        )
        for k in audit
    }
    print(
        "All disjoint pairs",
        sum(q["checked"] for q in relaxed.values()),
        [k for k, q in relaxed.items() if q["passing"] and not audit[k]["single"]],
    )
    seal(OUT / "pairs.json", relaxed)


if __name__ == "__main__":
    main()
