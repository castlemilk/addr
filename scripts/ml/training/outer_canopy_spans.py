"""Condition on the exposed support of the whole roof. The envelope is never the prediction."""

import pickle

from shapely import Polygon

from . import route_canopy_spans as route
from .reserve_canopy_spans import OUT, ROOT, confirm, files, read, seal, verify

PARAM = ROOT / "exterior.pkl"
RULE = OUT / "exterior.json"


def support(p, hull, box, proposal):
    q = Polygon(*proposal["shape"])
    add = q - p
    outside = add.difference(hull).area / max(add.area, 1e-6)
    end = q.minimum_rotated_rectangle
    before = p.area / box.area
    after = q.area / end.area
    # A re-entrant courtyard lies inside the envelope. A true clipped tip
    # should instead improve support for its two external bearing lines.
    d = dict(
        outer=outside,
        fill=before,
        finished=after,
        relative=(after - before) / (1.00001 - before),
        outsideBox=add.difference(box).area / max(add.area, 1e-6),
        boxChange=(end.area - box.area) / max(add.area, 1e-6),
        oldDeficit=(hull.area - p.area) / p.area,
        newDeficit=(q.convex_hull.area - q.area) / q.area,
        perimeter=(q.length - p.length) / (add.area**0.5 + 1e-6),
        efficiency=(q.area / q.convex_hull.area - p.area / hull.area),
    )
    return d


def guard(features):
    if features["outer"] < 0.01:
        return "inner return"
    if features["finished"] <= features["fill"]:
        return "outside support"
    return ""


def prepare(row, fit=False):
    p = Polygon(*row["start"])
    hull = p.convex_hull
    box = p.minimum_rotated_rectangle
    options = []
    for o in row["options"]:
        why = o["veto"] if fit else route.reason(o)
        if why and not fit:
            options.append(dict(o, veto=why))
            continue
        item = route.condition(o)
        f = support(p, hull, box, o)
        item["geometry"].update(f)
        if not fit:
            item["veto"] = guard(f)
        options.append(item)
    # Only eligible rows reach matrix construction. Preserve original indices.
    return dict(row, options=options)


def score(net, rows):
    ids = [[i for i, o in enumerate(r["options"]) if not o["veto"]] for r in rows]
    safe = [
        dict(options=[r["options"][i] for i in keep]) for r, keep in zip(rows, ids, strict=True)
    ]
    result = route.train.rank(net, safe)
    for order, indices in zip(result, ids, strict=True):
        for z in order:
            z["index"] = indices[z["index"]]
    return result


def main():
    verify()
    confirm(read(route.RULE)["files"])
    confirm(read(route.rough.LOCK)["files"])
    data = read(route.train.bank("fit")) + read(route.rough.CACHE)
    fit = [
        prepare(r, True) for r in data if r["role"] == "train" and not r["mode"].startswith("clear")
    ]
    val = [prepare(r) for r in data if r["role"] == "calibration"]
    assert len({r["key"] for r in fit}) == 73 and len({r["key"] for r in val}) == 11
    if {r["key"] for r in fit} & {r["key"] for r in val}:
        raise ValueError("Shared roof")
    model = route.train.fit(fit, False)
    result = route.train.sweep(val, score(model, val), False)
    b = pickle.dumps(model, protocol=5)
    if not PARAM.exists():
        PARAM.write_bytes(b)
    if b != PARAM.read_bytes():
        raise ValueError("Weights changed")
    seal(
        RULE,
        dict(
            **result,
            train=len(fit),
            validation=len(val),
            counts=model["labels"],
            weights=dict(
                zip(
                    model["names"],
                    model["forest"].feature_importances_.round(6).tolist(),
                    strict=True,
                )
            ),
            files=files(__file__, PARAM, route.RULE, OUT / "outer.md"),
        ),
    )
    print(result["chosen"], model["labels"])


if __name__ == "__main__":
    main()
