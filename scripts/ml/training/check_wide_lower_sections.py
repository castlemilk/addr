"""Confirm the frozen additional stage on separate wider frames."""

from pathlib import Path

import numpy as np
from shapely import area, from_wkb, from_wkt, intersection, polygons

from .. import roof_lower_guard as gate
from . import blind_lower_sections as wide
from .calibrate_lower_sections import engine, weights
from .collect_lower_sections import OUT, digest, read, roof, write
from .score_lower_sections import measure, summarise


def gather():
    source = read(wide.DIR / "manifest.json")
    if source["code"] != digest(Path(wide.__file__)) or source["features"] != digest(
        Path(roof.__file__)
    ):
        raise ValueError("New wide-test source")
    return source["tiles"]


def predict():
    model = weights()
    data = []
    for tile, checks, _, _ in gather():
        xfile = wide.DIR / (tile + ".npy")
        src = wide.DIR / (tile + "-inputs.json")
        if digest(src) != checks[1] or digest(xfile) != checks[0]:
            raise ValueError("Changed wider aerial")
        cache = read(src)
        xs = np.load(xfile)
        scores = engine.rank(xs, model)
        i = 0
        for r in cache["items"]:
            others = [from_wkb(v) for uid, v in cache["neighbours"][r["uid"]] if uid != r["uid"]]
            p = from_wkt(r["p"])
            n = i + len(r["edges"])
            job = p, r["edges"], r["q"], scores[i:n], 0.125, model
            raw = engine.decide(*job, neighbours=others)
            selected = gate.reviewed(*job, xs[i:n], None, neighbours=others)
            data.append(dict(uid=r["uid"], tile=tile, initial=raw, final=selected))
            i = n
        if i != len(xs):
            raise ValueError("Changed candidate order")
    write(
        OUT / "wide-predictions.json",
        dict(
            rows=data,
            model=digest(OUT / "model.json"),
            guard=digest(Path(gate.__file__)),
            manifest=digest(wide.DIR / "manifest.json"),
        ),
    )


def score():
    result = read(OUT / "wide-predictions.json")
    if (
        result["model"] != digest(OUT / "model.json")
        or result["guard"] != digest(Path(gate.__file__))
        or result["manifest"] != digest(wide.DIR / "manifest.json")
    ):
        raise ValueError("Changed input")
    frozen = iter(result["rows"])
    stats = []
    for tile, checks, _, _ in gather():
        labels = wide.DIR / (tile + "-labels.json")
        if digest(labels) != checks[2]:
            raise ValueError("Changed labels")
        cache = read(wide.DIR / (tile + "-inputs.json"))
        for r, y in zip(cache["items"], read(labels), strict=True):
            pred = next(frozen)
            if pred["uid"] != r["uid"] or r["uid"] != y["uid"] or tile != pred["tile"]:
                raise ValueError("Wrong row")
            others = [from_wkb(v) for uid, v in cache["neighbours"][r["uid"]] if uid != r["uid"]]
            p = from_wkt(r["p"])
            truth = from_wkt(y["reference"])
            viable = False
            if y["kind"] == "level" and r["q"]:
                missing = truth.difference(p)
                options = polygons(r["q"])
                hit = area(intersection(options, missing))
                viable = bool(((hit >= 0.65 * missing.area) & (hit >= 0.65 * area(options))).any())
            rec = dict(
                viable=viable,
                uid=r["uid"],
                kind=y["kind"],
                candidate=bool(r["q"]),
                withNeighbours=bool(others),
                deferred=(pred["final"] or {}).get("deferred"),
            )
            for field, key in (("before", None), ("first", "initial"), ("mapped", "final")):
                forecast = pred.get(key) or {}
                rec[field] = measure(
                    p, truth, forecast if "outline" in forecast else None, 0.125, others
                )
            stats.append(rec)
    assert next(frozen, None) is None
    summary = {
        k: summarise(stats, k, methods=("before", "first", "mapped"), count_viable=True)
        for k in ("level", "intact")
    }
    write(
        OUT / "wide.json",
        dict(
            summary=summary,
            forecast=digest(OUT / "wide-predictions.json"),
            changed=[r for r in stats if r["first"]["changed"] or r["mapped"]["changed"]],
        ),
    )
    print(summary)


if __name__ == "__main__":
    predict()
    score()
