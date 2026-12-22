"""Optional RGB outline layer. Score separately against the registered survey."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import from_wkt
from shapely.geometry import Polygon

from .. import roof_colour_eaves as colour
from .predict_shadow_eaves import image, write
from .section_rank_data import OUT, TESTS, bank, digest, read, tables


def compare(args):
    uid, key, photo, p, others = args
    rgb = np.asarray(image(dict(id=uid, image=photo)))
    fit = colour.trace(p, rgb, 0.125, neighbours=others)
    if fit:
        return dict(key=key, uid=uid, original=list(p.exterior.coords), **fit)


def jobs(g, frozen):
    photos = read(bank.WORK / (g + "-images.json"))["photos"]
    for _, rows, _, _, other in tables(g, context=True):
        for r, c in zip(rows, frozen[g], strict=True):
            assert r["uid"] == c["uid"] and r["key"] == c["key"]
            pre = c["accepted"]
            p = Polygon(pre["outline"]) if pre else from_wkt(r["p"])
            yield r["uid"], r["key"], photos[r["uid"]], p, other[r["uid"]]


def evaluate():
    frozen = read(OUT / "checked.json")["groups"]
    res = {}
    with ProcessPoolExecutor(4) as pool:
        for g in TESTS:
            res[g] = [d for d in pool.map(compare, jobs(g, frozen), chunksize=12) if d]
            print(g, len(res[g]))
    write(
        OUT / "photo.json",
        dict(groups=res, forecast=digest(OUT / "checked.json"), code=digest(Path(colour.__file__))),
    )
    result = {}
    for g in TESTS:
        labels = read(bank.SOURCE / (g + ".json"))["items"]
        for row in res[g]:
            target = labels[int(row["key"])]
            assert target["uid"] == row["uid"]
            t = from_wkt(target["reference"])
            p, q = [Polygon(row[field]) for field in ("original", "outline")]

            def score(poly, target=t):
                return poly.intersection(target).area / poly.union(target).area

            result.setdefault(target["kind"], []).append(
                dict(
                    uid=row["uid"],
                    before=score(p),
                    after=score(q),
                    gainedM2=q.difference(p).area * 0.125**2,
                    removedM2=p.difference(q).area * 0.125**2,
                )
            )
    summary = read(OUT / "stress.json")["summary"]
    stats = {}
    for k, a in result.items():
        d = np.array([r["after"] - r["before"] for r in a])
        base = summary[k]["after"]["iou"]
        stats[k] = dict(
            changes=len(a),
            gained=int((d > 1e-7).sum()),
            worse=int((d < -1e-7).sum()),
            before=base,
            after=base + float(d.sum()) / summary[k]["n"],
        )
    write(
        OUT / "photo-scores.json",
        dict(summary=stats, groups=result, photo=digest(OUT / "photo.json")),
    )
    print(stats)


if __name__ == "__main__":
    evaluate()
