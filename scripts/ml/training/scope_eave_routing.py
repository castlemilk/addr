"""A second, display-only perimeter. Evaluate after the blind inference lock."""

import argparse
import zipfile
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import cv2
import numpy as np
from shapely import Polygon, from_wkb, from_wkt, union_all
from shapely.affinity import affine_transform

from .. import roof_shared_eaves as engine
from . import challenge_eave_routing as sample
from . import score_eave_routing as judge
from .reserve_eave_routing import CACHE, OUT, bank, digest, old, read, save, verify
from .swiss_valley_labels import GML_ID

G = bank.G
SETS = {"replay": (OUT, CACHE), "confirmation": (sample.DATA, sample.TEMP)}
FROZEN = OUT / "scope.json"
LOCK = OUT / "scope-lock.json"


def context(site, items):
    """Re-read marginal records as context only. Do not change any partition."""
    folder = bank.ROOT / site
    archive = folder / "bern.citygml.zip"
    if digest(archive) != read(folder / "mesh.json")["buildings"]["sha256"]:
        raise ValueError("Changed survey")
    origins = np.array([a["tile"].split("-") for a, _, _ in items], float) * 1000
    starts = origins + np.array([[a["origin"][0], 1000 - a["origin"][1]] for a, _, _ in items])
    bounds = starts + np.array([[rgb.shape[1], -rgb.shape[0]] for _, rgb, _ in items]) * G
    lo, hi = np.minimum(starts, bounds), np.maximum(starts, bounds)
    with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as stream:
        for _, b in ElementTree.iterparse(stream, events=("end",)):
            if not b.tag.endswith("}Building"):
                continue
            uid = b.attrib[GML_ID]
            rings = [
                np.fromstring(t.text, sep=" ").reshape(-1, 3)[:, :2]
                for t in b.findall(".//{*}RoofSurface//{*}Polygon/{*}exterior//{*}posList")
            ]
            b.clear()
            if not rings:
                continue
            xy = np.concatenate(rings)
            low, high = xy.min(0), xy.max(0)
            for i in np.flatnonzero(((low <= hi) & (high >= lo)).all(1)):
                a, _, extra = items[i]
                margin = min((low - origins[i]).min(), (origins[i] + 1000 - high).min())
                if margin > 3 or uid == a["uid"]:
                    continue
                polygons = [Polygon(r - starts[i]) for r in rings]
                if not all(v.is_valid or v.area < 1e-8 for v in polygons):
                    raise ValueError("Unsupported context polygon")
                poly = union_all([v for v in polygons if v.area > 1e-8])
                if not poly.is_empty:
                    geom = affine_transform(
                        poly, [1 / G, 0, 0, -1 / G, *(np.array(a["offset"]) - 0.5)]
                    )
                    extra.append((uid, round(float(margin), 4), geom))


def forecast(folder, cache):
    items = []
    sites = defaultdict(list)
    for a in read(folder / "allocation.json")["items"]:
        rgb = old.base.photo(cache / "blind" / (a["code"] + ".png"), a["sha"])
        entry = (a, rgb, [])
        items.append(entry)
        origin = np.array(a["origin"])
        if min(*origin, *(1000 - origin - np.array(rgb.shape[1::-1]) * G)) <= 3:
            sites[a["site"]].append(entry)
    for site, rows in sites.items():
        print("Checking source margins", site, len(rows))
        context(site, rows)
    for a, rgb, extra in items:
        p = from_wkt(a["wkt"])
        # Rebuild the ID index and verify it against the anonymous exclusion geometry.
        origin = np.array([0, 10000]) - np.rint(np.array(a["origin"]) / G) - 0.5 + a["offset"]
        peers, _ = bank.mapped(
            bank.ROOT / a["site"] / (a["tile"] + ".roofs.json"),
            {a["uid"]: (origin, np.array(rgb.shape[1::-1]), G)},
        )
        stored = peers[a["uid"]]
        if [w for _, w in stored] != a["neighbours"]:
            raise ValueError("Changed exclusion record")
        near = [from_wkb(w) for _, w in stored]
        ids = [uid for uid, _ in stored]
        initial = engine.compare(p, near, rgb, G)
        for uid, _, q in extra:
            if uid in ids:
                raise ValueError("Repeated context record")
            ids.append(uid)
            near.append(q)
        action = engine.compare(p, near, rgb, G)
        if action["envelope"] is not None:
            idx = action["partner"]
            action.update(secondId=ids[idx], second=list(near[idx].exterior.coords))
        yield dict(
            code=a["code"],
            uid=a["uid"],
            sha=a["sha"],
            p=list(p.exterior.coords),
            context=[dict(uid=uid, margin=m) for uid, m, _ in extra],
            partition=initial["envelope"],
            action=action,
        )


def signature():
    return dict(
        forecast=digest(FROZEN),
        base=digest(judge.run.LOCK),
        inputs={name: digest(folder / "allocation.json") for name, (folder, _) in SETS.items()},
        code={
            f.name: digest(f)
            for f in map(
                Path,
                [__file__, engine.__file__, sample.__file__, bank.mapped.__code__.co_filename],
            )
        },
    )


def evaluate(rows, folder, cache):
    with patch.multiple(judge, OUT=folder, CACHE=cache):
        labels = judge.fresh_marks(rows)
    unresolved = []
    scores = []
    for a in rows:
        label = labels[a["code"]]
        active = a["action"]["envelope"]
        if not label["points"] or label["confidence"] == "low":
            unresolved.append(dict(code=a["code"], overlay=bool(active)))
            continue
        p = Polygon(a["p"])
        truth = Polygon(label["points"])

        def score(v, p=p, truth=truth):
            return judge.grade(p, Polygon(v) if v else p, truth, G)

        scores.append(
            dict(
                code=a["code"],
                values=dict(
                    input=score(None), partition=score(a["partition"]), view=score(active)
                ),
            )
        )
    result = dict(
        unresolved=unresolved,
        scored=scores,
        summary=judge.summary(scores) if scores else {},
        labels=digest(folder / "independent.json"),
    )
    print(folder, result["summary"], "unresolved", len(unresolved))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    verify()
    spec = read(sample.DATA / "reservation.json")
    if (
        read(judge.run.LOCK) != judge.run.signature()
        or spec["allocation"] != digest(sample.DATA / "allocation.json")
        or spec["source"] != digest(Path(sample.__file__))
    ):
        raise ValueError("Invalid parent")
    if args.score:
        if read(LOCK) != signature():
            raise ValueError("Unfrozen")
        data = read(FROZEN)
        results = {n: evaluate(data[n], *where) for n, where in SETS.items()}
        save(OUT / "scope-score.json", dict(results=results, lock=digest(LOCK)))
        return
    predictions = {n: list(forecast(*where)) for n, where in SETS.items()}
    save(FROZEN, predictions)
    save(LOCK, signature())
    print("Locked", digest(LOCK))


if __name__ == "__main__":
    main()
