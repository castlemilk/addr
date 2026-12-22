"""Additional confirmation tiles, selected by hash after freezing the physical gate."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from shapely import area, from_wkb, from_wkt, intersection, polygons

from .lower_section_neighbours import locations
from .predict_shadow_eaves import write
from .score_lower_sections import measure, summarise
from .section_rank_data import CACHE, OUT, bank, digest, large, read

SECOND = "--second" in sys.argv
DEST = CACHE / ("replication" if SECOND else "confirmation")
RUN = "replication" if SECOND else "confirm"
G = 0.125


def eligible():
    # Exclude every existing tile and building in the earlier and expanded splits.
    used = set()
    ids = set()
    for g in bank.GROUPS:
        for _, r in bank.roster(g):
            ids.add(r["input"]["id"])
            used.add(r["input"]["tile"])
    for r in read(bank.WORK / "additional.json")["data"]:
        ids.add(r["uid"])
        used.add(r["tile"])
    used.update(p.name[:9] for root in large.TILES for p in Path(root).glob("*.roofs.json"))
    for t, *_ in read(large.DIR / "manifest.json")["tiles"]:
        ids.update(r["uid"] for r in read(large.DIR / (t + "-inputs.json"))["items"])
    keep = {}
    for t, entries in locations().items():
        if t in used:
            continue
        for p in sorted(entries):
            other = p.parent / "survey-partitions.json"
            photo = p.with_name(t + ".tif")
            if not (other.exists() and photo.exists() and p.name == t + ".roofs.json"):
                continue
            if read(other)["partitions"].get(t) != digest(p):
                continue
            with rasterio.open(photo) as src:
                if src.res == (0.1, 0.1) and src.crs.to_epsg() == 2056:
                    keep[t] = p
                    break
    order = sorted(keep, key=lambda t: hashlib.sha256(("colour-check-01/" + t).encode()).digest())
    if SECOND:
        first = read(CACHE / "confirmation" / "plan.json")
        assert first["paths"] == [str(keep[t]) for t in order[:54]]
        for t, *_ in read(CACHE / "confirmation" / "manifest.json")["tiles"]:
            ids.update(
                r["uid"] for r in read(CACHE / "confirmation" / (t + "-inputs.json"))["items"]
            )
    return [keep[t] for t in (order[54:108] if SECOND else order[:54])], ids


def batch(path):
    # Buildings are checked for disjointness again before inference.
    record = read(DEST / "plan.json")
    if not read(path):
        return
    t = path.name[:9]
    files = [DEST / (t + suffix) for suffix in (".npy", "-inputs.json", "-labels.json")]
    if all(f.exists() for f in files):
        data = read(files[1])
        assert data["source"] == digest(path) and data["photo"] == digest(
            path.with_name(t + ".tif")
        )
        items = data["items"]
        assert len(read(files[2])) == len(items)
        return t, [digest(f) for f in files], len(items), len({r["uid"] for r in items})
    return large.tile_batch((path, set(record["omit"])), output=DEST)


def collect():
    DEST.mkdir(exist_ok=True, parents=True)
    paths, ignore = eligible()
    if len(paths) < 10:
        raise ValueError("Need separate imagery")
    write(
        DEST / "plan.json",
        dict(
            paths=[str(p) for p in paths],
            omit=sorted(ignore),
            scale=digest(OUT / "scale.json"),
            checked=digest(OUT / "checked.json"),
        ),
    )
    print("reserved", len(paths), len(ignore))
    with ProcessPoolExecutor(4) as pool:
        batches = [r for r in pool.map(batch, paths) if r]
    for tile, _, _, _ in batches:
        ids = {r["uid"] for r in read(DEST / (tile + "-inputs.json"))["items"]}
        if ids & ignore:
            raise ValueError("Repeated roof")
        ignore.update(ids)
    write(DEST / "manifest.json", dict(tiles=batches, plan=digest(DEST / "plan.json")))
    print("confirmed", len(batches), sum(r[2] for r in batches))


def infer():
    import torch

    from .. import roof_section_detector as model
    from . import section_colour_samples as pixels

    torch.set_num_threads(3)
    plan = read(DEST / "plan.json")
    manifest = read(DEST / "manifest.json")
    if (
        plan["scale"] != digest(OUT / "scale.json")
        or plan["checked"] != digest(OUT / "checked.json")
        or manifest["plan"] != digest(DEST / "plan.json")
    ):
        raise ValueError("Model or data changed after reservation")
    trained = model.load()
    loc = {Path(p).name[:9]: Path(p) for p in plan["paths"]}
    saved = []
    for tile, checks, _, _ in manifest["tiles"]:
        src = DEST / (tile + "-inputs.json")
        matrix = DEST / (tile + ".npy")
        if digest(src) != checks[1] or digest(matrix) != checks[0]:
            raise ValueError("Changed aerial")
        data = read(src)
        x = np.load(matrix)
        z = model.choices.responses(x, trained[0])
        rgb = pixels.wide_chips((tile, loc[tile], src))
        a = model.select.votes(
            z,
            np.concatenate(
                [
                    model.pixels.predict(trained[1], r)
                    for r in np.array_split(rgb, 1 + len(rgb) // 384)
                ]
            ),
        )
        i = 0
        for r in data["items"]:
            uid = r["uid"]
            n = i + len(r["q"])
            other = [from_wkb(v) for key, v in data["neighbours"][uid] if key != uid]
            b, t = model.evaluate(
                from_wkt(r["p"]), r["edges"], r["q"], a[i:n], x[i:n], G, trained, neighbours=other
            )
            saved.append(
                dict(uid=uid, tile=tile, before=b, after=t["accepted"], decision=t["decision"])
            )
            i = n
        assert i == len(a) == len(x)
    write(
        OUT / (RUN + "-predictions.json"),
        dict(
            rows=saved,
            tiles=list(loc),
            manifest=digest(DEST / "manifest.json"),
            code=digest(Path(__file__)),
            detector=digest(Path(model.__file__)),
            scale=plan["scale"],
        ),
    )


def score():
    result = read(OUT / (RUN + "-predictions.json"))
    assert result["manifest"] == digest(DEST / "manifest.json") and result["scale"] == digest(
        OUT / "scale.json"
    )
    pred = iter(result["rows"])
    rows = []
    for t, checks, _, _ in read(DEST / "manifest.json")["tiles"]:
        labels = DEST / (t + "-labels.json")
        assert digest(labels) == checks[2]
        data = read(DEST / (t + "-inputs.json"))
        for i, (r, y) in enumerate(zip(data["items"], read(labels), strict=True)):
            c = next(pred)
            uid = c["uid"]
            assert r["uid"] == uid == y["uid"] and t == c["tile"]
            p = from_wkt(r["p"])
            truth = from_wkt(y["reference"])
            other = [from_wkb(v) for key, v in data["neighbours"][uid] if key != uid]
            viable = False
            if r["q"] and y["kind"] == "level":
                target = truth.difference(p)
                v = polygons(r["q"])
                hit = area(intersection(target, v))
                viable = bool(((hit >= 0.65 * area(v)) & (hit >= 0.65 * target.area)).any())
            rows.append(
                dict(
                    kind=y["kind"],
                    uid=uid,
                    tile=t,
                    key=i,
                    viable=viable,
                    withNeighbours=bool(other),
                    candidate=bool(r["q"]),
                    deferred=c["decision"],
                    **{k: measure(p, truth, c[k], G, other) for k in ("before", "after")},
                )
            )
    assert next(pred, None) is None
    summary = {k: summarise(rows, k, methods=("before", "after")) for k in ("intact", "level")}
    write(
        OUT / (RUN + ".json"),
        dict(
            summary=summary,
            rows=[
                r
                for r in rows
                if r["kind"] == "level" or r["before"]["changed"] or r["after"]["changed"]
            ],
            forecast=digest(OUT / (RUN + "-predictions.json")),
        ),
    )
    print(summary)


if __name__ == "__main__":
    if "--reuse" not in sys.argv:
        collect()
    infer()
    score()
