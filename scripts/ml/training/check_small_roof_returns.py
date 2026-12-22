"""Compare identical source aerials on previously unused Swiss buildings, with a coarsened eave as input."""

import argparse
import gzip
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .. import pitch_outlet_model as previous
from .. import small_roof_elbows as model
from .small_eave_returns import OUT, WORK, corners, digest, metric, read, shell, write

SURVEY = Path(".run/roof-junction-graph-v50-1")
EARLIER = Path("docs/mooroolbark-residential/connected-pitches-v50-1")
SOURCE = SURVEY / "unseen"
PANEL = {
    "outlet": (SURVEY, EARLIER),
    "connected": (Path(".run/roof-junction-graph-v50"), EARLIER.with_name("connected-pitches-v50")),
    "native": (Path(".run/native-valleys-v49-1"), EARLIER.with_name("native-valleys-v49-1")),
    **{
        k: (Path(".run/aerial-valleys-v49") / k, EARLIER.with_name("aerial-valleys-v49") / k)
        for k in ("southwest", "northwest", "confirmation")
    },
}


def zipped(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def roster():
    footprints = zipped(SURVEY / "all-footprints.json.gz")
    used = {r["id"] for r in zipped(EARLIER / "drawings.json.gz")}
    groups = {"stepped": [], "simple": []}
    for tile, rows in footprints.items():
        for r in rows:
            p = shell(r)
            if (
                r["id"] in used
                or p.interiors
                or not p.is_valid
                or min(p.bounds[:2]) < 40
                or max(p.bounds[2:]) > 4188
            ):
                continue
            g = r["g"]
            if len(corners(p, g)):
                group = "stepped"
            elif (
                len(p.simplify(0.35 / g).exterior.coords) <= 6
                and p.area / p.convex_hull.area > 0.98
            ):
                group = "simple"
            else:
                continue
            groups[group].append(
                dict(id=r["id"], tile=tile, group=group, g=g, ring=r["ring"], holes=[])
            )

    def key(r):
        return hashlib.sha256(("small-eave-v1/" + r["id"]).encode()).hexdigest()

    return sorted(groups["stepped"], key=key)[:24] + sorted(groups["simple"], key=key)[:8]


def coarse(poly, g):
    # An explicit stress test of footprint simplification; both models receive this same seed.
    return poly.simplify(1.10 / g, preserve_topology=True)


def valley_roster():
    """Reserve previously unused stepped buildings with at least one real valley. Do not export the lines."""
    from .heldout_valley_roofs import surveyed_valleys

    used = {r["id"] for r in zipped(EARLIER / "drawings.json.gz")}
    used.update(r["id"] for r in roster())
    for path in [
        EARLIER / "training.json",
        EARLIER.with_name("connected-pitches-v50") / "training.json",
        EARLIER.with_name("connected-pitches-v50") / "branch-training.json",
        EARLIER.with_name("native-valleys-v49-1") / "training.json",
    ]:
        doc = read(path)
        for k in ("trainingIds", "calibrationIds", "epochIds", "ids"):
            used.update(doc.get(k, []))
    eligible = []
    for name, (archive, _) in PANEL.items():
        for tile, rs in zipped(archive / "all-footprints.json.gz").items():
            labels = dict(read(archive / "unseen" / (tile + ".roofs.json")))
            for r in rs:
                p = shell(r)
                if (
                    r["id"] in used
                    or not p.is_valid
                    or p.interiors
                    or not len(corners(p, r["g"]))
                    or min(p.bounds[:2]) < 40
                    or max(p.bounds[2:]) > 4188
                ):
                    continue
                if surveyed_valleys(np.asarray(labels[r["id"]])):
                    eligible.append(
                        {**r, "tile": tile, "group": "stepped with surveyed valley", "panel": name}
                    )
                    used.add(r["id"])
    return sorted(
        eligible,
        key=lambda r: hashlib.sha256(("positive-returns-v1/" + r["id"]).encode()).hexdigest(),
    )[:24]


def prepare(batch="survey"):
    import rasterio
    from rasterio.enums import Resampling

    rows = roster() if batch == "survey" else valley_roster()
    dest = WORK / batch
    dest.mkdir(exist_ok=True)
    write(dest / "registered.json", rows)
    records = []
    for tile in sorted({r["tile"] for r in rows}):
        panel = next(r.get("panel", "outlet") for r in rows if r["tile"] == tile)
        archive, manifest = PANEL[panel]
        spec = read(manifest / "source.json")
        tif = archive / "unseen" / (tile + ".tif")
        if digest(tif) != spec["tiles"][tile]["sha256"]:
            raise ValueError("SwissIMAGE source checksum mismatch")
        with rasterio.open(tif) as ds:
            im = Image.fromarray(
                np.moveaxis(
                    ds.read((1, 2, 3), out_shape=(3, 4238, 4238), resampling=Resampling.average),
                    0,
                    2,
                )
            )
        for r in [rr for rr in rows if rr["tile"] == tile]:
            seed = coarse(shell(r), r["g"])
            x, y, X, Y = seed.bounds
            crop = [math.floor(x) - 28, math.floor(y) - 28, math.ceil(X) + 28, math.ceil(Y) + 28]
            path = dest / (r["id"] + ".png")
            im.crop(crop).save(path)
            seed = translate(seed, xoff=-crop[0], yoff=-crop[1])
            records.append(
                dict(
                    id=r["id"],
                    tile=tile,
                    panel=panel,
                    batch=batch,
                    group=r["group"],
                    g=r["g"],
                    origin=crop[:2],
                    source=digest(path),
                    ring=list(seed.exterior.coords),
                    holes=[],
                )
            )
    write(dest / "inputs.json", records)
    print("reserved", len(records), flush=True)


def draw(job):
    row, stage = job
    cv2.setNumThreads(1)
    folder = WORK / row.get("batch", "survey")
    source = folder / (row["id"] + ".png")
    if digest(source) != row["source"]:
        raise ValueError("Changed input crop")
    seed = shell(row)
    g = row["g"]
    path = folder / (row["id"] + "-" + stage + ".json")
    if path.is_file():
        existing = read(path)
        if (
            existing["id"] == row["id"]
            and existing["source"] == row["source"]
            and existing["parent"] == digest(previous.CARD)
            and (stage == "before" or existing["engine"] == digest(Path(model.__file__)))
        ):
            return
        raise ValueError("The frozen drawing belongs to a different input or model")
    with Image.open(source) as im:
        im = im.convert("RGB")
        if stage == "before":
            p = seed
            graph = previous.predict(im, p, g)
            audit = {}
        else:
            p, audit = model.refine(im, seed, g)
            if p.equals_exact(seed, 1e-8):
                graph = read(folder / (row["id"] + "-before.json"))["graph"]
            else:
                graph = previous.predict(im, p, g)
            graph = model.review_bent_valleys(graph, g)
    write(
        path,
        dict(
            id=row["id"],
            source=row["source"],
            parent=digest(previous.CARD),
            engine=digest(Path(model.__file__)),
            ring=list(p.exterior.coords),
            audit=audit,
            graph={
                k: graph[k] for k in ("lines", "roofFaces", "apexes", "visibleSeams") if k in graph
            },
        ),
    )
    print(stage, row["id"][:11], len(graph["lines"]), flush=True)


def score(batch="survey"):
    from .heldout_valley_roofs import surveyed_valleys
    from .valley_span_metrics import measure

    dest = WORK / batch
    by_id = {
        r["id"]: r for r in (roster() if batch == "survey" else read(dest / "registered.json"))
    }
    rows = read(dest / "inputs.json")
    predictions = {}
    for r in rows:
        predictions[r["id"]] = {}
        for v in ("before", "after"):
            path = dest / (r["id"] + "-" + v + ".json")
            doc = read(path)
            assert r["source"] == doc["source"] and doc["parent"] == digest(previous.CARD)
            if v == "after":
                assert doc["engine"] == digest(Path(model.__file__))
            predictions[r["id"]][v] = doc
    seal = {
        r["id"]: {v: digest(dest / (r["id"] + "-" + v + ".json")) for v in ("before", "after")}
        for r in rows
    }
    write(OUT / (batch + "-seal.json"), seal)
    # Load the height-derived fold labels only after both drawings exist for every roof.
    labels = {
        t: dict(read(PANEL[p][0] / "unseen" / (t + ".roofs.json")))
        for p, t in {(r.get("panel", "outlet"), r["tile"]) for r in rows}
    }
    scores = []
    for r in rows:
        g = r["g"]
        uid = r["id"]
        origin = np.array(r["origin"])
        ref = shell(by_id[uid])
        tri = np.array(labels[r["tile"]][uid])
        outline = unary_union([Polygon(t[:, :2]) for t in tri])
        x0, _, _, y1 = outline.bounds
        shift = np.array(ref.bounds[:2]) - np.array([x0 / g - 0.5, (1000 - y1) / g - 0.5])
        survey = np.array(surveyed_valleys(tri), dtype=float).reshape(-1, 2, 2)
        survey[:, :, 1] = 1000 - survey[:, :, 1]
        truth = survey / g - 0.5 + shift - origin
        local = translate(ref, xoff=-origin[0], yoff=-origin[1])
        scores.append(dict(id=uid, group=r["group"], tile=r["tile"], reference=truth.tolist()))
        for v in ("before", "after"):
            pred = predictions[uid][v]
            p = Polygon(pred["ring"])
            valleys = [
                np.asarray(q["points"]) * g for q in pred["graph"]["lines"] if q["kind"] == "valley"
            ]
            scores[-1][v] = dict(
                outline=metric(local, p, g),
                valleys=measure((truth * g).tolist(), valleys),
                sizeM2=p.area * g * g,
                faces=len(pred["graph"]["roofFaces"]),
                audit=pred.get("audit", {}),
            )
    write(OUT / (batch + "-scores.json"), scores)
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prepare", "before", "after", "score"])
    ap.add_argument("--batch", choices=["survey", "valley-positive"], default="survey")
    args = ap.parse_args()
    if args.stage == "prepare":
        prepare(args.batch)
    elif args.stage == "score":
        score(args.batch)
    else:
        rows = read(WORK / args.batch / "inputs.json")
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(draw, [(r, args.stage) for r in rows]))
