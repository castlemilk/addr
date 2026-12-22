"""Reserve a geographically independent test sheet and reproduce the two earlier miss groups."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from ..scene_training import atomic_json
from . import evaluate_valley_edge_coverage as previous
from .prepare_parallel_folds import compressed, saved

OUT = Path("docs/mooroolbark-residential/missing-valleys-v37")
WORK = Path(".run/missing-valleys-v37")
FOLDER = WORK / "fresh"
SHEET = "1167-44"
TILES = tuple(f"{x}-{y}" for x in (2616, 2617, 2618) for y in (1194, 1195, 1196))
MANIFEST, SHAPES = OUT / "fresh-source.json", OUT / "fresh-inputs.json.gz"
DEVELOPMENT = {
    "detector": (
        "1167-14",
        tuple(f"{x}-{y}" for x in (2608, 2609, 2610) for y in (1200, 1201, 1202)),
    ),
    "scorer": (
        "1167-23",
        tuple(f"{x}-{y}" for x in (2612, 2613, 2614) for y in (1200, 1201, 1202)),
    ),
    "scorer-west": (
        "1167-11",
        tuple(f"{x}-{y}" for x in (2603, 2604, 2605) for y in (1203, 1204, 1205)),
    ),
}
old = previous.first.prior
source = previous.new.first.source.run.source.source


def reserve():
    for path in [*OUT.parent.glob("*/*source.json"), *OUT.parent.glob("*/*/source.json")]:
        if path == MANIFEST:
            continue
        m = old.earlier.read(path)
        if SHEET in m.get("buildings", {}).get("url", "") or set(TILES) & set(m.get("tiles", {})):
            raise ValueError(f"Test geography overlaps {path}")
    source.reserve_swiss(
        folder=FOLDER,
        manifest=MANIFEST,
        shapes=SHAPES,
        tiles=TILES,
        sheet=SHEET,
        per_tile=95,
        seed="new-valley-branches-v37",
    )
    ids = [r["id"] for block in saved(SHAPES).values() for r in block]
    dev = previous.first.data.splits()
    seen = {u for _, u in previous.drawings()} | dev["train"] | dev["validation"]
    if not ids or len(ids) != len(set(ids)) or set(ids) & seen:
        raise ValueError("Empty or overlapping independent roof set")
    print("Reserved", len(ids), "new test roofs", flush=True)


def files(area):
    if area in DEVELOPMENT:
        return WORK / area, OUT / (area + "-source.json"), OUT / (area + "-inputs.json.gz")
    return (FOLDER, MANIFEST, SHAPES) if area == "fresh" else previous.files(area)


def development(area):
    folder, manifest, shapes = files(area)
    sheet, tiles = DEVELOPMENT[area]
    for path in [*OUT.parent.glob("*/*source.json"), *OUT.parent.glob("*/*/source.json")]:
        if path == manifest:
            continue
        m = old.earlier.read(path)
        if sheet in m.get("buildings", {}).get("url", "") or set(tiles) & set(m.get("tiles", {})):
            raise ValueError(f"Development area overlaps {path}")
    source.reserve_swiss(
        folder=folder,
        manifest=manifest,
        shapes=shapes,
        tiles=tiles,
        sheet=sheet,
        per_tile=300,
        seed="train-missing-valleys/" + area,
    )


def frames(area, t):
    if area == "human":
        for uid, im, roof, g, _ in old.sources((area, t, None)):
            yield uid, im, roof, g
    else:
        folder, manifest, shapes = files(area)
        yield from source.frames("Bern", t, folder=folder, manifest=manifest, swiss_shapes=shapes)


def warm(tile):
    for uid, im, roof, g in frames("fresh", tile):
        base, key = old.run.batch.previous(uid, im, roof, g)
        old.run.options(uid, im, roof, g, base, key)
    print("Primed", tile, flush=True)


def diagnose():
    signed = previous.drawings()
    scores = {
        r["id"]: r for r in saved(previous.OUT / "scores.json.gz") if r["panel"] == "confirmation"
    }
    records = []
    labels = old.run.old.prior.data.labels
    folder, manifest, shapes = files("confirmation")
    for tile, spec in old.earlier.read(manifest)["tiles"].items():
        ids = {r["id"] for r in saved(shapes)[tile]}
        for uid, im, roof, g, shift, tri in labels.crests.registered_roofs(folder, tile, spec):
            if uid not in ids:
                continue
            row = signed["confirmation", uid]
            if old.run.batch.fingerprint(im, roof, g) != row["input"]:
                raise ValueError("Diagnostic source changed")
            pts = labels.swiss_lines(tri, g, shift)["valley"]
            s = scores[uid]
            missing = [i for i in range(len(pts)) if i not in s["v36.1"]["matches"]]
            pairs = dict(
                old.run.old.compare("valley", [pts[i] for i in missing], row["candidates"], g)
            )
            if len(pairs) != s["missedWithCandidate"]:
                raise ValueError("Earlier candidate result did not reproduce")
            for j, i in enumerate(missing):
                ab = np.asarray(pts[i])
                records.append(
                    dict(
                        roof=uid,
                        tile=tile,
                        index=i,
                        group="skipped" if j in pairs else "absent",
                        points=ab.tolist(),
                        length=float(np.linalg.norm(ab[1] - ab[0]) * g),
                        rim=[round(roof.boundary.distance(Point(p)) * g, 3) for p in ab],
                        input=row["input"],
                        oldCandidate=pairs.get(j),
                    )
                )
    counts = Counter(r["group"] for r in records)
    if counts != {"absent": 86, "skipped": 43}:
        raise ValueError(f"Previous miss counts changed: {counts}")
    compressed(OUT / "diagnosed-branches.json.gz", records)
    for k in counts:
        b = [r for r in records if r["group"] == k]
        print(
            k,
            len(b),
            "roofs",
            len({r["roof"] for r in b}),
            "ends on rim",
            Counter(sum(d < 0.55 for d in r["rim"]) for r in b),
            "length quartiles",
            np.quantile([r["length"] for r in b], [0.25, 0.5, 0.75]).round(2),
            flush=True,
        )
    atomic_json(
        OUT / "diagnosis-source.json",
        dict(
            source=previous.model.first.digest(previous.SEAL),
            scores=previous.model.first.digest(previous.OUT / "scores.json.gz"),
            branches=previous.model.first.digest(OUT / "diagnosed-branches.json.gz"),
            counts=dict(counts),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "diagnose", "warm", *DEVELOPMENT))
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "reserve":
        reserve()
    elif args.stage == "diagnose":
        diagnose()
    elif args.stage in DEVELOPMENT:
        development(args.stage)
    else:
        with ProcessPoolExecutor(7, initializer=old.run.train.dev.init) as pool:
            list(pool.map(warm, TILES))
