"""Derive separate survey references for development and sealed aerial evaluation."""

import gzip
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import mapping
from shapely.ops import unary_union

from .flat_square_layouts import mesh_file, surveyed
from .predict_shadow_eaves import OUT, ROOT, digest, image, model, read
from .shadow_eave_reference import surface
from .shadow_eave_sources import prior


def mask(shape, size):
    result = np.zeros(size, np.uint8)
    for p in getattr(shape, "geoms", [shape]):
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        rings = [np.rint(r.coords).astype("int32") for r in (p.exterior, *p.interiors)]
        cv2.fillPoly(result, rings, 1)
    return result.astype(bool)


def metrics(photo, main, rest, g):
    # Sample inside the surveyed surfaces. Avoid fascia pixels at their common edge.
    lum = np.asarray(photo.convert("L"))
    a = lum[mask(main.buffer(-0.24 / g), lum.shape)]
    b = lum[mask(rest.buffer(-0.24 / g), lum.shape)]
    top = float(np.median(a)) if a.size else None
    bottom = float(np.median(b)) if b.size * g * g >= 2 else None
    return dict(
        inside=top,
        extension=bottom,
        dark=top is not None and top <= 80,
        highContrast=bool(a.size and np.percentile(a, 80) - np.percentile(a, 20) >= 45),
        darkExtension=bottom is not None
        and top is not None
        and bottom < 88
        and bottom <= 0.8 * top
        and top - bottom >= 16,
    )


def classify(levels, g):
    """Score only intact roofs or a clearly dominant pitched roof above a lower surface."""
    full = unary_union([z[2] for z in levels])
    high, low, roof = levels[0]
    other = full.difference(roof)
    if roof.geom_type != "Polygon" or roof.interiors:
        return "review", full
    if len(levels) == 1:
        return "intact", full
    if (
        high - low >= 0.8
        and low - levels[1][0] >= 0.75
        and roof.area >= 0.6 * full.area
        and other.area * g * g >= 5
        and other.area >= 0.05 * full.area
    ):
        return "separate", full
    return "review", full


def annotate(row, usage="evaluation-only"):
    photo = image(row)
    folder = Path(row["image"]["path"]).parent
    uid, g = row["id"], row["metresPerPixel"]
    answer = mesh_file(folder)[uid]
    levels = surface(answer["mesh"], answer["pixelOrigin"], g)
    role, full = classify(levels, g)
    main = levels[0][2]
    measured = metrics(photo, main, full.difference(main), g)
    folds, steps, plane, family = surveyed(dict(id=uid, g=g), folder)
    return dict(
        id=uid,
        town=row["region"],
        tile=row["tile"],
        photo=row["image"]["sha256"],
        g=g,
        usage=usage,
        source="swissBUILDINGS3D",
        policy=role,
        family=family,
        plane=bool(plane),
        light=measured,
        levelCount=len(levels),
        levels=[dict(high=high, low=low, outline=mapping(p)) for high, low, p in levels],
        folds={k: (np.asarray(v) / g).tolist() for k, v in folds.items()},
        steps=(np.asarray(steps) / g).tolist(),
        outsideTopM2=round((full.area - main.area) * g * g, 3),
    )


def save_frozen(path, data):
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Frozen evaluation file differs. Review before versioning " + path.name)
    if not path.exists():
        path.write_bytes(data)


def development():
    """Enrich the disjoint terrace training and calibration sets with the same survey targets."""
    from . import terrace_samples as archive
    from .shadow_eave_sources import PRIOR

    dest = OUT / "development"
    dest.mkdir(exist_ok=True)
    with gzip.open(PRIOR / "cases.jsonl.gz") as f:
        held = [(c["id"], c["tile"], c["sha"]) for c in map(json.loads, f)]
    with gzip.open(OUT / "annotations.jsonl.gz") as f:
        held.extend((c["id"], c["tile"], c["photo"]) for c in map(json.loads, f))
    ids, tiles, photos = map(set, zip(*held, strict=True))
    summary = {}
    for part, source_tiles in [("train", archive.TRAIN), ("validation", archive.CALIBRATE)]:
        unique = {}
        for prefix in ("", "step", "annex"):
            for file in sorted((archive.WORK / (prefix + part)).glob("*/inputs.json")):
                for r in read(file):
                    uid = r["id"]
                    if uid in unique:
                        if unique[uid][0] != r:
                            raise ValueError("Conflicting duplicate " + uid)
                        continue
                    unique[uid] = (r, file.parent)
        tile_ids = {r["tile"] for r, _ in unique.values()}
        hashes = {r["photo"] for r, _ in unique.values()}
        if (
            tile_ids != set(source_tiles)
            or tile_ids & tiles
            or ids.intersection(unique)
            or hashes & photos
            or len(hashes) != len(unique)
        ):
            raise ValueError("Tile, photograph or building overlap in " + part)
        ids.update(unique)
        tiles.update(tile_ids)
        photos.update(hashes)
        rows = []
        for uid, (r, folder) in unique.items():
            photo = folder / (uid + ".png")
            source = dict(
                id=uid,
                region=None,
                tile=r["tile"],
                metresPerPixel=r["g"],
                image=dict(path=str(photo), sha256=r["photo"]),
                eave=dict(ring=r["ring"], holes=r["holes"]),
            )
            ref = annotate(source, part)
            if ref["policy"] == "review":
                continue
            rows.append(dict(input=source, reference=ref))
        path = dest / (part + ".jsonl.gz")
        save_frozen(
            path,
            gzip.compress(
                "".join(
                    json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n" for x in rows
                ).encode(),
                mtime=0,
            ),
        )
        summary[part] = dict(
            sha256=digest(path),
            tiles=sorted(tile_ids),
            unique=len(unique),
            retained=len(rows),
            policy=Counter(x["reference"]["policy"] for x in rows),
            darkExtensions=sum(x["reference"]["light"]["darkExtension"] for x in rows),
        )
        print(part, summary[part], flush=True)
    save_frozen(dest / "manifest.json", (json.dumps(summary, indent=2) + "\n").encode())


def build():
    cv2.setNumThreads(1)
    inputs = ROOT / "roster.json"
    rows = read(inputs)
    seal = read(ROOT / "predictions.json")
    if (
        seal["roster"] != digest(inputs)
        or seal["model"] != digest(Path(model.__file__))
        or set(seal["roofs"]) != {r["id"] for r in rows}
        or len(rows) != len(seal["roofs"])
    ):
        raise ValueError("Predict the complete roster before opening any references")
    old = prior()
    if set(old) & set(seal["roofs"]) or set(old.values()).intersection(
        r["image"]["sha256"] for r in rows
    ):
        raise ValueError("Previous case repeated")
    sources = {}
    for folder in sorted(p.parent for p in ROOT.glob("*/*/source.json")):
        spec = read(folder / "source.json")
        sources[spec["tile"]] = dict(
            manifest=spec,
            answers=digest(folder / "answers.json"),
            sample=read(folder / "selection.json"),
        )
    labels = []
    for i, r in enumerate(rows, 1):
        labels.append(annotate(r))
        if i % 200 == 0:
            print(i, "labelled", flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / "annotations.jsonl.gz"
    raw = "".join(
        json.dumps(s, separators=(",", ":"), allow_nan=False) + "\n" for s in labels
    ).encode()
    save_frozen(file, gzip.compress(raw, mtime=0))
    save_frozen(OUT / "inputs.json.gz", gzip.compress(inputs.read_bytes(), mtime=0))
    info = dict(
        count=len(rows),
        labels=digest(file),
        inputs=digest(OUT / "inputs.json.gz"),
        sources=sources,
        use="evaluation-only",
        baseline=seal["model"],
        cases=Counter(r["policy"] for r in labels),
    )
    save_frozen(OUT / "manifest.json", (json.dumps(info, separators=(",", ":")) + "\n").encode())
    print(info["cases"], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    if parser.parse_args().development:
        development()
    else:
        build()
