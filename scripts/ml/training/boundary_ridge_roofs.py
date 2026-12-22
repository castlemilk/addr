"""Register touching roof pairs by exterior geometry and preserve their original native image windows."""

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely import STRtree, union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from .. import ridge_adjoining_roof as prior
from . import crest_context_evaluation as context
from .notched_surface_corpus import store_image

data = context.data
old = data.old
native = data.data.native
OUT = Path("docs/mooroolbark-residential/vicmap-boundary-ridges")
WORK = Path(".run/vicmap-boundary-ridges")
PARENT = data.data.PARENT.parent / "4935a063f09693ac"
sha = prior.base.core.parent.whole.sha


def shared_pairs(tile, excluded):
    polys = []
    keys = []
    for uid, mesh in native.source.survey(tile).items():
        if uid in excluded:
            continue
        arr = np.asarray(mesh)
        if np.min(arr[:, :, :2]) < 4 or np.max(arr[:, :, :2]) > 996:
            continue
        rim = union_all([Polygon(t[:, :2]) for t in arr]).simplify(0.45, preserve_topology=True)
        if (
            rim.geom_type == "Polygon"
            and rim.is_valid
            and 35 <= rim.area < 900
            and max(np.ptp(rim.exterior.coords, axis=0)) < 48
        ):
            keys.append(uid)
            polys.append(rim)
    tree = STRtree(polys)
    pairs = []
    for i, a in enumerate(polys):
        for j in tree.query(a.buffer(0.145)):
            if j <= i:
                continue
            b = polys[j]
            if (
                a.distance(b) > 0.145
                or a.intersection(b).area > 0.8
                or a.boundary.intersection(b.boundary.buffer(0.16)).length < 1.8
            ):
                continue
            pairs.append(tuple(sorted([keys[i], keys[j]])))
    return pairs, dict(zip(keys, polys, strict=True))


def seen_roofs():
    seen = set()
    chips = set()
    for s in data.data.SPLITS:
        for r in data.data.photos(s):
            seen.add(r["id"])
            chips.add(r["image"]["sha256"])
    for r in data.rows():
        seen.add(r["id"])
        chips.add(r["image"]["sha256"])
    for r in old.corpus.records(context.OUT / "fresh-context.jsonl"):
        seen.update([r["id"], *r["neighbours"]])
    for r in old.corpus.records(context.OUT / "independent-adjoining-drawings.jsonl"):
        seen.add(r["id"])
        chips.add(r["chip"])
    for r in old.corpus.records(data.data.PARENT / "paired-confirmation/drawings.jsonl"):
        seen.add(r["id"])
        chips.add(r["chip"])
    for f in data.data.roofs.cases.corpus.SURVEY.glob("*.jsonl"):
        for r in old.corpus.records(f):
            seen.add(r["id"])
            if "image" in r:
                chips.add(r["image"]["sha256"])
    for folder, dirs, files in os.walk(".run"):
        if folder == str(WORK):
            dirs.clear()
            continue
        for name in files:
            start = name.find("ID_")
            if start >= 0:
                seen.add(name[start : start + 39])
    return seen, chips


def pick(job):
    split, tile, excluded, limit = job
    cv2.setNumThreads(1)
    pairs, _ = shared_pairs(tile, excluded)
    salt = "native-boundary-joins-v1/" + split + "/"
    pairs.sort(key=lambda ab: hashlib.sha256((salt + "/".join(ab)).encode()).digest())
    selected = []
    taken = set()
    for a, b in pairs:
        if a in taken or b in taken:
            continue
        taken.update((a, b))
        selected.append(dict(tile=tile, source=a, peer=b))
        if len(selected) == limit:
            break
    return selected


def reserve():
    if (OUT / "registration.json").exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    earlier = old.read(data.data.OUT / "registration.json")
    seen, _ = seen_roofs()
    cells = {s: earlier[s]["cells"] for s in ("train", "dev")}
    cells["fresh"] = sorted(
        set(native.source.bank.source_sets()) - set(cells["train"]) - set(cells["dev"])
    )
    jobs = [
        (s, t, seen if s == "fresh" else set(), {"train": 53, "dev": 36, "fresh": 12}[s])
        for s, tiles in cells.items()
        for t in tiles
    ]
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(pick, jobs))
    reg = {
        s: [
            r
            for (split, _, _, _), part in zip(jobs, parts, strict=True)
            if split == s
            for r in part
        ]
        for s in cells
    }
    for s in reg:
        print(s, len(reg[s]), len({r["tile"] for r in reg[s]}), "tiles", flush=True)
    used = set()
    for s, rows in reg.items():
        ids = {r[k] for r in rows for k in ("source", "peer")}
        if ids & used or (s == "fresh" and ids & seen):
            raise ValueError("Reused building")
        used |= ids
    old.corpus.save(OUT / "registration.json", reg)


def make_window(fields, rim, img, origin, window):
    poly = affine_transform(rim, [10.0, 0, 0, -10.0, *origin])
    return dict(id=fields, eave=context.shifted(poly, [0, 0]), window=window, image=img)


def single_crops(job):
    split, tile, pairs = job
    cv2.setNumThreads(1)
    roofs = set(v[k] for v in pairs for k in ("source", "peer"))
    geo = native.source.survey(tile)
    spec = native.source.bank.source_sets()[tile]
    path = Path(spec["folder"]) / (tile + ".tif")
    native.source.bank.aerial.survey.verify(path, spec["primary"])
    results = []
    with rasterio.open(path) as src:
        if src.res != (0.1, 0.1):
            raise ValueError("Expected a native ten-centimetre aerial")
        for uid in sorted(roofs):
            rim = union_all([Polygon(t[:, :2]) for t in np.asarray(geo[uid])])
            o = rim.bounds
            lo = np.floor([o[0] * 10 - 50, (1000 - o[3]) * 10 - 50]).astype(int)
            hi = np.ceil([o[2] * 10 + 50, (1000 - o[1]) * 10 + 50]).astype(int)
            lo = np.maximum(0, lo)
            hi = np.minimum(10000, hi)
            win = Window(*lo.tolist(), *(hi - lo).tolist())
            im = Image.fromarray(src.read((1, 2, 3), window=win).transpose(1, 2, 0))
            origin = np.array([-lo[0] - 0.5, 10000 - lo[1] - 0.5])
            origin += native.source.bank.aerial.register_eaves(
                im, affine_transform(rim, [10, 0, 0, -10, *origin]), 0.1
            )
            dest = WORK / "originals" / split / (uid + ".png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest)
            row = make_window(
                uid,
                rim.simplify(0.45, preserve_topology=True),
                store_image(dest, sha(dest)),
                origin,
                list(win.flatten()),
            )
            roof = prior.footprint(row["eave"])
            if roof is None:
                if split == "surface-train":
                    continue
                raise ValueError("Split registered outline " + uid)
            row.update(
                eave=context.shifted(roof, [0, 0]),
                metresPerPixel=0.1,
                spatialGroup=tile,
                source="Swiss roof survey",
                sourceSha256=spec["primary"]["sha256"],
                sourcePath=str(path),
                pixelOrigin=origin.tolist(),
            )
            results.append(row)
    return results


def detect(job):
    r, kind = job
    cv2.setNumThreads(1)
    role = data.data.roofs.ROLE
    key = "boundary-" + r["id"] + "-" + r["image"]["sha256"][:12]
    row = dict(data.data.roofs.clean(r), id=key)
    _, error = data.data.prior.prepare_native((role, row))
    if error:
        return dict(id=r["id"], lines=[], error=error)
    raw = data.data.roofs.baseline(row)
    b = data.data.previous((role, row, data.data.prior.replay((role, row, raw))))
    im, shape, g = old.fit.field.photo_roof(role, row)
    baseline = (b["lines"], b["edits"], b["mapping"])
    before = prior.base.prior.refine(im, shape, g, b["upstream"], baseline)[0]
    after = (
        prior.base.refine(im, shape, g, b["upstream"], baseline, before)[0]
        if kind == "source"
        else before
    )
    return dict(
        id=r["id"],
        lines=[
            dict(kind=q["kind"], points=q["points"], score=q.get("score", 0.5))
            for q in after
            if q["kind"] == "ridge"
        ],
    )


def prepare(split):
    records = old.read(OUT / "registration.json")[split]
    groups = {}
    for p in records:
        groups.setdefault(p["tile"], []).append(p)
    with ProcessPoolExecutor(5) as pool:
        rows = [
            r
            for part in pool.map(single_crops, [(split, t, ls) for t, ls in groups.items()])
            for r in part
        ]
    old.corpus.save(OUT / (split + "-photos.json"), rows)
    if split == "fresh":
        _, chips = seen_roofs()
        if any(r["image"]["sha256"] in chips for r in rows):
            raise ValueError("Reused photograph in fresh pairs")
    role = data.data.roofs.ROLE
    jobs = [
        (
            role,
            dict(
                data.data.roofs.clean(r), id="boundary-" + r["id"] + "-" + r["image"]["sha256"][:12]
            ),
        )
        for r in rows
    ]
    data.old.roofs.source.vectors.make_maps(jobs)
    sources = {v["source"] for v in records}
    with ProcessPoolExecutor(6) as pool:
        draws = list(
            pool.map(
                detect, [(r, "source" if r["id"] in sources else "peer") for r in rows], chunksize=2
            )
        )
    for d, r in zip(draws, rows, strict=True):
        d.update(chip=r["image"]["sha256"], window=r["window"])
    old.corpus.jsonl(OUT / (split + "-roof-drawings.jsonl"), draws)
    print(
        split,
        "sealed independent drawings",
        len(draws),
        "failures",
        sum("error" in q for q in draws),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("reserve", "fresh", "train", "dev"))
    s = p.parse_args().split
    if s == "reserve":
        reserve()
    else:
        prepare(s)
