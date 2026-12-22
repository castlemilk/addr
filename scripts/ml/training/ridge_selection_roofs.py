"""Register disjoint adjoining roof pairs from exterior outlines and replay their native photographs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from . import boundary_ridge_cases as cases

old, data = cases.old, cases.data
OUT = Path("docs/mooroolbark-residential/vicmap-ridge-selection")
WORK = Path(".run/vicmap-ridge-selection")
PARENT = data.PARENT.parent / "37a7c578cd841beb"
sha = data.sha


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if (OUT / "registration.json").exists():
        return
    prior = old.read(PARENT / "registration.json")
    seen, _ = data.seen_roofs()
    used = {p[k] for rows in prior.values() for p in rows for k in ("source", "peer")}
    used.update(r["id"] for r in old.read(PARENT / "surface-training-photos.json"))
    cells = {s: sorted({p["tile"] for p in prior[s]}) for s in prior}
    jobs = [
        (
            "ridge-selection-" + s,
            t,
            used | seen if s == "fresh" else used,
            {"train": 82, "dev": 43, "fresh": 18}[s],
        )
        for s in ("train", "dev", "fresh")
        for t in cells[s]
    ]
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(data.pick, jobs))
    result = {
        s: [
            r
            for (split, _, _, _), group in zip(jobs, parts, strict=True)
            if split == "ridge-selection-" + s
            for r in group
        ]
        for s in cells
    }
    for s, rows in result.items():
        ids = {r[k] for r in rows for k in ("source", "peer")}
        if ids & used or len(ids) != 2 * len(rows):
            raise ValueError("Reused roof")
        if s == "fresh" and ids & seen:
            raise ValueError("Previously seen test roof")
        used.update(ids)
        print(s, len(rows), "pairs", len({r["tile"] for r in rows}), "cells", flush=True)
    old.corpus.save(OUT / "registration.json", result)


def prepare(split):
    pairs = old.read(OUT / "registration.json")[split]
    groups = {}
    for r in pairs:
        groups.setdefault(r["tile"], []).append(r)
    with ProcessPoolExecutor(6) as pool:
        rows = [
            r
            for segment in pool.map(
                data.single_crops, [("selection-" + split, t, group) for t, group in groups.items()]
            )
            for r in segment
        ]
    old.corpus.save(OUT / (split + "-photos.json"), rows)
    role = data.data.data.roofs.ROLE
    jobs = [
        (
            role,
            dict(
                data.data.data.roofs.clean(r),
                id="boundary-" + r["id"] + "-" + r["image"]["sha256"][:12],
            ),
        )
        for r in rows
    ]
    data.data.old.roofs.source.vectors.make_maps(jobs)
    sources = {r["source"] for r in pairs}
    with ProcessPoolExecutor(6) as pool:
        draws = list(
            pool.map(
                data.detect,
                [(r, "source" if r["id"] in sources else "peer") for r in rows],
                chunksize=2,
            )
        )
    for r, d in zip(rows, draws, strict=True):
        d.update(chip=r["image"]["sha256"], window=r["window"])
    old.corpus.jsonl(OUT / (split + "-roof-drawings.jsonl"), draws)
    print(
        split, len(draws), "roof drawings", sum("error" in d for d in draws), "failures", flush=True
    )


def records(split):
    if split == "previous":
        return cases.records("fresh")
    pairs = old.read(OUT / "registration.json")[split]
    rows = {r["id"]: r for r in old.read(OUT / (split + "-photos.json"))}
    draws = {v["id"]: v for v in old.corpus.records(OUT / (split + "-roof-drawings.jsonl"))}
    result = []
    for p in pairs:
        a, b = [rows[p[k]] for k in ("source", "peer")]
        sw, pw = np.array(a["window"]), np.array(b["window"])
        lo = np.minimum(sw[:2], pw[:2])
        hi = np.maximum(sw[:2] + sw[2:], pw[:2] + pw[2:])
        org = np.asarray(a["pixelOrigin"]) + sw[:2] - lo
        for row in (a, b):
            if draws[row["id"]]["chip"] != row["image"]["sha256"] or "error" in draws[row["id"]]:
                raise ValueError("Missing or changed independent drawing")
        result.append(
            dict(
                **p,
                g=0.1,
                photo=a["sourcePath"],
                origin=org.tolist(),
                window=[*lo.tolist(), *(hi - lo).tolist()],
                sourceEave=cases.ctx.shifted(cases.prior.footprint(a["eave"]), sw[:2] - lo),
                peerEave=cases.ctx.shifted(
                    cases.prior.footprint(b["eave"]), org - np.asarray(b["pixelOrigin"])
                ),
                sourceLines=cases.ctx.shift_lines(draws[a["id"]]["lines"], sw[:2] - lo),
                peerLines=cases.ctx.shift_lines(draws[b["id"]]["lines"], pw[:2] - lo),
            )
        )
    return result


def verify_photos():
    fresh = old.read(OUT / "fresh-photos.json")
    ids = {q["id"] for q in fresh}
    chips = {q["image"]["sha256"] for q in fresh}
    cells = {q["spatialGroup"] for q in fresh}
    if len(ids) != len(fresh) or len(chips) != len(fresh):
        raise ValueError("Duplicate fresh image")
    for folder, names in (
        (OUT, ("train", "dev")),
        (PARENT, ("train", "dev", "fresh", "surface-training")),
    ):
        for name in names:
            for q in old.read(folder / (name + "-photos.json")):
                if q["id"] in ids or q["image"]["sha256"] in chips:
                    raise ValueError("Duplicate test roof or photo")
                if name != "fresh" and q["spatialGroup"] in cells:
                    raise ValueError("Test cell used in fitting")
    for q in fresh:
        with rasterio.open(q["sourcePath"]) as src, Image.open(q["image"]["path"]) as im:
            native = src.read((1, 2, 3), window=Window(*q["window"])).transpose(1, 2, 0)
            if sha(Path(q["image"]["path"])) != q["image"]["sha256"] or not np.array_equal(
                np.asarray(im), native
            ):
                raise ValueError("Source photograph changed")
    return len(fresh)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reserve", "train", "dev", "fresh"))
    stage = parser.parse_args().stage
    if stage == "reserve":
        reserve()
    else:
        prepare(stage)
