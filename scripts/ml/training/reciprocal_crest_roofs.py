"""Make an independent confirmation set after the two-flight comparison, by exterior only."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from . import joined_gable_roofs as earlier

cases, old, native = earlier.cases, earlier.old, earlier.native
OUT = earlier.OUT / "reciprocal"
WORK = earlier.WORK / "reciprocal"


def prepare():
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    seen, _ = native.seen_roofs()
    for folder in (earlier.PARENT, earlier.previous.PARENT, earlier.OUT):
        for rows in old.read(folder / "registration.json").values():
            if isinstance(rows, list):
                seen.update(r[k] for r in rows for k in ("source", "peer"))
    seen.update(r["id"] for r in old.read(earlier.previous.PARENT / "surface-training-photos.json"))
    test_tiles = sorted({r["tile"] for r in old.read(earlier.OUT / "registration.json")["fresh"]})
    if not (OUT / "confirmation-roofs.json").exists():
        plan = [
            p
            for t in test_tiles
            for p in native.pick(("independent-reciprocal-check", t, seen, 55))
        ]
        if not plan or len({r[k] for r in plan for k in ("source", "peer")}) != 2 * len(plan):
            raise ValueError("Invalid confirmation roster")
        old.corpus.save(OUT / "confirmation-roofs.json", plan)
    plan = old.read(OUT / "confirmation-roofs.json")
    training = {r["id"] for r in old.read(earlier.OUT / "fresh-photos.json")}
    if training & {r[k] for r in plan for k in ("source", "peer")}:
        raise ValueError("Overlap with initial test")
    rows = [
        q
        for t in test_tiles
        for q in native.single_crops(
            ("reciprocal-confirmation", t, [r for r in plan if r["tile"] == t])
        )
        if any(p["tile"] == t for p in plan)
    ]
    role = native.data.data.roofs.ROLE
    native.data.old.roofs.source.vectors.make_maps(
        [
            (
                role,
                dict(
                    native.data.data.roofs.clean(r),
                    id="boundary-" + r["id"] + "-" + r["image"]["sha256"][:12],
                ),
            )
            for r in rows
        ]
    )
    primary = {p["source"] for p in plan}
    with ProcessPoolExecutor(5) as pool:
        drawings = list(
            pool.map(
                native.detect,
                [(r, "source" if r["id"] in primary else "peer") for r in rows],
                chunksize=2,
            )
        )
    if any("error" in d for d in drawings):
        raise ValueError("Independent upstream roof drawing failed")
    for r, d in zip(rows, drawings, strict=True):
        with rasterio.open(r["sourcePath"]) as ds, Image.open(r["image"]["path"]) as im:
            if earlier.sha(Path(r["image"]["path"])) != r["image"]["sha256"] or not np.array_equal(
                ds.read((1, 2, 3), window=Window(*r["window"])).transpose(1, 2, 0), np.asarray(im)
            ):
                raise ValueError("Aerial did not match its native image")
        d.update(chip=r["image"]["sha256"])
    old.corpus.save(OUT / "confirmation-photos.json", rows)
    old.corpus.jsonl(OUT / "confirmation-upstream.jsonl", drawings)
    print(len(plan), "roof pairs", len(rows), "verified original photographs", flush=True)


def records(panel):
    if panel != "confirmation":
        return earlier.records(panel)
    rows = {r["id"]: r for r in old.read(OUT / "confirmation-photos.json")}
    sketches = {r["id"]: r for r in old.corpus.records(OUT / "confirmation-upstream.jsonl")}
    out = []
    for pair in old.read(OUT / "confirmation-roofs.json"):
        a, b = [rows[pair[k]] for k in ("source", "peer")]
        sw, pw = np.array(a["window"]), np.array(b["window"])
        lo = np.minimum(sw[:2], pw[:2])
        hi = np.maximum(sw[:2] + sw[2:], pw[:2] + pw[2:])
        origin = np.array(a["pixelOrigin"]) + sw[:2] - lo
        if any(v["image"]["sha256"] != sketches[v["id"]]["chip"] for v in (a, b)):
            raise ValueError("Native drawing is stale")
        out.append(
            dict(
                **pair,
                g=0.1,
                photo=a["sourcePath"],
                origin=origin.tolist(),
                window=[*lo.tolist(), *(hi - lo).tolist()],
                sourceEave=cases.ctx.shifted(cases.prior.footprint(a["eave"]), sw[:2] - lo),
                peerEave=cases.ctx.shifted(
                    cases.prior.footprint(b["eave"]), origin - np.asarray(b["pixelOrigin"])
                ),
                sourceLines=cases.ctx.shift_lines(sketches[a["id"]]["lines"], sw[:2] - lo),
                peerLines=cases.ctx.shift_lines(sketches[b["id"]]["lines"], pw[:2] - lo),
            )
        )
    return out


if __name__ == "__main__":
    prepare()
