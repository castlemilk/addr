"""Reserve never-used adjoining buildings by exterior alone and bind the two original flights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from . import drainage_roof_samples as flights
from . import ridge_selection_roofs as previous

cases, native, old = previous.cases, previous.data, previous.old
OUT = Path("docs/mooroolbark-residential/vicmap-joined-gables")
WORK = Path(".run/vicmap-joined-gables")
PARENT = previous.PARENT.parent / "09737e01ae2b60d0"
sha = previous.sha


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    seen, chips = native.seen_roofs()
    for folder in (previous.PARENT, PARENT):
        for split, rows in old.read(folder / "registration.json").items():
            seen.update(r[k] for r in rows for k in ("source", "peer"))
            chips.update(r["image"]["sha256"] for r in old.read(folder / (split + "-photos.json")))
    seen.update(r["id"] for r in old.read(previous.PARENT / "surface-training-photos.json"))
    cells = sorted({r["tile"] for r in old.read(previous.PARENT / "registration.json")["fresh"]})
    dest = OUT / "registration.json"
    if dest.exists():
        return
    with ProcessPoolExecutor(5) as pool:
        rows = [
            r
            for g in pool.map(native.pick, [("gable-recovery-fresh", t, seen, 65) for t in cells])
            for r in g
        ]
    ids = {r[k] for r in rows for k in ("source", "peer")}
    if not rows or ids & seen or len(ids) != 2 * len(rows):
        raise ValueError("Fresh pair membership changed")
    old.corpus.save(dest, dict(parent=PARENT.name, fresh=rows))
    print(
        "Reserved",
        len(rows),
        "pairs in",
        len({r["tile"] for r in rows}),
        "held-out tiles",
        flush=True,
    )


def prepare():
    pairs = old.read(OUT / "registration.json")["fresh"]
    cells = sorted({r["tile"] for r in pairs})
    with ProcessPoolExecutor(min(4, len(cells))) as pool:
        records = [
            r
            for group in pool.map(
                native.single_crops,
                [("joined-gable-test", t, [p for p in pairs if p["tile"] == t]) for t in cells],
            )
            for r in group
        ]
    old.corpus.save(OUT / "fresh-photos.json", records)
    role = native.data.data.roofs.ROLE
    jobs = [
        (
            role,
            dict(
                native.data.data.roofs.clean(r),
                id="boundary-" + r["id"] + "-" + r["image"]["sha256"][:12],
            ),
        )
        for r in records
    ]
    native.data.old.roofs.source.vectors.make_maps(jobs)
    source = {p["source"] for p in pairs}
    with ProcessPoolExecutor(6) as pool:
        draws = list(
            pool.map(
                native.detect,
                [(r, "source" if r["id"] in source else "peer") for r in records],
                chunksize=2,
            )
        )
    for r, d in zip(records, draws, strict=True):
        if "error" in d:
            raise ValueError((r["id"], d["error"]))
        d.update(chip=r["image"]["sha256"], window=r["window"])
    old.corpus.jsonl(OUT / "fresh-roof-drawings.jsonl", draws)
    print(len(draws), "independent upstream drawings", flush=True)


def records(split):
    if split == "review":
        return previous.records("previous")
    if split == "offset":
        return previous.records("fresh")
    if split != "fresh":
        return previous.records(split)
    rows = {r["id"]: r for r in old.read(OUT / "fresh-photos.json")}
    lines = {q["id"]: q for q in old.corpus.records(OUT / "fresh-roof-drawings.jsonl")}
    result = []
    for p in old.read(OUT / "registration.json")["fresh"]:
        a, b = [rows[p[k]] for k in ("source", "peer")]
        aw, bw = np.array(a["window"]), np.array(b["window"])
        lo = np.minimum(aw[:2], bw[:2])
        hi = np.maximum(aw[:2] + aw[2:], bw[:2] + bw[2:])
        origin = np.asarray(a["pixelOrigin"]) + aw[:2] - lo
        for q in (a, b):
            if q["image"]["sha256"] != lines[q["id"]]["chip"]:
                raise ValueError("Changed native drawing")
        result.append(
            dict(
                **p,
                g=0.1,
                photo=a["sourcePath"],
                origin=origin.tolist(),
                window=[*lo.tolist(), *(hi - lo).tolist()],
                sourceEave=cases.ctx.shifted(cases.prior.footprint(a["eave"]), aw[:2] - lo),
                peerEave=cases.ctx.shifted(
                    cases.prior.footprint(b["eave"]), origin - np.asarray(b["pixelOrigin"])
                ),
                sourceLines=cases.ctx.shift_lines(lines[a["id"]]["lines"], aw[:2] - lo),
                peerLines=cases.ctx.shift_lines(lines[b["id"]]["lines"], bw[:2] - lo),
            )
        )
    return result


def second(r):
    with rasterio.open(flights.WORK / "second" / (r["tile"] + ".tif")) as ds:
        if ds.res != (r["g"], r["g"]):
            raise ValueError("Unequal native resolutions")
        return Image.fromarray(ds.read((1, 2, 3), window=Window(*r["window"])).transpose(1, 2, 0))


def verify():
    rows = old.read(OUT / "fresh-photos.json")
    cells = {r["spatialGroup"] for r in rows}
    ids = {r["id"] for r in rows}
    hashes = {r["image"]["sha256"] for r in rows}
    for folder, names in (
        (PARENT, ("train", "dev", "fresh")),
        (previous.PARENT, ("train", "dev", "fresh", "surface-training")),
    ):
        for name in names:
            for q in old.read(folder / (name + "-photos.json")):
                if (
                    q["id"] in ids
                    or q["image"]["sha256"] in hashes
                    or (name != "fresh" and q["spatialGroup"] in cells)
                ):
                    raise ValueError("Evaluation overlap")
    bank = native.native.source.bank
    for t in cells:
        spec = bank.source_sets()[t]
        bank.aerial.survey.verify(Path(spec["folder"]) / (t + ".tif"), spec["primary"])
        bank.aerial.survey.verify(flights.WORK / "second" / (t + ".tif"), spec["second"])
    for r in rows:
        with rasterio.open(r["sourcePath"]) as ds, Image.open(r["image"]["path"]) as photo:
            if sha(Path(r["image"]["path"])) != r["image"]["sha256"] or not np.array_equal(
                np.asarray(photo),
                ds.read((1, 2, 3), window=Window(*r["window"])).transpose(1, 2, 0),
            ):
                raise ValueError("Changed original")
    return len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "prepare"))
    {"reserve": reserve, "prepare": prepare}[p.parse_args().stage]()
