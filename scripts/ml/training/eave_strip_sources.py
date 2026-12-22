"""Add upper/lower examples from the same training and calibration tiles, excluding holdouts."""

import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import terrace_samples as tiles
from .annotate_shadow_eaves import annotate, classify, save_frozen
from .backtest_shadow_eaves import OUT as BENCH
from .backtest_shadow_eaves import PRIOR, load, stream
from .predict_shadow_eaves import digest, read, write
from .shadow_eave_reference import surface

WORK = Path(".run/eave-strips")
OUT = Path("docs/mooroolbark-residential/eave-strips")


def collect(task):
    part, tile, protected = task
    taken = {r["id"] for path in tiles.WORK.glob("*/" + tile + "/inputs.json") for r in read(path)}
    selected = set()
    census = tiles.survey(tile)
    for uid, raw in census.items():
        if uid in protected or uid in taken or not 4 <= len(raw) <= 160:
            continue
        xy = np.asarray(raw)[:, :, :2].reshape(-1, 2)
        if xy.min() < 7 or xy.max() > 993 or np.ptp(xy, axis=0).max() > 53:
            continue
        levels = surface(raw, [0, 0], 1)
        if len(levels) < 2:
            continue
        role, full = classify(levels, 1)
        if role == "separate" and full.geom_type == "Polygon" and 45 < full.area < 900:
            selected.add(uid)
    folder = WORK / part / tile
    if not (folder / "inputs.json").exists():
        with patch.object(tiles, "WORK", WORK):
            tiles.new_tile(
                (part, tile, set(census) - selected), quotas=dict(low=999, mixed=999, pitched=999)
            )
    samples = []
    for row in read(folder / "inputs.json"):
        uid = row["id"]
        if uid not in selected:
            raise ValueError("Split drift " + uid)
        src = dict(
            id=uid,
            tile=tile,
            region=None,
            metresPerPixel=row["g"],
            image=dict(path=str(folder / (uid + ".png")), sha256=row["photo"]),
            eave=dict(ring=row["ring"], holes=row["holes"]),
        )
        label = annotate(src, part)
        if label["policy"] == "separate":
            samples.append(dict(input=src, reference=label))
    print(part, tile, len(samples), flush=True)
    return samples


def build():
    _, new, prior, _ = load()
    ids = {r["id"] for r in prior + new} | tiles.reserved() | tiles.bank.previous_roofs()
    hashes = {r["image"]["sha256"] for r in prior + new}
    held = {r["tile"] for r in stream(PRIOR / "cases.jsonl.gz")} | {r["tile"] for r in new}
    data = {}
    for part in ("train", "validation"):
        for r in stream(BENCH / "development" / (part + ".jsonl.gz")):
            ids.add(r["input"]["id"])
            hashes.add(r["input"]["image"]["sha256"])
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for part, roster in (("train", tiles.TRAIN), ("validation", tiles.CALIBRATE)):
            if set(roster) & held:
                raise ValueError("Evaluation or calibration tile in sample")
            held.update(roster)
            jobs = [(part, tile, ids) for tile in roster]
            samples = [s for batch in pool.map(collect, jobs) for s in batch]
            for s in samples:
                r = s["input"]
                if r["id"] in ids or r["image"]["sha256"] in hashes:
                    raise ValueError("Duplicate roof or photo")
                ids.add(r["id"])
                hashes.add(r["image"]["sha256"])
            file = OUT / (part + "-extra.jsonl.gz")
            raw = "".join(
                json.dumps(s, separators=(",", ":"), allow_nan=False) + "\n" for s in samples
            ).encode()
            save_frozen(file, gzip.compress(raw, mtime=0))
            dark = [r["reference"] for r in samples if r["reference"]["light"]["darkExtension"]]
            data[part] = dict(
                sha=digest(file),
                n=len(samples),
                dark=len(dark),
                darkHipCounts=Counter(len(r["folds"]["hip"]) for r in dark),
                tiles=roster,
            )
            print(data[part], flush=True)
    write(OUT / "additional.json", data)


AUDIT_TILES = (
    "2592-1204",
    "2618-1205",
    "2622-1197",
    "2625-1199",
    "2626-1198",
    "2627-1198",
    "2631-1197",
)


def crop_audit(tile):
    dest = WORK / "audit" / tile
    if not (dest / "answers.json").exists():
        with patch.object(tiles, "WORK", WORK):
            tiles.new_tile(
                ("audit", tile, set()), quotas=dict(low=10000, mixed=10000, pitched=10000)
            )
    print(tile, len(read(dest / "inputs.json")), flush=True)


def confirmation(audit=False):
    """Additional photos from previous roof-family studies, held out from this detector."""
    _, fresh, archive, _ = load()
    ids = {r["id"] for r in fresh + archive}
    hashes = {r["image"]["sha256"] for r in fresh + archive}
    tiles_used = {r["tile"] for r in fresh} | {r["tile"] for r in stream(PRIOR / "cases.jsonl.gz")}
    for part in ("train", "validation"):
        for file in (
            BENCH / "development" / (part + ".jsonl.gz"),
            OUT / (part + "-extra.jsonl.gz"),
        ):
            for item in stream(file):
                r = item["input"]
                ids.add(r["id"])
                hashes.add(r["image"]["sha256"])
                tiles_used.add(r["tile"])
    rows = []
    if audit:
        for r in stream(OUT / "confirmation-inputs.jsonl.gz"):
            ids.add(r["id"])
            hashes.add(r["image"]["sha256"])
            tiles_used.add(r["tile"])
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(crop_audit, AUDIT_TILES))
        folders = [WORK / "audit" / t / "inputs.json" for t in AUDIT_TILES]
        prefix = "audit"
    else:
        folders = [
            f
            for group in (
                "fresh",
                "confirmation",
                "final",
                "planepitchedtest",
                "planepitchedconfirm",
            )
            for f in sorted((tiles.WORK / group).glob("*/inputs.json"))
        ]
        prefix = "confirmation"
    for path in folders:
        for r in read(path):
            uid = r["id"]
            if uid in ids or r["photo"] in hashes or r["tile"] in tiles_used:
                raise ValueError("Repeated case " + uid)
            rows.append(
                dict(
                    id=uid,
                    tile=r["tile"],
                    region=None,
                    metresPerPixel=r["g"],
                    image=dict(path=str(path.parent / (uid + ".png")), sha256=r["photo"]),
                    eave=dict(ring=r["ring"], holes=r["holes"]),
                )
            )
            hashes.add(r["photo"])
            ids.add(uid)
    if not audit and len(rows) != 838:
        raise ValueError("Missing confirmation data")
    for name, items in (
        (prefix + "-inputs", rows),
        (prefix + "-labels", map(annotate, rows)),
    ):
        raw = "".join(
            json.dumps(s, separators=(",", ":"), allow_nan=False) + "\n" for s in items
        ).encode()
        save_frozen(OUT / (name + ".jsonl.gz"), gzip.compress(raw, mtime=0))
    print("Additional test", len(rows), "separate roofs")


if __name__ == "__main__":
    build()
    confirmation()
    confirmation(audit=True)
