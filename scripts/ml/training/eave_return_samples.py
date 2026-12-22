"""Hold out entire Swiss map tiles for the corner reconstruction test."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from . import eave_choice_samples as older
from .predict_shadow_eaves import digest, read

OUT = older.OUT.parent / "eave-returns"
WORK = Path(".run/eave-returns")
REGIONS = (
    "simple-roof-valleys-v43",
    "roof-fold-refinement-v46/confirmation",
    "native-valleys-v49-1",
)


def reserved():
    prior = older.load()
    tiles, ids, hashes = older.reserved()
    for group in prior.values():
        for r in group:
            tiles.add(r["tile"])
            ids.add(r["id"])
            hashes.add(r["image"]["sha256"])
    return tiles, ids, hashes


def build(*, regions=REGIONS, output=OUT, workspace=WORK, reserve=reserved):
    from .annotate_shadow_eaves import save_frozen

    tiles, ids, hashes = reserve()
    tasks = []
    for region in regions:
        spec = read(OUT.parent / region / "source.json")
        root = Path(".run") / region / "unseen"
        for tile, photo in sorted(spec["tiles"].items()):
            if tile in tiles:
                continue
            tasks.append((("blind", tile, root, photo, spec["buildings"], region), ids))
            tiles.add(tile)
    output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(3) as pool:
        sources = list(pool.map(partial(older.earlier.crop, workspace=workspace), tasks))
    rows = []
    labels = []
    for s in sources:
        folder = workspace / "blind" / s["tile"]
        for r, z in zip(read(folder / "inputs.json"), read(folder / "labels.json"), strict=True):
            if (
                z["usage"] != "evaluation-only"
                or z["id"] != r["id"]
                or z["photo"] != r["image"]["sha256"]
            ):
                raise ValueError("Invalid reference")
            rows.append(r)
            labels.append(z)
    older.validate(rows, {s["tile"] for s in sources}, ids, hashes)
    manifest = dict(sources=sources, count=len(rows))
    for key, batch in (("inputs", rows), ("labels", labels)):
        path = output / (key + ".jsonl.gz")
        data = "".join(json.dumps(x, allow_nan=False, separators=(",", ":")) + "\n" for x in batch)
        save_frozen(path, gzip.compress(data.encode(), mtime=0))
        manifest[key] = digest(path)
    save_frozen(output / "sources.json", (json.dumps(manifest, indent=2) + "\n").encode())
    print(len(sources), len(rows), digest(output / "sources.json"))


SEAL = "99f4c140c9e91ee70b261a8f414a7e4bebd0896dd0b7d48ea2e6ab35eb7762c5"


def holdout(*, output=OUT, seal=SEAL, reserve=reserved):
    older.verify(output / "sources.json", seal)
    manifest = read(output / "sources.json")
    for name in ("inputs", "labels"):
        older.verify(output / (name + ".jsonl.gz"), manifest[name])
    tiles, ids, hashes = reserve()
    allowed = {r["tile"] for r in manifest["sources"]}
    if allowed & tiles or len(allowed) != len(manifest["sources"]):
        raise ValueError("Not a new map tile")
    rows = list(older.stream(output / "inputs.jsonl.gz"))
    if len(rows) != manifest["count"]:
        raise ValueError("Missing holdout images")
    older.validate(rows, allowed, ids, hashes)
    return rows


if __name__ == "__main__":
    build()
