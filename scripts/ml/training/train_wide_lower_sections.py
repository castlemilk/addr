"""Test a second classifier using wider negatives in the training and calibration splits."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import blind_lower_sections as wide
from .collect_lower_sections import WORK, digest, read, split_check, write
from .lower_section_neighbours import locations


def run(job):
    source, allow, dest = job
    return wide.tile_batch((source, set()), allowed=allow, output=dest)


def prepare():
    import hashlib

    splits = split_check()
    maps = locations()
    reserved = {p.name[:9] for name in wide.TILES for p in Path(name).glob("*.roofs.json")}
    for group in ("train", "calibration"):
        root = WORK / ("wide-" + group)
        root.mkdir(exist_ok=True)
        photos = read(WORK / (group + "-images.json"))["photos"]
        positive = {
            x["uid"] for x in read(WORK / (group + ".json"))["rows"] if x["kind"] == "level"
        }
        keys = defaultdict(set)
        for uid, r in photos.items():
            if r["tile"] in reserved:
                raise ValueError("Shared tile")
            if (
                group == "train"
                and uid not in positive
                and hashlib.sha256(uid.encode()).digest()[0] >= 70
            ):
                continue
            keys[r["tile"]].add(uid)
        reserved.update(keys)
        tasks = []
        for tile, allow in sorted(keys.items()):
            (path,) = maps[tile]
            tasks.append((path, allow, root))
        with ProcessPoolExecutor(3) as pool:
            stats = [v for v in pool.map(run, tasks) if v]
        write(
            root / "manifest.json",
            dict(tiles=stats, source=digest(Path(wide.__file__)), split=splits[group]),
        )
        print(group, sum(r[3] for r in stats), sum(r[2] - r[3] for r in stats))


if __name__ == "__main__":
    prepare()
