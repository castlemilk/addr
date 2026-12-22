"""Build exclusion geometry for known *other* buildings in the source frame.

The classifier never sees these or any survey coordinates. Ignore every triangle of
the target building. Retain the existing pixel registration for its neighbours.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely import STRtree, area, box, from_wkb, polygons, to_wkb, union_all

from .collect_lower_sections import GROUPS, WORK, digest, read, write


def locations():
    files = defaultdict(list)
    for name in (WORK / "maps.txt").read_text().splitlines():
        path = Path(name)
        files[path.name.split(".")[0]].append(path)
    return files


def mapped(path, entries):
    tile = path.name.split(".")[0]
    sha = read(path.parent / "survey-partitions.json")["partitions"][tile]
    if digest(path) != sha:
        raise ValueError("Changed neighbour map")
    raw = read(path)
    uids = np.array([n for n, _ in raw])
    if not set(entries).issubset(uids):
        raise ValueError(("Missing footprint ID", tile))
    xy = [np.asarray(m)[:, :, :2] for n, m in raw]
    low = np.stack([a.min((0, 1)) for a in xy])
    high = np.stack([a.max((0, 1)) for a in xy])
    tree = STRtree(box(*low.T, *high.T))
    cache = {}
    result = {}
    for uid, (origin, size, g) in entries.items():
        sign = np.array([g, -g])
        corner = -origin * sign
        far = corner + size * sign
        nearby = tree.query(box(*np.minimum(corner, far), *np.maximum(corner, far)))
        others = []
        for i in sorted(nearby):
            if uids[i] == uid:
                continue
            if i not in cache:
                pieces = polygons(xy[i])
                cache[i] = union_all(pieces[area(pieces) > 1e-10])
            if not cache[i].is_empty:
                from shapely.affinity import affine_transform

                p = affine_transform(cache[i], [1 / g, 0, 0, -1 / g, *origin])
                others.append([str(uids[i]), to_wkb(p, hex=True)])
        result[uid] = others
    return result, sha


def prepare(group, files):
    from PIL import Image

    index = WORK / (group + "-images.json")
    pictures = read(index)["photos"]
    groups = defaultdict(dict)
    folders = defaultdict(dict)
    for uid, photo in pictures.items():
        folders[Path(photo["path"]).parent][uid] = photo
    for parent, items in folders.items():
        meta = read(parent / "answers.json")
        for uid, photo in items.items():
            with Image.open(photo["path"]) as im:
                groups[photo["tile"]][uid] = (
                    np.array(meta[uid]["pixelOrigin"]),
                    np.array(im.size),
                    0.125,
                )
    data = {}
    sources = {}
    for tile, entries in groups.items():
        (path,) = files[tile]
        more, sha = mapped(path, entries)
        data.update(more)
        sources[tile] = sha
    assert data.keys() == pictures.keys()
    write(
        WORK / (group + "-exclusions.json"),
        dict(photos=digest(index), code=digest(Path(__file__)), sources=sources, neighbours=data),
    )
    print(group, len(data), sum(bool(x) for x in data.values()))


def exclusions(group):
    data = read(WORK / (group + "-exclusions.json"))
    if data["photos"] != digest(WORK / (group + "-images.json")) or data["code"] != digest(
        Path(__file__)
    ):
        raise ValueError("Stale exclusions")
    for uid, others in data["neighbours"].items():
        if any(k == uid for k, _ in others):
            raise ValueError("Cannot exclude the target")
    return {uid: [from_wkb(val) for _, val in others] for uid, others in data["neighbours"].items()}


if __name__ == "__main__":
    files = locations()
    for group in GROUPS[1:]:
        prepare(group, files)
