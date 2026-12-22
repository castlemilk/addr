"""Recheck the frozen detector-guided corner rule outside the development suburb."""

import json
from collections import Counter

from shapely.geometry import Polygon

from . import (
    eave_return_guides as guides,
)
from . import (
    mooroolbark_eave_pairs as local,
)
from . import (
    mooroolbark_vicmap_corpus as vic,
)
from .annotate_shadow_eaves import save_frozen
from .eave_return_samples import OUT, WORK
from .predict_shadow_eaves import digest, read


def build():
    source = local.OUT / "local.json"
    spec = read(source)
    requested = {uid for uid, group, why in spec["excluded"] if why == "outside suburb"}
    history = guides.first_rows()
    known = read(local.OUT / "local-inputs.json")
    frames = {r["sourceFrame"] for r in known}
    tiles = {(x, y) for r in known for x, y, _ in r["tiles"]}
    archive = vic.Archive()
    root = WORK / "adjacent"
    inputs, labels, support, excluded = [], [], {}, {}
    try:
        for r, _, z in sorted(local.collect(), key=lambda t: t[0]["id"]):
            uid = r["id"]
            if uid not in requested:
                continue
            if r["frame"] in frames:
                excluded[uid] = "reused frame"
                continue
            if (
                not Polygon(r["rings"][0], r["rings"][1:]).is_valid
                or not Polygon(z["ring"], z["holes"]).is_valid
            ):
                excluded[uid] = "invalid"
                continue
            if not archive.chip(r, workspace=root):
                excluded[uid] = "missing imagery"
                continue
            seen = {(x, y) for x, y, _ in r["tiles"]}
            if seen & tiles:
                excluded[uid] = "reused tile"
                continue
            frames.add(r["frame"])
            tiles.update(seen)
            photo = root / "chips" / (uid + ".png")
            row = dict(
                id=uid,
                image=dict(path=str(photo), sha256=r["chipSha256"]),
                metresPerPixel=r["g"],
                scene=r["scene"],
                sourceFrame=r["frame"],
                bounds=r["bounds"],
                tiles=r["tiles"],
                eave=dict(ring=r["rings"][0], holes=r["rings"][1:]),
            )
            support[uid] = guides.detector(row, history[uid])
            inputs.append(row)
            z["photo"] = r["chipSha256"]
            labels.append(z)
    finally:
        archive.workers.shutdown()
    if not inputs or requested != set(excluded) | set(support):
        raise ValueError("Missing records")
    seal = dict(source=digest(source), excluded=excluded)

    def save(key, data):
        path = OUT / ("adjacent-" + key + ".json")
        save_frozen(
            path, (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode()
        )
        return digest(path)

    for key, data in (("inputs", inputs), ("labels", labels), ("guides", support)):
        seal[key] = save(key, data)
    print(
        len(inputs),
        sum(bool(t) for t in support.values()),
        Counter(excluded.values()),
        Counter(z["group"] for z in labels),
    )
    print(save("sources", seal))


if __name__ == "__main__":
    build()
