"""Score all supplied drawings in their own frames without loading any review marks."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, from_wkb, from_wkt

from . import calibrate_eave_evidence as cal
from . import reserve_eave_evidence as reserve
from .reserve_eave_evidence import CACHE, OUT, audit, digest, load_height, read, save

model = cal.model
wall = cal.training.wall
MODES = ("parent", *cal.MODES)
LOCK = OUT / "locked.json"
PRIOR = audit.OUT


def weights():
    info, pack = cal.load()
    params = read(OUT / "operating.json")
    if params["parent"] != digest(OUT / "fit.json") or params["source"] != digest(
        Path(cal.__file__)
    ):
        raise ValueError("Calibration has changed")
    return pack, params["policy"]


def run(p, rgb, g, z, near, model_data, prev=None):
    pack, policy = model_data
    if prev is None:
        prev = audit.protect(p, model.optical.assess(rgb, p, g), near)
    actions = dict(parent=model.original(prev))
    for mode in cal.MODES:
        h = z if mode == "combined" else None
        actions[mode] = model.propose(p, rgb, g, prev, pack, policy, height=h, near=near)
    for m, a in actions.items():
        if a["proposal"]:
            q = Polygon(a["proposal"])
            if not q.is_valid or any(
                q.difference(p).intersection(n).area * g**2 > 0.01 for n in near
            ):
                raise ValueError(("Invalid proposal", m))
    return actions


def photo(path, sha):
    a = cv2.imread(str(path))
    if a is None:
        raise ValueError("Missing photo")
    rgb = a[:, :, ::-1].copy()
    if hashlib.sha256(rgb.tobytes()).hexdigest() != sha:
        raise ValueError("Wrong photo")
    return rgb


def fresh():
    spec = read(OUT / "allocation.json")
    for a in spec["items"]:
        rgb = photo(CACHE / "blind" / (a["code"] + ".png"), a["sha"])
        height, sha = load_height(a["tile"])
        if spec["sources"][a["tile"]]["height"] != sha:
            raise ValueError("Wrong heights")
        z = wall.grid(rgb, reserve.G, height, a["origin"], 0.5)
        yield a, from_wkt(a["wkt"]), rgb, z, [from_wkb(w) for w in a["neighbours"]]


def archive(job):
    (j, start), checks = job
    cv2.setNumThreads(1)
    models = weights()
    g, t = j[:2]
    inputs, near, folder = audit.frozen.data.inputs(j)
    _, origins, _ = cal.training.locate(j)
    z, sha = load_height(t)
    if sha != j[-1]["sha256"]:
        raise ValueError("Different raster")
    saved = read(audit.frozen.OUT / (g + ".json"))
    rows = []
    for idx, (a, c) in enumerate(zip(inputs, checks, strict=True), start):
        uid = a["uid"]
        view = saved[idx]
        if c["uid"] != uid or c["index"] != idx or c["sha"] != a["sha"] or view["uid"] != uid:
            raise ValueError("Mismatched drawing")
        rgb = photo(folder / (uid + ".png"), a["sha"])
        h = wall.grid(rgb, audit.G, z, origins[uid] * audit.G, 0.5)
        action = view["actions"]["combined"]
        selected = (
            None if action == "gap" else view["combined"] if action == "add" else view["prior"]
        )
        p = Polygon(selected["outline"]) if selected else from_wkt(a["p"])

        layers = [(p, "drawing", c["views"]["combined"])]
        if c["upper"]:
            layers.append((Polygon(c["upper"]["ring"]), "main", c["upper"]["check"]))
        for shape, layer, prev in layers:
            rows.append(
                dict(
                    uid=uid,
                    sha=a["sha"],
                    tile=t,
                    index=idx,
                    group=g,
                    layer=layer,
                    g=audit.G,
                    height=h is not None,
                    p=np.asarray(shape.exterior.coords).tolist(),
                    actions=run(shape, rgb, audit.G, h, near[uid], models, prev),
                )
            )
    return rows


def manifest():
    return dict(
        parent=digest(PRIOR / "locked.json"),
        config={
            f: digest(OUT / f)
            for f in [
                "allocation.json",
                "disputes.json",
                "operating.json",
                "fit.json",
                "colour.npz",
                "combined.npz",
                "predictions.json",
            ]
        },
        sources={
            s.__name__: digest(Path(s.__file__))
            for s in [model, wall, cal, cal.training, reserve]
        },
        driver=digest(Path(__file__)),
        scorer=digest(Path(__file__).with_name("score_eave_evidence.py")),
        tree=digest(Path(model.tree_predict.__code__.co_filename)),
    )


def verify():
    reserve.parent()
    if read(LOCK) != manifest():
        raise ValueError("Different experiment")


def freeze():
    if LOCK.exists():
        raise ValueError("Preserve frozen experiment")
    reserve.parent()
    models = weights()
    checks = read(PRIOR / "checks.json")
    queue = []
    cursor = 0
    for j, idx in audit.sources():
        n = len(read(audit.ROOT / (j[1] + "-inputs.json"))["items"])
        queue.append(((j, idx), checks[cursor : cursor + n]))
        cursor += n
    if cursor != len(checks):
        raise ValueError("Unpaired trials")
    with ProcessPoolExecutor(3) as pool:
        archive_rows = [r for chunk in pool.map(archive, queue) for r in chunk]
    print("archive", len(archive_rows), flush=True)
    new = []
    for a, p, rgb, z, near in fresh():
        new.append(
            dict(
                code=a["code"],
                uid=a["uid"],
                sha=a["sha"],
                tile=a["tile"],
                g=reserve.G,
                layer="original",
                p=np.asarray(p.exterior.coords).tolist(),
                height=z is not None,
                actions=run(p, rgb, reserve.G, z, near, models),
            )
        )
    save(OUT / "predictions.json", dict(archive=archive_rows, new=new))
    save(LOCK, manifest())
    print(len(new), "unmodified cases", digest(LOCK))


if __name__ == "__main__":
    freeze()
