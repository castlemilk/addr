"""Learn whether a discrepancy is a repair, using separate training roofs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from shapely import Polygon, box
from shapely.affinity import rotate
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_extent_repairs as repair
from . import train_whole_eaves as fit
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_whole_eaves import OUT, SEED, WORK, verify

MODEL = WORK / "accept.joblib"


def check(name):
    info = read(OUT / name)
    for path, sha in info["files"].items():
        if digest(Path(path)) != sha:
            raise ValueError("Mismatch " + path)
    return info


def load():
    check("fit.json")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = fit.net.Extent()
    model.load_state_dict(torch.load(fit.WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval().to(fit.device(), memory_format=torch.channels_last)


def defect(y, g, seed, kind):
    if kind == "intact":
        return y
    rng = np.random.default_rng(seed)
    for _ in range(16):
        angle = int(rng.integers(4)) * 90
        r = rotate(y, angle, origin=(0, 0))
        x, t, h, b = r.bounds
        w = h - x
        d = b - t
        f = rng.uniform(0.12, 0.36)
        if kind == "clip":
            p = r.intersection(box(x - 1, t - 1, h - w * f, b + 1))
        else:
            coords = np.asarray(r.exterior.coords)[:-1]
            if kind == "corner":
                u, v = coords[rng.integers(len(coords))]
                p = r.difference(box(u - w * f, v - d * f, u + w * f, v + d * f))
            else:
                j = int(rng.integers(len(coords)))
                a, c = coords[j - 1 : j + 1] if j else coords[[-1, 0]]
                u, v = (a + c) * 0.5
                shape = rotate(
                    box(u - w * f, v - d * f, u + w * f, v + d * f),
                    np.rad2deg(np.arctan2(*(a - c)[::-1])),
                    origin=(u, v),
                )
                p = r.union(shape)
        if (
            p.geom_type == "Polygon"
            and p.is_valid
            and 0.50 < p.area / y.area < 1.55
            and abs(p.area - y.area) * g * g > 1
            and len(p.interiors) == len(y.interiors)
        ):
            return rotate(p, -angle, origin=(0, 0)).simplify(0.015)
    return y


def decode(x, j, kind):
    rgb = np.array(archive.bank.image(x))
    y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
    g = x["metresPerPixel"]
    if not y.is_valid or y.is_empty:
        raise ValueError(x["id"])
    p = defect(y, g, SEED + j, kind)
    return dict(code=x["id"], photo=x["image"], p=p, rgb=rgb, g=g, kind=kind), y


def evaluate(model, examples):
    with ThreadPoolExecutor(4) as pool:

        def run(item):
            r, field = item
            return repair.describe(r["p"], r["rgb"], r["g"], field)

        batch = []
        for item in examples:
            if item:
                batch.append(item)
            if len(batch) == 20 or item is None:
                if not batch:
                    break
                fields = repair.segment(model, [(r["p"], r["rgb"]) for r, _ in batch])
                outcomes = pool.map(
                    run, ((r, field) for (r, _), field in zip(batch, fields, strict=True))
                )
                for (r, y), (neural, items) in zip(batch, outcomes, strict=True):
                    yield r, y, neural, items
                batch = []


def generate(split, n):
    rows = archive.data(split)
    for j, i in enumerate(verify()[split]["indices"][:n]):
        yield decode(
            rows[i]["input"],
            j + 90000 if split == "train" else j + 120000,
            ("clip", "corner", "extra", "intact")[j % 4],
        )
    yield None


def utility(s, blob, y):
    fraction = blob.intersection(y).area / blob.area
    return fraction if s == 1 else 1 - fraction


def train():
    if (OUT / "route.json").exists():
        raise ValueError("Route sealed")
    model = load()
    inputs = []
    answers = []
    for i, (_r, y, _q, items) in enumerate(evaluate(model, generate("train", 2304))):
        for sign, blob, _kind, vec in items:
            inputs.append(vec)
            answers.append(utility(sign, blob, y))
        if i % 400 == 0:
            print(i, len(inputs))
    judge = ExtraTreesRegressor(
        n_estimators=96, max_depth=13, min_samples_leaf=4, n_jobs=4, random_state=SEED
    ).fit(inputs, answers)
    judge.n_jobs = 1
    joblib.dump(judge, MODEL, compress=3)
    panel = list(evaluate(model, generate("calibration", 768)))
    values = iter(judge.predict([z[3] for _, _, _, items in panel for z in items]).tolist())
    panel = [(r, y, items, [next(values) for _ in items]) for r, y, _, items in panel]
    scores = []
    for cutoff in [0.67, 0.74, 0.80, 0.86, 0.90, 0.94, 0.97, 0.99]:
        stats = dict(cutoff=cutoff, gain=0.0, wins=0, harms=0, wrong=0, intact=0)
        for r, y, items, ratings in panel:
            p = r["p"]
            u, actions = repair.decide(p, items, ratings, cutoff)
            if not actions:
                continue
            gain = (
                u.intersection(y).area / u.union(y).area
                - p.intersection(y).area / p.union(y).area
            )
            stats["gain"] += gain
            stats["wins"] += int(gain > 0)
            stats["harms"] += int(gain < 0)
            stats["intact"] += int(p.equals(y))
            stats["wrong"] += int(
                any(
                    b.area * r["g"] ** 2 > 0.01 and utility(s, b, y) < 0.65
                    for b, s in [(u - p, 1), (p - u, -1)]
                )
            )
        scores.append(stats)
        print(stats)
    cutoff = max(
        scores, key=lambda s: s["gain"] - 0.3 * s["wrong"] - 0.7 * s["intact"] - 0.12 * s["harms"]
    )["cutoff"]
    save(
        OUT / "route.json",
        dict(
            train=2304,
            proposals=len(inputs),
            calibration=768,
            performance=scores,
            cutoff=cutoff,
            files={
                str(p): digest(p)
                for p in [Path(__file__), Path(repair.__file__), MODEL, OUT / "fit.json"]
            },
        ),
    )


if __name__ == "__main__":
    train()
