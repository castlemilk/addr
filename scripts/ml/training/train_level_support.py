"""Learn inside/outside evidence and explicit level changes on separate survey roofs."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from ..roof_level_support import photo_features
from ..roof_missing_wings import Patch, proposals, unit
from .predict_shadow_eaves import digest, image, read, write
from .select_patch_support import infer
from .train_eave_choice import development
from .train_missing_wings import losses, replication
from .train_patch_support import OUT as SUPPORT
from .train_patch_support import WORK as CACHE
from .train_patch_support import roof_data, split

OUT = SUPPORT / "levels"
WORK = CACHE / "levels"


def shifted_side(p, g, rng):
    """Underestimate a real eave at one or both ends. Keep every aerial intact."""
    pts = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    for i in rng.permutation(len(pts)):
        q = np.roll(pts, -i, axis=0)
        a, b = q[:2]
        length = np.linalg.norm(b - a) * g
        if not 3 < length < 18:
            continue
        u = unit(b - a)
        left = unit(q[-1] - a)
        right = unit(q[2] - b)
        v = np.array([-u[1], u[0]])
        if min(v @ left, v @ right) < 0.93:
            continue
        depth = rng.uniform(0.7, 1.85)
        shifts = (
            np.array([depth, rng.uniform(0, depth)]) if rng.random() < 0.7 else np.full(2, depth)
        )
        if rng.random() < 0.5:
            shifts = shifts[::-1]
        if (
            min(np.linalg.norm(q[-1] - a) * g - shifts[0], np.linalg.norm(q[2] - b) * g - shifts[1])
            < 1
        ):
            continue
        cut = Polygon([a + left * shifts[0] / g, b + right * shifts[1] / g, *q[2:]])
        if cut.is_valid and cut.difference(p).area < 1e-4 and cut.area > 0.78 * p.area:
            yield "side", cut
            return


def work(job):
    group, idx, s = job
    cv2.setNumThreads(1)
    r, q = s["input"], s["reference"]
    g = r["metresPerPixel"]
    top = shape(q["levels"][0]["outline"])
    if not top.is_valid or top.interiors or top.area * g * g < 30:
        return None
    base = top.simplify(0.12 / g)
    rgb = np.asarray(image(r))
    others = [shape(level["outline"]).buffer(0) for level in q["levels"][1:]]
    lower = unary_union(others).difference(top) if others else None
    seed = int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed + 148)
    training = group == "train"
    tests = [("complete", base), *losses(base, g, seed), *shifted_side(base, g, rng)]
    all_opts = []
    table = []
    tasks = []
    for name, roof in tests:
        kind = ["complete", "corner", "wing", "side"].index(name)
        key = idx * 10 + kind
        tasks.append([key, kind, int(q["policy"] == "separate"), int(q["policy"] == "intact")])
        missing = base.difference(roof)
        for z in proposals(rgb, roof, g):
            patch = Polygon(z.points)
            covered = missing.intersection(patch).area if kind else 0.0
            precision = covered / patch.area
            low = lower.intersection(patch).area / patch.area if others else 0.0
            iou = covered / (missing.area + patch.area - covered)
            if training and precision < 0.01 and low < 0.1 and kind and rng.random() > 0.13:
                continue
            if training and 0.25 < precision < 0.72:
                continue
            all_opts.append(z)
            table.append(
                [key, kind, int(z.kind == "wing"), precision, iou, low, patch.area * g * g]
            )
    if not all_opts:
        return tasks, [], table
    x = photo_features(rgb, g, all_opts)
    if training:
        # Exposure to modest registration error, with extra samples at
        # surveyed lower levels and partial eaves.
        aug = []
        more = []
        for z, row in zip(all_opts, table, strict=True):
            copies = 2 if row[5] > 0.15 else 1 if row[3] > 0.7 or rng.random() < 0.24 else 0
            for _ in range(copies):
                shift = rng.uniform(-0.7, 0.7, 2) / g
                aug.append(Patch(z.kind, z.points + shift, z.ring + shift))
                more.append(row)
        if aug:
            x = np.vstack([x, photo_features(rgb, g, aug)])
            table += more
    return tasks, x, table


def isolated(group):
    """Read archived survey pairs without writing any predecessor's files."""
    from . import eave_return_samples, eave_step_samples
    from .eave_choice_samples import stream

    data = eave_return_samples if group == "unseen" else eave_step_samples
    if digest(data.OUT / "sources.json") != data.SEAL:
        raise ValueError("Unknown survey")
    meta = read(data.OUT / "sources.json")
    for name in ("inputs", "labels"):
        if digest(data.OUT / (name + ".jsonl.gz")) != meta[name]:
            raise ValueError("Changed survey")
    rows = []
    for r, q in zip(
        stream(data.OUT / "inputs.jsonl.gz"), stream(data.OUT / "labels.jsonl.gz"), strict=True
    ):
        if (
            r["id"] != q["id"]
            or r["image"]["sha256"] != q["photo"]
            or q["usage"] != "evaluation-only"
        ):
            raise ValueError("Unbound truth")
        if q["policy"] in ("intact", "separate"):
            rows.append(dict(input=r, reference=q))
    seen = [s for z in split().values() for s in z]
    for key in ("id", "tile", "photo"):
        locked = {s[key] for s in seen}
        if group == "unseen":
            locked.update(v["reference"][key] for v in isolated("confirmation"))
        if locked.intersection(z["reference"][key] for z in rows):
            raise ValueError("Survey overlap")
    return rows


def extract(group, pool):
    if group == "train":
        rows = development("train")
        src = [*roof_data("pixels", rows), *roof_data("selection", rows)]
    elif group in ("confirmation", "unseen"):
        src = list(enumerate(isolated(group)))
    else:
        src = list(
            roof_data(group, replication() if group == "repeat" else development("validation"))
        )
    # Freeze this experiment's roster independently of any local edits.
    ids = [s["input"]["id"] for _, s in src]
    write(OUT / (group + "-ids.json"), ids)
    tasks, xx, tt = [], [], []
    jobs = [(group, i, s) for i, s in src]
    for i, result in enumerate(pool.map(work, jobs, chunksize=12)):
        if result is None:
            continue
        tasks.extend(result[0])
        if result[2]:
            xx.append(result[1])
            tt.extend(result[2])
        if i % 1000 == 999:
            print(group, i + 1, flush=True)
    matrix = np.vstack(xx)
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid features")
    t = np.array(tt)
    np.savez(
        WORK / (group + ".npz"),
        x=matrix,
        t=t,
        jobs=np.array(tasks),
        roster=digest(OUT / (group + "-ids.json")),
    )
    print(
        group,
        len(src),
        len(tasks),
        matrix.shape,
        int(sum(t[:, 3] >= 0.72)),
        int(sum(t[:, 5] >= 0.15)),
        flush=True,
    )


def prepare(groups):
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    split()
    with ProcessPoolExecutor(6) as pool:
        for group in groups:
            extract(group, pool)


def table(group):
    with np.load(WORK / (group + ".npz")) as d:
        if str(d["roster"]) != digest(OUT / (group + "-ids.json")):
            raise ValueError("Changed roster")
        return d["x"], d["t"], d["jobs"]


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .train_interior_valleys import export

    x, t, tasks = table("train")
    vx, v, jobs = table("calibration")
    multi = t[:, 5] >= 0.15
    positive = (t[:, 3] >= 0.72) & ~multi
    info = dict(
        roofs=len(np.unique(tasks[:, 0] // 10)),
        levels=int(tasks[(tasks[:, 1] == 0), 2].sum()),
        rows=len(t),
        positive=int(positive.sum()),
        lower=int(multi.sum()),
        heads={},
    )
    pred = {}
    for name, y, multiplier in [
        ("surface", positive, np.where(multi, 3.0, 1.0)),
        ("level", multi, np.where(multi, 6.0, 1.0)),
    ]:
        clf = HistGradientBoostingClassifier(
            max_iter=128,
            max_leaf_nodes=17,
            learning_rate=0.085,
            l2_regularization=2.5,
            min_samples_leaf=32,
            early_stopping=False,
            random_state=132,
        )
        clf.fit(x, y, sample_weight=multiplier)
        weights = export(clf)
        pred[name] = infer(vx, weights)
        np.testing.assert_allclose(pred[name], clf.predict_proba(vx)[:, 1], atol=1e-6)
        np.savez_compressed(OUT / (name + ".npz"), **weights)
        info["heads"][name] = digest(OUT / (name + ".npz"))
        print(name, flush=True)
    # Limit observed false promotion on the calibration roofs. Give
    # additional weight to keeping a different roof level separate.
    score = pred["surface"] * (1 - pred["level"])
    floors = []
    for wing in (0, 1):
        mask = v[:, 2] == wing
        complete = jobs[jobs[:, 1] == 0, 0]
        top = np.zeros(int(jobs[:, 0].max()) + 1)
        np.maximum.at(top, v[mask, 0].astype(int), score[mask])
        blocked = mask & (v[:, 5] >= 0.15)
        floor = max(
            0.5,
            float(np.quantile(top[complete], 0.999, method="higher")),
            float(score[blocked].max(initial=0)),
        )
        floors.append(floor)
    info["floors"] = floors
    true_add = (v[:, 3] > 0.72) & (v[:, 5] < 0.15)
    info["levelCeiling"] = float(np.quantile(pred["level"][true_add], 0.99))
    info["calibration"] = len(np.unique(jobs[:, 0] // 10))
    info["trainingIds"] = digest(OUT / "train-ids.json")
    info["calibrationIds"] = digest(OUT / "calibration-ids.json")
    write(OUT / "model.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "fit", "all", "unseen"], default="all", nargs="?")
    stage = ap.parse_args().stage
    if stage in ("all", "extract"):
        prepare(["train", "calibration", "survey", "repeat", "confirmation"])
    if stage in ("all", "unseen"):
        prepare(["unseen"])
    if stage in ("all", "fit"):
        fit()
