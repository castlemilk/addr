"""Learn return positions from withheld lower polygons in separate development tiles."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from shapely import Polygon, area, from_wkt, intersection, polygons
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_return_fit as ends
from .contact_heights import ORIGINS, SOURCES
from .reserve_lower_ends import DEST, digest, prev, read, write


def target(p, edge, q, g, missing):
    # Project the component touching the chosen wall. Other lower surfaces
    # must not pull one end across a concavity or around a separate corner.
    origin, u, v, width, dims = ends.frame(p, edge, q, g)
    pick = Polygon(q)
    part = max(
        (
            a
            for a in getattr(missing, "geoms", [missing])
            if a.geom_type == "Polygon" and a.area > 0
        ),
        key=lambda a: a.intersection(pick).area,
        default=None,
    )
    if part is None:
        return
    from shapely.affinity import affine_transform

    local = affine_transform(part, [*(u * g), *(v * g), -origin @ u * g, -origin @ v * g])
    from shapely import box

    clipped = local.intersection(box(0, 0.01, width, max(13, dims[2] + 3)))
    clipped = max(
        (a for a in getattr(clipped, "geoms", [clipped]) if a.geom_type == "Polygon"),
        key=lambda a: a.area,
        default=None,
    )
    if clipped is None:
        return
    lft, y, rgt, dep = clipped.bounds
    if y > 0.22 or rgt - lft < 1.7 or dep < 1 or clipped.area < 0.87 * (rgt - lft) * dep:
        return
    aim = np.array([lft, rgt, dep])
    if np.max(np.abs(dims - aim)) > 2.35:
        return
    if not np.isfinite(aim).all():
        return
    return (aim - dims) * [-1, 1, 1]


def raster(spec):
    f = Path(spec["path"])
    if digest(f) != spec["sha256"]:
        raise ValueError("Height tile changed")
    with rasterio.open(f) as src:
        return src.read(1, masked=True).astype("f4").filled(np.nan)


def training_tile(entry):
    t, checks, *_ = entry
    src = read(SOURCES)["tiles"][t]
    if "path" not in src:
        return
    h = raster(src)
    loc = read(ORIGINS / (t + ".json"))
    rows, _, _ = prev.inputs(t, checks)
    groups = []
    cv2.setNumThreads(1)
    for r, truth in zip(rows, prev.labels(t, checks), strict=True):
        if truth["kind"] != "level" or not r["q"]:
            continue
        uid = r["uid"]
        if truth["uid"] != uid:
            raise ValueError("Training order")
        if uid not in loc or loc[uid]["fit"] < 0.95:
            continue
        seed = from_wkt(r["p"])
        missing = from_wkt(truth["reference"]).difference(seed)
        parts = polygons(r["q"])
        inside = area(intersection(parts, missing))
        match = inside / (missing.area + area(parts) - inside)
        file = prev.WORK / "chips" / (uid + ".png")
        photo = cv2.imread(str(file))[:, :, ::-1].copy()
        import hashlib

        if hashlib.sha256(photo.tobytes()).hexdigest() != r["sha"]:
            raise ValueError("Different source")
        cnt = 0
        for j in np.argsort(-match):
            if match[j] < 0.38 or cnt >= 4:
                break
            q = np.array(r["q"][j])
            ref = target(seed, r["edges"][j], q, 0.125, missing)
            if ref is None:
                continue
            out = ends.profiles(photo, h, np.array(loc[uid]["lo"]) * 0.125, 0.5, q, 0.125)
            if out is None:
                continue
            x, valid = out
            groups.append((uid, x, valid, ref))
            cnt += 1
    return t, groups


def numeric(forest):
    lists = {k: [] for k in ("root", "depth", "left", "right", "feature", "threshold", "value")}
    start = 0
    for model in forest.estimators_:
        tr = model.tree_
        lists["root"].append(start)
        lists["depth"].append(tr.max_depth)
        for k, v in [("left", tr.children_left), ("right", tr.children_right)]:
            lists[k].extend(np.where(v < 0, -1, v + start))
        lists["feature"].extend(np.maximum(0, tr.feature))
        lists["threshold"].extend(tr.threshold)
        lists["value"].extend(tr.value[:, 0, 0])
        start += tr.node_count
    return {
        k: np.asarray(v, dtype="f8" if k in ("threshold", "value") else "i4")
        for k, v in lists.items()
    }


def train():
    jobs = {q[0]: (g, q) for g in ("fit", "validation") for q in prev.manifest(g)}
    cases = []
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(training_tile, [q[1] for q in jobs.values()]):
            if result:
                t, blocks = result
                cases.extend((jobs[t][0], *example) for example in blocks)
    group, uid, arr, valid, truth = map(np.array, zip(*cases, strict=True))
    use = group == "fit"
    if set(uid[use]) & set(uid[~use]):
        raise ValueError("Repeated example")
    delta = ends.SHIFTS - truth[..., None]
    # The survey and photo can have different translations on each level.
    gaussian = np.exp(-0.5 * (delta / 0.36) ** 2)
    x = arr[valid & use[:, None, None]]
    y = gaussian[valid & use[:, None, None]]
    print(x.shape, len(set(uid[use])), len(set(uid[~use])), flush=True)
    model = ExtraTreesRegressor(
        n_estimators=72,
        max_features=0.32,
        max_depth=13,
        min_samples_leaf=9,
        n_jobs=3,
        random_state=4903,
    )
    model.fit(x, y)
    trees = numeric(model)
    np.testing.assert_allclose(ends.tree_predict(x[:65], trees), model.predict(x[:65]), atol=1e-6)
    pred = model.predict(arr[~use].reshape(-1, x.shape[1])).reshape(delta[~use].shape)
    pred[~valid[~use]] = -1.0
    guessed = ends.SHIFTS[pred.argmax(-1)]
    stat = {}
    for name, a in (("train", use), ("check", ~use)):
        stat[name] = dict(buildings=len(set(uid[a])), proposals=int(a.sum()), ends=int(a.sum() * 3))
    stat["check"].update(
        originalMAE=float(abs(truth[~use]).mean()),
        learnedMAE=float(abs(guessed - truth[~use]).mean()),
    )
    np.savez_compressed(DEST / "returns.npz", **trees)
    write(
        DEST / "returns.json",
        dict(
            stats=stat,
            data={k: digest(prev.WORK / (k + ".json")) for k in ("fit", "validation")},
            trainer=digest(Path(__file__)),
            model=digest(DEST / "returns.npz"),
            features=digest(Path(ends.__file__)),
        ),
    )
    print(stat)


if __name__ == "__main__":
    train()
