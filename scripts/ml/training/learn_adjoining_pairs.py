"""Learn continuation from genuinely adjoining buildings in disjoint Swiss survey cells."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely import STRtree, union_all
from shapely.affinity import affine_transform
from shapely.geometry import Point, Polygon

from .. import ridge_adjoining_roof as model
from . import crest_continuation_roofs as data
from . import learn_crest_continuation as first
from .prepare_roof_crests import surveyed_crests

old, OUT, WORK = data.old, data.OUT, data.WORK
base = model.base


def tile_examples(tile):
    cv2.setNumThreads(1)
    src = data.data.native.source
    meshes = src.survey(tile)
    rims = []
    ids = []
    for uid, mesh in sorted(meshes.items()):
        tri = np.asarray(mesh)
        rim = union_all([Polygon(q[:, :2]) for q in tri])
        if rim.geom_type != "Polygon" or not 22 < rim.area < 900:
            continue
        rim = rim.simplify(0.45, preserve_topology=True)
        if not rim.is_valid or min(rim.bounds) < 4 or max(rim.bounds) > 996:
            continue
        rims.append(rim)
        ids.append(uid)
    index = STRtree(rims)
    rows = []
    g = 0.10
    spec = src.bank.source_sets()[tile]
    file = Path(spec["folder"]) / (tile + ".tif")
    rng = np.random.default_rng(int(tile.replace("-", "")))
    with rasterio.open(file) as photo:
        for i in rng.permutation(len(ids)):
            p = rims[i]
            for j in index.query(p.buffer(0.14)):
                q = rims[j]
                if j <= i or p.distance(q) > 0.13 or p.intersection(q).area > 0.65:
                    continue
                if p.boundary.intersection(q.boundary.buffer(0.16)).length < 2.0:
                    continue
                area = p.union(q)
                lo = np.floor([area.bounds[0] / g - 20, (1000 - area.bounds[3]) / g - 20]).astype(
                    int
                )
                hi = np.ceil([area.bounds[2] / g + 20, (1000 - area.bounds[1]) / g + 20]).astype(
                    int
                )
                if max(hi - lo) > 1150:
                    continue
                win = Window(*lo.tolist(), *(hi - lo).tolist())
                image = Image.fromarray(photo.read((1, 2, 3), window=win).transpose(1, 2, 0))
                origin = np.array([-lo[0] - 0.5, 1000 / g - lo[1] - 0.5])
                aff = [1 / g, 0, 0, -1 / g]
                origin += src.bank.aerial.register_eaves(
                    image, affine_transform(p, [*aff, *origin]), g
                )
                roofs = [affine_transform(r, [*aff, *origin]) for r in (p, q)]
                # Known incoming crests give positive and negative far sides. Perturb
                # their bearing/offset independently to cover normal upstream error.
                folds = [
                    [
                        np.array(a) * [1, -1] / g + origin
                        for a in surveyed_crests(np.asarray(meshes[ids[k]]))["ridge"]
                    ]
                    for k in (i, j)
                ]
                for incoming, far in ((0, 1), (1, 0)):
                    frame = base.core.parent.Frame(image, roofs[far], g)
                    near = base.core.parent.Frame(image, roofs[incoming], g)
                    refs = [v * g for v in folds[far]]
                    for raw in folds[incoming]:
                        if len(raw) != 2 or np.linalg.norm(raw[1] - raw[0]) * g < 3.0:
                            continue
                        for seed_ in (raw, raw[::-1]):
                            seed = seed_ * g
                            tip = seed[1]
                            u = base.unit(tip - seed[0])
                            n = base.geom.normal(u)
                            if frame.roof.boundary.distance(
                                Point(tip)
                            ) > 0.40 or not frame.roof.buffer(0.03).covers(Point(tip + 0.50 * u)):
                                continue
                            for off, tilt in (
                                (0.0, 0.0),
                                (-0.18, 0.12),
                                (0.18, -0.14),
                                (-0.78, 0.12),
                                (0.78, -0.12),
                            ):
                                a = seed + off * n
                                a[0] += tilt * n
                                v = base.unit(a[1] - a[0])
                                axis = model.outgoing(frame, a[1], v)
                                if axis is None:
                                    continue
                                x = model.paired_features(frame, near, axis, a)
                                if x is None:
                                    continue
                                target = first.matching(axis, refs)
                                hit = (
                                    target is not None
                                    and np.linalg.norm(target[1][1] - axis[1]) <= 0.5
                                )
                                rows.append((x, int(hit), ids[i], ids[j], off))
    print(tile, len(rows), flush=True)
    return rows


def collect(split):
    cells = old.read(data.data.OUT / "registration.json")[split]["cells"]
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(tile_examples, cells))
    rows = [r for v in parts for r in v]
    x = np.stack([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    ids = np.array([[r[2], r[3]] for r in rows])
    np.savez_compressed(
        WORK / (split + "-actual-pairs.npz"),
        x=x,
        y=y,
        ids=ids,
        offset=np.array([r[4] for r in rows]),
    )
    print(split, len(rows), y.sum(), len(set(map(tuple, ids))), flush=True)


def fit():
    train = np.load(WORK / "train-actual-pairs.npz")
    dev = np.load(WORK / "dev-actual-pairs.npz")
    from sklearn.ensemble import HistGradientBoostingClassifier

    if set(train["ids"].ravel()) & set(dev["ids"].ravel()):
        raise ValueError("Leaking building pairs")
    x, y = train["x"], train["y"]
    clf = HistGradientBoostingClassifier(
        max_iter=130,
        max_depth=4,
        max_leaf_nodes=12,
        min_samples_leaf=12,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=50973,
    ).fit(x, y)
    w = first.fit.previous.prior.trees.export(clf)
    p = base.core.prob(w, dev["x"])
    if not np.allclose(p, clf.predict_proba(dev["x"])[:, 1], atol=1e-7):
        raise ValueError("Export failed")
    groups = np.array([model.visible_cap(z[:-47]) for z in dev["x"]])
    truth = dev["y"].astype(bool)
    result = []
    for group in (False, True):
        choices = []
        for cut in np.arange(0.35, 0.996, 0.005):
            sel = (p >= cut) & (groups == group)
            good = int((sel & truth).sum())
            bad = int((sel & ~truth).sum())
            partners = len(set(map(tuple, dev["ids"][sel])))
            if partners >= 3 and good >= 8 and bad <= 0.035 * good:
                choices.append((good - 6 * bad, float(cut), good, bad, partners))
        result.append(max(choices + [(0.0, 1.0, 0, 0, 0)]))
    path = OUT / "adjacent-pairs.npz"
    np.savez_compressed(path, **w)
    card = dict(
        weights=base.core.parent.whole.sha(path),
        cuts=[v[1] for v in result],
        trainBuildings=len(set(train["ids"].ravel())),
        devBuildings=len(set(dev["ids"].ravel())),
        trainPairs=len(set(map(tuple, train["ids"]))),
        devPairs=len(set(map(tuple, dev["ids"]))),
        trainExamples=len(train["y"]),
        devExamples=len(dev["y"]),
        devAccepted=[list(v[2:]) for v in result],
    )
    old.corpus.save(OUT / "adjacent-pairs.json", card)
    print(card, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "dev", "fit"))
    s = p.parse_args().stage
    if s == "fit":
        fit()
    else:
        collect(s)
