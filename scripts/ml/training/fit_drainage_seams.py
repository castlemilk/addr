"""Train height-supervised RGB seam heads and a roof-disjoint selector on actual frozen proposals."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_drainage_seams as model
from .audit_raised_valleys import REPORT, WORK
from .drainage_roof_samples import photographs
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write
from .train_stepped_roof import table


def supported(paths, reference, g):
    """Label a short span on a surveyed channel positive even before joining it to the next span."""
    if not len(paths):
        return np.empty(0)
    if not reference:
        return np.zeros(len(paths))
    pts = np.asarray(paths) * g
    ref = np.asarray(reference) * g
    d = np.diff(pts, axis=1)[:, 0]
    rd = ref[:, 1] - ref[:, 0]
    lens = np.linalg.norm(d, axis=1).clip(0.001)
    rl = np.linalg.norm(rd, axis=1).clip(0.001)
    u = d / lens[:, None]
    ru = rd / rl[:, None]
    stations = pts[:, :1] + d[:, None] * np.linspace(0.03, 0.97, 19)[None, :, None]
    residual = stations[:, None] - ref[None, :, :1]
    along = np.einsum("ijsk,jk->ijs", residual, ru)
    error = np.linalg.norm(
        residual - np.clip(along, 0, rl[None, :, None])[:, :, :, None] * ru[None, :, None], axis=3
    )
    aligned = np.abs(u @ ru.T) > np.cos(np.deg2rad(13))
    return ((error < 0.50).mean(axis=2) * aligned).max(axis=1)


def collect(job):
    cv2.setNumThreads(1)
    split, row, answer, stage = job
    folder = WORK / split
    uid, g = row["id"], row["g"]
    im, views = photographs(folder, row)
    rng = np.random.default_rng(int(row["photo"][:10], 16))
    if stage == "survey":
        groups = [[(p, y) for p, y in answer["seams"] if y == c] for c in (0, 1, 2)]
        examples = []
        for group, cap in zip(groups, (14, 20, 18), strict=True):
            examples.extend(
                group[i] for i in rng.choice(len(group), min(cap, len(group)), replace=False)
            )
        if not examples:
            return uid, None
        src = np.array([p for p, _ in examples], float)
        target = np.array([y for _, y in examples], int)
        sections = [src]
        labels = [target]
        if split == "fit":
            d = src[:, 1] - src[:, 0]
            n = d[:, ::-1] * [-1, 1] / np.linalg.norm(d, axis=1)[:, None]
            # Train on displaced and incomplete RGB runs as well as centred surveyed edges.
            for jitter in (0.13, -0.19):
                t0 = rng.uniform(0.00, 0.28, len(d))
                t1 = rng.uniform(0.70, 1.0, len(d))
                path = src[:, :1] + np.stack((t0, t1), axis=1)[:, :, None] * d[:, None]
                use = np.linalg.norm(path[:, 1] - path[:, 0], axis=1) * g >= 1.0
                sections.append((path + jitter / g * n[:, None])[use])
                labels.append(target[use])
        pp = np.concatenate(sections)
        yy = np.concatenate(labels)
        x = model.optical((im, *views), shell(row), g, pp)
        if views and split == "fit":
            x = np.vstack((x, model.optical((im,), shell(row), g, src)))
            yy = np.r_[yy, target]
        return uid, (x, yy)
    bound = read(folder / "graphs" / (uid + ".json"))
    roof = shell(bound)
    from shapely.affinity import scale

    geo_roof = scale(roof, xfact=0.5, yfact=0.5, origin=(0, 0))
    rows, x, geo = model.features(im, geo_roof, 2 * g, bound["graph"], views=views, factor=2)
    if not rows:
        return uid, None
    pp = np.asarray([q["points"] for q, _ in rows]) * 2
    support = supported(pp, answer["valleys"], g)
    return uid, (x, geo, support)


def assemble(split, stage):
    folder = WORK / split
    inputs = read(folder / "inputs.json")
    answers = read(folder / "answers.json")
    jobs = [(split, row, answers[row["id"]], stage) for row in inputs]
    with ProcessPoolExecutor(max_workers=6) as pool:
        got = [(uid, x) for uid, x in pool.map(collect, jobs, chunksize=3) if x is not None]
    np.savez_compressed(
        folder / (stage + "-features.npz"),
        counts=[len(x[0]) for _, x in got],
        ids=[uid for uid, _ in got],
        **{f"arr{i}": np.concatenate([x[i] for _, x in got]) for i in range(len(got[0][1]))},
    )
    print(split, stage, len(got), sum(len(x[0]) for _, x in got), flush=True)


def load(split, stage):
    with np.load(WORK / split / (stage + "-features.npz"), allow_pickle=False) as data:
        d = {k: data[k] for k in data.files}
    return d, np.repeat(d["ids"], d["counts"])


def fit_tree(x, labels, target, weights, *, depth=4):
    model = HistGradientBoostingClassifier(
        max_iter=92,
        max_depth=depth,
        max_leaf_nodes=18,
        min_samples_leaf=25,
        learning_rate=0.075,
        l2_regularization=4.0,
        early_stopping=False,
        random_state=710,
    )
    model.fit(x, labels == target, sample_weight=weights)
    return model


def fit():
    roles, uid = load("fit", "survey")
    proposals, pid = load("fit", "proposal")
    x, y = roles["arr0"], roles["arr1"]
    px, geom, support = (proposals["arr" + str(i)] for i in range(3))
    ids = sorted(set(uid) | set(pid))
    fold = {s: int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") % 4 for s in ids}
    p_fold = np.array([fold[i] for i in pid])
    s_fold = np.array([fold[i] for i in uid])
    # Avoid fitting the graph selector to in-sample predictions of the optical teachers.
    oof = np.empty((len(px), 2))
    heads = {}
    for k, target in enumerate((2, 1)):
        for part in (0, 1, 2, 3, None):
            train = s_fold != part if part is not None else np.ones(len(y), bool)
            class_w = len(y[train]) / (3 * np.bincount(y[train], minlength=3))
            fitted = fit_tree(x[train], y[train], target, class_w[y[train]])
            if part is None:
                heads[("step", "valley")[k]] = table(fitted, x[train], 4)
            else:
                held = p_fold == part
                if held.any():
                    oof[held, k] = fitted.predict_proba(px[held])[:, 1]
    # Distance-borderline paths have no clean binary target. One roof's array of
    # tiny mesh triangles must not dominate the selector on all other buildings.
    reliable = (support >= 0.72) | (support <= 0.16)
    yy = (support[reliable] >= 0.72).astype(int)
    des = np.column_stack((geom, oof))[reliable]
    counts = dict(zip(*np.unique(pid[reliable], return_counts=True), strict=True))
    w = np.array([1 / np.sqrt(counts[u]) for u in pid[reliable]])
    for i in (0, 1):
        w[yy == i] *= len(yy) / (2 * w[yy == i].sum())
    fitted = fit_tree(des, yy, 1, w, depth=3)
    heads["drawing"] = table(fitted, des, 3)
    np.savez_compressed(
        model.WEIGHTS, **{n + "_" + k: v for n, h in heads.items() for k, v in h.items()}
    )
    report = dict(
        version=model.VERSION,
        weightsSha256=digest(model.WEIGHTS),
        trainingRoofs=len(read(WORK / "fit/inputs.json")),
        opticalTrainingRoofs=len(set(uid)),
        opticalExamples=len(y),
        roleCounts=np.bincount(y).tolist(),
        proposalRoofs=len(set(pid)),
        trainedProposals=len(yy),
        positiveProposals=int(yy.sum()),
        oofFolds=4,
    )
    write(model.CARD, {**report, "policy": {}})
    write(REPORT / "training.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("survey", "proposal", "fit"))
    parser.add_argument("split", nargs="?")
    args = parser.parse_args()
    if args.stage == "fit":
        fit()
    else:
        assemble(args.split, args.stage)
