"""Fit an RGB and topology ranker on development-only survey buildings."""

import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_interior_valleys as model
from .edit_crest_weights import write_atomic_npz
from .terrace_rim_learning import reference_pairs
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import digest, write
from .valley_outlet_sources import OUT, WORK, rosters


def annotation(row, roof):
    g = row["metresPerPixel"]
    lines = row["internalLines"]
    ends = np.asarray([pt for line in lines for pt in line["points"]])
    record = []
    for line in lines:
        if line["kind"] != "valley":
            continue
        stops = []
        for pt in line["points"]:
            n = int(np.sum(np.linalg.norm(ends - pt, axis=1) * g <= 0.35)) - 1
            gap = roof.boundary.distance(Point(pt)) * g
            stops.append(
                dict(
                    role="eave" if gap <= 0.42 else "junction" if n else "interior",
                    toEaveM=round(gap, 3),
                    otherEnds=n,
                )
            )
        record.append(dict(points=line["points"], ends=stops))
    return dict(
        id=row["id"],
        sha=row["image"]["sha256"],
        tile=row["spatialGroup"],
        g=g,
        valleys=record,
        negativeFolds=[fold for fold in lines if fold["kind"] != "valley"],
    )


def extract(row):
    photo = Path(row["image"]["path"])
    if digest(photo) != row["image"]["sha256"]:
        raise ValueError("Image changed")
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    if not roof.is_valid:
        return None
    with Image.open(photo) as im:
        p, x, n = model.observe(im, roof, row["metresPerPixel"])
    ref = survey_lines(row, "valley")
    match = reference_pairs(p, ref)
    hit = match.any(1)
    hard = (
        reference_pairs(
            p, np.concatenate([survey_lines(row, k) for k in ("ridge", "hip", "terrace-step")])
        ).any(1)
        & ~hit
    )
    if len(ref):
        disp = np.minimum(
            *[np.linalg.norm(p[:, None] - q[None], axis=3).max(2) for q in [ref, ref[:, ::-1]]]
        )
        precise = (disp.min(1) < 0.55) & hit
    else:
        precise = np.zeros(n, bool)
    ann = annotation(row, roof)
    for j, r in enumerate(ann["valleys"]):
        r["candidates"] = int(match[:, j].sum())
    return p, x, np.column_stack((hit, hard, precise)), ann


def gather():
    stats = {}
    for key, rows in rosters().items():
        with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
            allrows = list(pool.map(extract, rows, chunksize=6))
        labels = [r[3] for r in allrows if r is not None]
        used = [i for i, r in enumerate(allrows) if r is not None and len(r[0])]
        p, x, y = [np.concatenate([allrows[i][j] for i in used]) for j in (0, 1, 2)]
        ids = np.repeat(used, [len(allrows[i][0]) for i in used])
        np.savez_compressed(WORK / (key + ".npz"), x=x, y=y, ids=ids, p=p)
        file = OUT / (key + "-annotations.jsonl.gz")
        file.write_bytes(
            gzip.compress(
                "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in labels).encode(),
                mtime=0,
            )
        )
        marks = [v for r in labels for v in r["valleys"]]
        stats[key] = dict(
            roster=len(rows),
            valid=len(labels),
            contributing=len(used),
            valleys=len(marks),
            tiles=sorted({r["tile"] for r in labels}),
            withCandidate=sum(m["candidates"] > 0 for m in marks),
            ends=Counter(s["role"] for m in marks for s in m["ends"]),
            samples=len(x),
            matches=int(y[:, 0].sum()),
            hardNegatives=int(y[:, 1].sum()),
            sha256=digest(file),
        )
        print(key, stats[key], flush=True)
    write(OUT / "development.json", stats)


def export(reg):
    nodes = []
    roots = []
    total = 0
    for (tree,) in reg._predictors:
        v = tree.nodes.copy()
        v["left"] += total
        v["right"] += total
        nodes.append(v)
        roots.append(total)
        total += len(v)
    q = np.concatenate(nodes)
    return dict(
        roots=np.array(roots, dtype="i4"),
        bias=np.array(float(reg._baseline_prediction.item())),
        cut=q["num_threshold"],
        value=q["value"].copy(),
        feature=np.where(q["is_leaf"], -1, q["feature_idx"].astype("i4")),
        left=q["left"].astype("i4"),
        right=q["right"].astype("i4"),
        depth=np.array(int(max(q["depth"]))),
    )


def fit():
    with np.load(WORK / "train.npz") as a:
        x, y, ids = a["x"], a["y"], a["ids"]
    hit, wrong, precise = y.T
    w = np.select([precise, hit, wrong], [2.0, 1.4, 1.3], default=1.0) / np.maximum(
        1, (np.bincount(ids)[ids] / 100) ** 0.4
    )
    estimator = HistGradientBoostingClassifier(
        max_iter=190,
        max_leaf_nodes=19,
        max_depth=7,
        min_samples_leaf=19,
        learning_rate=0.085,
        l2_regularization=0.8,
        random_state=258,
        early_stopping=False,
    )
    estimator.fit(x, hit, sample_weight=w)
    original = export(estimator)
    write_atomic_npz(WORK / "fit.npz", original)
    with np.load(WORK / "calibration.npz") as data:
        cx, y, ids = data["x"], data["y"], data["ids"]
    est = estimator.decision_function(cx)
    np.testing.assert_allclose(model.logits(cx[:500], original), est[:500], atol=1e-7)
    pred = 1 / (1 + np.exp(-est))
    np.savez_compressed(WORK / "scores.npz", prob=pred)
    for t in np.arange(0.1, 1, 0.1):
        sel = pred >= t
        print(round(t, 2), sel.sum(), len(set(ids[sel])), y[sel].sum(0), flush=True)


if __name__ == "__main__":
    import sys

    if "fit" not in sys.argv:
        gather()
    fit()
