"""Survey labels for two arms incident on the same valley junction."""

import gzip
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ..valley_branch_pairs import propose
from .edit_crest_weights import write_atomic_npz
from .terrace_rim_learning import reference_pairs
from .train_interior_valleys import OUT, WORK, digest, export, model, rosters, write
from .train_wing_valley_spans import survey_lines


def collect(name, rows):
    with np.load(WORK / (name + ".npz")) as data:
        x, ids, p = data["x"], data["ids"], data["p"]
    samples = []
    marks = []
    for i, j in zip(*np.unique(ids, return_index=True), strict=True):
        stop = np.searchsorted(ids, i, side="right")
        pairs = propose(p[j:stop], x[j:stop])
        if pairs is None:
            continue
        _, paths, features = pairs
        ref = survey_lines(rows[i], "valley")
        if len(ref):
            # Both branches must match distinct marks meeting at the predicted end.
            anchored = np.linalg.norm(paths[:, 0, 0, None, None] - ref[None], axis=3).min(2) < 0.8
            hit = (
                reference_pairs(paths.reshape(-1, 2, 2), ref).reshape(len(paths), 2, -1)
                & anchored[:, None]
            )
            valid = hit.any(2).all(1) & (hit.any(1).sum(1) >= 2)
        else:
            valid = np.zeros(len(paths), bool)
        samples.append((features, valid, np.full(len(paths), i)))
        marks.append(
            dict(id=rows[i]["id"], tested=len(paths), junctions=paths[valid].round(4).tolist())
        )
    features, label, index = [np.concatenate(r) for r in zip(*samples, strict=True)]
    file = OUT / (name + "-branch-pairs.jsonl.gz")
    file.write_bytes(
        gzip.compress(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in marks).encode(), mtime=0
        )
    )
    stats = dict(
        roofs=len(samples),
        examples=len(features),
        hits=int(label.sum()),
        positiveRoofs=len(set(index[label])),
        sha256=digest(file),
    )
    print(name, stats, flush=True)
    return features, label, index, stats


def fit():
    groups = rosters()
    x, y, ids, stats = collect("train", groups["train"])
    cx, cy, cids, other = collect("calibration", groups["calibration"])
    w = np.where(y, 4.0, 1.0) / np.maximum(1, (np.bincount(ids)[ids] / 35) ** 0.5)
    reg = HistGradientBoostingClassifier(
        max_iter=95,
        max_leaf_nodes=9,
        max_depth=5,
        min_samples_leaf=15,
        learning_rate=0.075,
        l2_regularization=1.5,
        random_state=256,
        early_stopping=False,
    )
    reg.fit(x, y, sample_weight=w)
    head = export(reg)
    write_atomic_npz(WORK / "pair.npz", head)
    pred = reg.predict_proba(cx)[:, 1]
    np.testing.assert_allclose(
        model.logits(cx[:500], head), reg.decision_function(cx)[:500], atol=1e-7
    )
    for t in np.arange(0.1, 1, 0.1):
        mask = pred >= t
        print(
            round(t, 2),
            int(mask.sum()),
            int(cy[mask].sum()),
            len(set(cids[mask])),
            len(set(cids[cy & mask])),
            flush=True,
        )
    write(OUT / "branch-development.json", dict(train=stats, calibration=other))


if __name__ == "__main__":
    fit()
