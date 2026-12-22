"""Fit a photo-conditioned veto for a provisional pitched layout and calibrate it on other regions."""

from itertools import product

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_flat_square as model
from ..roof_local_terraces import predict_head
from . import flat_square_trial as trial
from .fit_local_terraces import exported, roster
from .flat_square_trial import DEV_TILES
from .small_eave_returns import write


def routes(part, subset=None):
    base = trial.WORK
    with np.load(base / (part + "-material.npz")) as m:
        materials = dict(zip(m["ids"], zip(m["x"], m["prob"][:, 0], strict=True), strict=True))
    with np.load(base / (part + "-edges.npz")) as e:
        edges = dict(zip(e["ids"], e["x"], strict=True))
    folder = base / "routed-calibration" if part == trial.CALIBRATE else base / "layouts" / part
    ids = []
    data = []
    labels = []
    tiles = []
    for uid in sorted(subset if subset is not None else [p.stem for p in folder.glob("*.npz")]):
        with np.load(folder / (uid + ".npz")) as a:
            if not a["eligible"] or uid not in materials:
                continue
            mat, prob = materials[uid]
            desc = a["x"]
            ids.append(uid)
            tiles.append(str(a["tile"]))
            data.append((desc, mat, edges[uid], prob))
            labels.append(
                [
                    bool(a["one"]),
                    int(a["match"]),
                    int(a["n"]),
                    bool(a["hasSteps"]),
                    bool(a["hasFolds"]),
                    int(a["views"]) if "views" in a else 1,
                ]
            )
    return ids, np.asarray(tiles), data, np.asarray(labels)


def learn():
    ids = [r["id"] for _, _, r in roster("train")]
    u, tiles, rows, y = routes(trial.TRAIN, ids)
    use = ~np.isin(tiles, list(DEV_TILES))
    x = np.stack([model.layout_features(desc, mat, ed) for desc, mat, ed, _ in rows])
    tree = HistGradientBoostingClassifier(
        max_iter=95,
        max_leaf_nodes=8,
        min_samples_leaf=14,
        l2_regularization=4,
        learning_rate=0.06,
        early_stopping=False,
        random_state=227,
    ).fit(x[use], y[use, 0], sample_weight=np.where(y[use, 0] == 1, 2.3, 1.0))
    with np.load(trial.WORK / "material.npz") as mat:
        weights = {k: mat[k] for k in mat.files if k.startswith("material_")}
    weights.update(exported(tree, "layout"))
    from .flat_square_panels import fit as fit_panels

    weights.update(fit_panels())
    np.savez_compressed(trial.WORK / "weights.npz", **weights)
    print(
        "layout training",
        int(use.sum()),
        "one-plane positives",
        int(y[use, 0].sum()),
        "examples",
        len(rows),
        flush=True,
    )
    return weights, int(use.sum())


def calibration(w):
    ids, tiles, rows, y = routes(trial.CALIBRATE)
    x = np.stack([model.layout_features(desc, mat, ed) for desc, mat, ed, _ in rows])
    lp = predict_head(x, w, "layout")
    scores = np.stack(
        [
            [p, layout_score, d[-1], *model.support_summary(d)]
            for layout_score, (d, _, _, p) in zip(lp, rows, strict=True)
        ]
    )
    return ids, tiles, scores, y


def search(scores, y, tiles):
    # Incorrect one-face decisions are penalised even when the old model also missed every fold.
    prob, layout, rect, alignment, variance = scores.T
    single, matched, count, steps, folds, views = y.T
    choices = []
    for pp, lp, rr, aa, vv in product(
        (0.4, 0.5, 0.55, 0.60, 0.65),
        (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75),
        (0.80, 0.86, 0.90, 0.94),
        (0.24, 0.36, 0.48),
        (0.12, 0.20, 0.30),
    ):
        select = (prob >= pp) & (layout >= lp) & (rect >= rr) & (alignment <= aa) & (variance <= vv)
        positive = select & (single == 1)
        regions = set(tiles[positive])
        wrong = select & ~positive
        true = int(positive.sum())
        bad = int(wrong.sum())
        lost = int(matched[select].sum())
        correct = int(count[positive].sum())
        if len(regions) < 2 or lost or true < 3:
            continue
        score = true - 4 * bad
        choices.append((score, true, -bad, len(regions), correct, (pp, lp, rr, aa, vv)))
    return sorted(choices, reverse=True)


def release():
    import hashlib

    from .small_eave_returns import digest

    w, n = learn()
    ids, tiles, s, y = calibration(w)
    ranked = search(s, y, tiles)
    if not ranked:
        raise ValueError("No supported single-plane rule")
    # When calibration outcomes tie, prefer stronger affirmative evidence and tighter vetoes.
    best = max(ranked, key=lambda row: (row[:5], *row[5][:3], -row[5][3], -row[5][4]))
    pp, lp, rr, aa, vv = best[-1]
    sel = (s[:, 0] >= pp) & (s[:, 1] >= lp) & (s[:, 2] >= rr) & (s[:, 3] <= aa) & (s[:, 4] <= vv)
    path = trial.WORK / "weights.npz"
    sha = digest(path)
    learn_ids = sorted(
        r["id"] for _, _, r in trial.learning(trial.TRAIN) if r["tile"] not in DEV_TILES
    )
    calibration_ids = sorted(r["id"] for _, _, r in trial.learning(trial.CALIBRATE))
    test_ids = sorted(r["id"] for _, _, r in trial.study())
    dev_ids = [r["id"] for _, _, r in trial.learning(trial.TRAIN) if r["tile"] in DEV_TILES]
    splits = [learn_ids, dev_ids, calibration_ids, test_ids]
    if sum(map(len, splits)) != len(set().union(*splits)):
        raise ValueError("Training, development, calibration and evaluation roofs must be distinct")
    card = dict(
        version=model.VERSION,
        baseline="aerial-terrace-sides-v3",
        weightsSha256=sha,
        visibility=dict(panelPixelMin=0.65, obscuredFraction=0.50),
        policy=dict(
            materialMin=pp, layoutMin=lp, rectangularityMin=rr, alignmentMax=aa, facetContrastMax=vv
        ),
        materialTrainingRoofs=len(learn_ids),
        layoutTrainingRoofs=n,
        developmentRoofs=sum(r["tile"] in DEV_TILES for _, _, r in trial.learning(trial.TRAIN)),
        calibrationRoofs=len(calibration_ids),
        eligibleCalibrationRoofs=len(ids),
        calibrationOneFaceRoofs=int(sel.sum()),
        calibrationFalseOneFace=int((1 - y[sel, 0]).sum()),
        calibrationMatchedFoldsRemoved=int(y[sel, 1].sum()),
        calibrationFalseLinesRemoved=int((y[sel, 2] - y[sel, 1]).sum()),
        calibrationPositiveRegions=sorted(set(tiles[sel].tolist())),
        trainingIdsSha256=hashlib.sha256("\n".join(learn_ids).encode()).hexdigest(),
        calibrationIdsSha256=hashlib.sha256("\n".join(calibration_ids).encode()).hexdigest(),
    )
    from shutil import copyfile

    copyfile(path, model.CARD.with_name(model.VERSION + "." + sha[:12] + ".npz"))
    write(model.CARD, card)
    write(
        trial.WORK / "frozen-roster.json",
        dict(
            cardSha256=digest(model.CARD),
            training=learn_ids,
            calibration=calibration_ids,
            test=test_ids,
        ),
    )
    print(card, flush=True)


if __name__ == "__main__":
    import os

    release()
    os._exit(0)
