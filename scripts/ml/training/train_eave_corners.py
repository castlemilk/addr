"""Fit a route selector on separate building outlines and choose a threshold on validation roofs."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import small_roof_elbows as prior
from .. import stepped_roof as model
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write
from .stepped_roof_samples import REPORT, WORK
from .train_stepped_roof import table


def sample_case(job):
    cv2.setNumThreads(1)
    split, row, ref = job
    uid, g = row["id"], row["g"]
    folder = WORK / split
    im = Image.open(folder / (uid + ".png")).convert("RGB")
    truth = shell(ref)
    marked = prior.small_corners(truth, g)
    xs, ys = [], []
    proposals = []
    base = shell(row)
    if split == "train":
        inputs = [base, truth.simplify(0.75 / g), truth.simplify(1.48 / g)]
        views = []
    else:
        inputs = [shell(read(folder / "predictions" / (uid + "-before.json")))]
        pair = folder / (uid + "-paired.png")
        views = (
            [Image.open(pair).convert("RGB")]
            if read(folder / "views.json")[uid]["accepted"]
            else []
        )
    for s in inputs:
        prev = prior.small_corners(s, g)
        missed = (
            marked
            if not len(prev)
            else marked[
                (np.linalg.norm(marked[:, None] - prev[None], axis=2) * g > 0.75).all(axis=1)
            ]
        )
        routes = model.corner_routes(im, s, g, views=views)
        labels = []
        for i, _, notch, x in routes:
            d = np.linalg.norm(missed - notch, axis=1) * g
            correct = bool(len(d) and min(d) <= 0.65)
            xs.append(x)
            ys.append(int(correct))
            labels.append((i, int(d.argmin()) if correct else -1))
        proposals.append(labels)
    return xs, ys, proposals


def assemble(split):
    rows = read(WORK / split / "inputs.json")
    ref = read(WORK / split / "answers.json")
    x, y, groups = [], [], []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for a, b, labels in pool.map(sample_case, [(split, r, ref[r["id"]]) for r in rows]):
            groups.extend(labels)
            x += a
            y += b
    return np.array(x), np.array(y), groups


def run():
    train, y, _ = assemble("train")
    validation, labels, segments = assemble("validation")
    tree = HistGradientBoostingClassifier(
        max_iter=85,
        max_depth=4,
        max_leaf_nodes=13,
        min_samples_leaf=28,
        learning_rate=0.08,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=804,
    )
    tree.fit(train, y)
    data = table(tree, train, 4)
    score = prior.probabilities(validation, data)
    choices = []
    for threshold in np.linspace(0.20, 0.86, 34):
        offset = hit = extra = 0
        for group in segments:
            scores = score[offset : offset + len(group)]
            offset += len(group)
            edges = set()
            marks = set()
            for k in np.argsort(-scores, kind="stable"):
                if scores[k] < threshold:
                    break
                edge, mark = group[k]
                if edge in edges:
                    continue
                edges.add(edge)
                if mark >= 0 and mark not in marks:
                    hit += 1
                    marks.add(mark)
                else:
                    extra += 1
        choices.append((hit - extra * 0.85, hit, -extra, threshold))
    _, hit, minus, threshold = max(choices)
    with np.load(model.WEIGHTS, allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files if not k.startswith("corner_")}
    arrays.update({"corner_" + k: v for k, v in data.items()})
    np.savez_compressed(model.WEIGHTS, **arrays)
    card = read(model.WEIGHTS.with_suffix(".json"))
    card.update(weightsSha256=digest(model.WEIGHTS), cornerThreshold=round(float(threshold), 5))
    write(model.WEIGHTS.with_suffix(".json"), card)
    report = read(REPORT / "training.json")
    report["cornerRoutes"] = dict(
        examples=len(y),
        matched=int(y.sum()),
        validation=len(labels),
        threshold=card["cornerThreshold"],
        validationHits=hit,
        validationExtras=-minus,
    )
    write(REPORT / "training.json", report)
    print(report["cornerRoutes"], flush=True)


if __name__ == "__main__":
    run()
