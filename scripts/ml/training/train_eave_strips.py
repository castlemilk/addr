"""Fit and calibrate strip ranking without reading the evaluation geometry."""

from pathlib import Path

import cv2
import numpy as np
import sklearn
from shapely import area, intersection
from shapely.geometry import Polygon, shape
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_eave_strips as engine
from .backtest_shadow_eaves import OUT as ORIGINAL
from .backtest_shadow_eaves import stream, verify
from .check_eave_strips import inputs
from .edit_crest_weights import write_atomic_npz
from .predict_shadow_eaves import digest, image, read, write
from .train_interior_valleys import export

WORK = Path(".run/eave-strips")
OUT = Path("docs/mooroolbark-residential/eave-strips")


def split(part):
    manifest = read(OUT / "additional.json")[part]
    source = ORIGINAL / "development"
    old = read(source / "manifest.json")[part]
    base, more = source / (part + ".jsonl.gz"), OUT / (part + "-extra.jsonl.gz")
    verify(base, old["sha256"])
    verify(more, manifest["sha"])
    return list(stream(base)) + list(stream(more))


def prepare(part):
    samples = split(part)
    x = []
    truth = []
    for index, s in enumerate(samples):
        r, z = s["input"], s["reference"]
        g = r["metresPerPixel"]
        roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
        main = shape(z["levels"][0]["outline"])
        removable = roof.difference(main)
        for j, side in enumerate(engine.bank(image(r), roof, g)):
            x.append(side.features)
            masks = [side.section(d, g) for d in side.depths]
            correct = area(intersection(removable, masks))
            cuts = area(intersection(roof, masks))
            start = ((np.array(main.exterior.coords) * g - side.frame.origin) @ side.frame.basis)[
                :, 0
            ].min()
            stats = [
                correct / np.maximum(1.0, cuts),
                correct / max(1.0, removable.area),
                (cuts - correct) * g * g,
                correct * g * g,
                side.depths,
                np.full(len(masks), start),
                np.full(len(masks), index),
                np.full(len(masks), j),
            ]
            truth.append(np.column_stack(stats))
    f = np.vstack(x)
    a = np.vstack(truth)
    print(part, len(samples), f.shape, "proposals for", len(set(a[:, 6])), "roofs", flush=True)
    np.savez(WORK / (part + ".npz"), x=f, t=a)
    return f, a


def calibrate(weights, y, t):
    """Choose the lowest 0.05 step without a single loss on validation."""
    q = engine.probability(y, weights)
    ids = t[:, 6].astype(int)
    winners = np.array([np.flatnonzero(ids == i)[np.argmax(q[ids == i])] for i in np.unique(ids)])
    # Preserve two rectified pixels of the dark side against registration error.
    buffer = engine.PITCH * 2
    intact = np.array([r["reference"]["policy"] == "intact" for r in split("validation")])
    winners = winners[engine.coherent(y[winners])]
    risk = (t[winners, 4] - buffer > t[winners, 5] + 1.0e-6) | intact[ids[winners]]
    for k in range(8, 21):
        keep = q[winners] >= k / 20
        if keep.any() and not (risk & keep).any():
            return dict(cutoff=k / 20, bufferM=buffer, validationSelected=int(keep.sum()))
    raise ValueError("No safe operating point on calibration tiles")


def fit():
    cv2.setNumThreads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    inputs()
    x, t = prepare("train")
    y, u = prepare("validation")
    target = (t[:, 0] > 0.94) & (t[:, 1] > 0.3) & (t[:, 3] > 2)
    # Noisy perimeters yield many near-identical cuts. Limit their influence.
    index = t[:, 6].astype(int)
    weight = np.where(target, 1.0, 0.6) / np.sqrt(np.bincount(index)[index] / 20)
    clf = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=10,
        max_depth=5,
        min_samples_leaf=18,
        l2_regularization=3,
        learning_rate=0.075,
        random_state=182,
        early_stopping=False,
    )
    clf.fit(x, target, sample_weight=weight)
    weights = export(clf)
    for f in (x, y):
        np.testing.assert_allclose(
            engine.probability(f, weights), clf.predict_proba(f)[:, 1], rtol=1e-8
        )
    thresholds = calibrate(weights, y, u)
    path = WORK / engine.VERSION
    file = path.with_suffix(".npz")
    write_atomic_npz(file, weights)
    card = dict(
        version=engine.VERSION,
        reviewOnly=True,
        weights=digest(file),
        sklearn=sklearn.__version__,
        opencv=cv2.__version__,
        detector=digest(Path(engine.__file__)),
        trainer=digest(Path(__file__)),
        original=digest(ORIGINAL / "development" / "manifest.json"),
        additional=digest(OUT / "additional.json"),
        train=len(split("train")),
        validation=len(split("validation")),
        features=x.shape[1],
        examples=len(t),
        positive=int(target.sum()),
        **thresholds,
    )
    write(path.with_suffix(".json"), card)
    print(card, flush=True)


if __name__ == "__main__":
    fit()
