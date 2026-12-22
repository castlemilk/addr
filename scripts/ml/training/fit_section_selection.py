"""Learn to verify the whole section. Calibrate on the final choice per outline."""

from collections import Counter
from pathlib import Path

import numpy as np
from shapely import from_wkt
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from . import check_section_returns as corners
from . import section_evidence as context
from .predict_shadow_eaves import read
from .select_patch_support import infer
from .train_attached_sections import OUT, SOURCE, digest, load_group, write
from .train_interior_valleys import export


def top(rows, z):
    start = 0
    for r in rows:
        end = start + r["count"]
        yield start + int(z[start:end].argmax()) if end > start else None
        start = end
    if start != len(z):
        raise ValueError("Proposal count changed")


def products(strip, surface):
    return {"edges": strip, "interior": surface, "joint": strip * surface}


def verified(z, checks):
    if len(z) != len(checks):
        raise ValueError("Unbound corners")
    return np.where([bool(c["outline"]) for c in checks], z, -1.0)


def shares(rows, checks):
    fractions = []
    for r in rows:
        if not r["count"]:
            continue
        ref, seed = from_wkt(r["reference"]), from_wkt(r["start"])
        for _ in range(r["count"]):
            path = checks[len(fractions)]["outline"]
            if path:
                part = Polygon(path).difference(seed)
                fractions.append(part.intersection(ref).area / part.area)
            else:
                fractions.append(0.0)
    return np.array(fractions)


def calibrate(rows, y, z):
    # Wrong top choices, including those selected on intact roofs, set the floor.
    indices = [i for i in top(rows, z) if i is not None]
    false = [i for i in indices if y[i] < 0.65]
    cut = max(0.50, max(z[false], default=0))
    accepted = [i for i in indices if z[i] > cut]
    return dict(
        threshold=float(cut),
        accepted=len(accepted),
        false=int(sum(y[i] < 0.65 for i in accepted)),
        precise=int(sum(y[i] >= 0.90 for i in accepted)),
    )


def train():
    model = read(OUT / "model.json")
    if model["weights"] != digest(OUT / "sections.npz") or model["code"] != digest(SOURCE):
        raise ValueError("Changed strip classifier")
    trained, _, y = load_group("train", model["splits"])
    val, v, q = load_group("calibration", model["splits"])
    x = context.load("train")
    check = context.load("calibration")
    # Balance per roof to prevent repeated fascia variants dominating training.
    counts = Counter(r["uid"] for r in trained for _ in range(r["count"]))
    weight = np.repeat(
        [1 / np.sqrt(max(1, counts[r["uid"]])) for r in trained], [r["count"] for r in trained]
    )
    est = HistGradientBoostingClassifier(
        max_iter=110,
        learning_rate=0.075,
        max_leaf_nodes=12,
        random_state=246,
        min_samples_leaf=22,
        l2_regularization=2.5,
        early_stopping=False,
    )
    est.fit(x, y >= 0.80, sample_weight=weight)
    net = export(est)
    s = infer(check, net)
    np.testing.assert_allclose(s, est.predict_proba(check)[:, 1], atol=1e-6)
    with np.load(OUT / "sections.npz") as f:
        scores = products(infer(v, dict(f)), s)
    before = {tag: calibrate(val, q, z) for tag, z in scores.items()}
    checks = corners.load("calibration")
    truth = shares(val, checks)
    report = {tag: calibrate(val, truth, verified(z, checks)) for tag, z in scores.items()}
    best = max(report, key=lambda tag: (report[tag]["precise"], report[tag]["accepted"]))
    print(report, best)
    path = OUT / "surface.npz"
    np.savez_compressed(path, **net)
    write(
        OUT / "decision.json",
        dict(
            base=digest(OUT / "model.json"),
            weights=digest(path),
            code=digest(Path(__file__)),
            profiles=digest(Path(context.__file__)),
            turns=digest(Path(corners.turns.__file__)),
            check=digest(Path(corners.__file__)),
            before=before,
            method=best,
            calibration=report,
            roofs=len(counts),
            examples=len(x),
        ),
    )


if __name__ == "__main__":
    train()
