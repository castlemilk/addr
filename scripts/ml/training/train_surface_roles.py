"""Learn structural membership and tentative use independently on Vicmap development roofs."""

import pickle
from collections import Counter

import numpy as np
from shapely import Polygon
from sklearn.ensemble import ExtraTreesClassifier

from ..surface_roles import iou
from .extract_surface_roles import DATA
from .reserve_surface_roles import LABELS, OUT, ROOT, SPLIT, files, read, seal, verify

MODEL = ROOT / "membership.pkl"
TRAINED = OUT / "training.json"
OTHER = "separate"
ATTACHED = "attached"
MAIN = "main"


def target(b, r):
    # A whole detection spanning unlike surfaces remains a composite for
    # evaluation. Never train an ambiguous 50/50 region as a negative.
    a, y = Polygon(*r["primary"]), Polygon(*r["full"])
    primary = (a & b).area / b.area
    covered = (y & b).area / b.area
    if covered < 0.27:
        return OTHER
    if primary >= 0.55:
        return MAIN
    if covered - primary >= 0.53:
        return ATTACHED
    return "mixed"


def label_use(b, r):
    q = max(r["readings"], key=lambda x: iou(Polygon(*x["shape"]), b), default=None)
    if q and iou(Polygon(*q["shape"]), b) > 0.48:
        return q["appearance"], q["weight"]
    return "unknown", 0


def matrix(items, names):
    a = np.asarray([[t[n] for n in names] for t in items], dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite evidence")
    return a


def fit(x, y, weights, names, seed):
    model = ExtraTreesClassifier(
        n_estimators=260,
        min_samples_leaf=2,
        max_features=0.64,
        max_depth=11,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(matrix(x, names), y, sample_weight=weights)
    return names, model


def predict(head, features):
    names, net = head
    if not features:
        return []
    return [
        dict(zip(net.classes_.tolist(), row.tolist(), strict=True))
        for row in net.predict_proba(matrix(features, names))
    ]


def infer(model, frames):
    regions = [r for f in frames for r in f["regions"]]
    x = [r["feature"] for r in regions]
    for r, belongs, style in zip(
        regions, predict(model["role"], x), predict(model["type"], x), strict=True
    ):
        r["membership"] = belongs
        r["appearance"] = style
    return frames


def frames(rows, labels, group):
    for k, dev in rows.items():
        r = labels[k]
        if r["role"] == group:
            for mode, row in dev["frames"].items():
                if mode == "stripped" and not r["readings"]:
                    continue
                yield k, mode, row


def fit_heads(data, labels):
    x, y, w = [], [], []
    a, b, c = [], [], []
    total = Counter()
    for k, mode, f in frames(data, labels, "train"):
        total[mode] += 1
        for region in f["regions"]:
            shape = Polygon(*region["shape"])
            truth = target(shape, labels[k])
            if truth == "mixed":
                continue
            evidence = region["feature"]
            x.append(evidence)
            y.append(truth)
            # Intact examples and actual masks outrank the artificial stripped case.
            w.append(
                (0.56 if mode == "stripped" else 1.0)
                * (0.7 if labels[k]["confidence"] == "low" else 1.0)
            )
            if truth == ATTACHED:
                kind, weight = label_use(shape, labels[k])
                if weight:
                    a.append(evidence)
                    b.append(kind)
                    c.append(weight * 0.22)
    for k, v in data.items():
        if labels[k]["role"] != "train":
            continue
        for z in v["visual"]:
            if z["weight"]:
                a.append(z["visual"])
                b.append(z["appearance"])
                c.append(z["weight"])
    # The matched building channel depends on the query polygon. Exclude it
    # from the use head, which must work on a separately outlined cover too.
    visual = sorted(set.intersection(*(set(z) for z in a)) - {"roof"})
    role = fit(x, y, w, sorted(x[0]), 5011)
    style = fit(a, b, c, visual, 5012)
    return dict(role=role, type=style), dict(
        regions=dict(Counter(y)), typesIncludingRepeats=dict(Counter(b)), modes=dict(total)
    )


def load():
    return pickle.loads(MODEL.read_bytes())


def main():
    verify()
    data = read(DATA)
    labels = read(LABELS)["rows"]
    model, info = fit_heads(data, labels)
    raw = pickle.dumps(model, protocol=5)
    if MODEL.exists() and MODEL.read_bytes() != raw:
        raise ValueError("Model changed")
    if not MODEL.exists():
        MODEL.write_bytes(raw)
    # Replaying multiple masks never counts as more labelled roofs.
    importances = {
        k: dict(
            sorted(
                zip(names, net.feature_importances_.round(5).tolist(), strict=True),
                key=lambda pair: -pair[1],
            )
        )
        for k, (names, net) in model.items()
    }
    seal(
        TRAINED,
        dict(data=info, importance=importances, files=files(__file__, MODEL, DATA, LABELS, SPLIT)),
    )
    print(info)


if __name__ == "__main__":
    main()
