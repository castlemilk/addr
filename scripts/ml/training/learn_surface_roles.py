"""Fit the scoped model without the 190 replays or 14 additional roof objects."""

import pickle
from collections import Counter

from shapely import Polygon

from . import predict_surface_roles as pred
from . import scope_surface_roles as scope
from . import train_surface_roles as first
from .reserve_surface_roles import LABELS, OUT, ROOT, files, read, seal

MODEL = ROOT / "scope.pkl"
RULES = OUT / "scope-training.json"


def main():
    pred.check()
    net, info = scope.fit()
    labels = read(LABELS)["rows"]
    data = read(first.DATA)
    cases = list(first.frames(data, labels, "calibration"))
    frames = [z for _, _, z in cases]
    first.infer(first.load(), frames)
    scope.classify(net, frames)
    confusion = Counter()
    for k, m, row in cases:
        if m not in ("intact", "stripped"):
            continue
        for layer in scope.decisions(row):
            role = first.target(Polygon(*layer["shape"]), labels[k])
            if role == "mixed":
                continue
            if role == "attached" and m == "stripped":
                role = "outside cover"
            confusion[role + " -> " + layer["affiliation"]] += 1
    test = []
    for r in labels.values():
        if r["role"] != "calibration":
            continue
        g = r["g"]
        for p in [Polygon(*r["primary"]), *[Polygon(*a["shape"]) for a in r["readings"]]]:
            if p.area * g * g < 4:
                continue
            box = scope.rect(p)
            if p.area / box.area < 0.96:
                test.append(("setback", scope.repair_features(p, box, g)))
            if p.area / box.area > 0.925:
                for seed in range(4):
                    cut = scope.clipped(p, seed)
                    if cut is not None:
                        test.append(("damage", scope.repair_features(cut, p, g)))
        if r["readings"]:
            test.append(
                (
                    "other roof",
                    scope.repair_features(Polygon(*r["primary"]), Polygon(*r["full"]), g),
                )
            )
    repair = Counter()
    for (kind, feat), pr in zip(
        test, first.predict(net["continuity"], [v for _, v in test]), strict=True
    ):
        ok = feat["gain"] >= 0.05 and feat["fill"] >= 0.90 and pr[1] >= 0.75
        repair[kind + (" pass" if ok else " hold")] += 1
    raw = pickle.dumps(net, protocol=5)
    if not MODEL.exists():
        MODEL.write_bytes(raw)
    if MODEL.read_bytes() != raw:
        raise ValueError("Weights changed")
    seal(
        RULES,
        dict(
            train=info,
            calibration=dict(confusion),
            simulation=dict(repair),
            files=files(
                __file__, MODEL, scope.__file__, pred.LOCK, first.TRAINED, OUT / "scope.md"
            ),
        ),
    )
    print(info, confusion, repair)


if __name__ == "__main__":
    main()
