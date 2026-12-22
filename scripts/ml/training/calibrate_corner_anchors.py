"""Calibrate the alignment and corner proposals without local evaluation rows."""

from pathlib import Path

import cv2
import joblib

from .. import roof_corner_anchors as model
from .. import roof_eave_graph as graph
from . import train_corner_anchors as fit
from .judge_whole_eaves import measure
from .protect_eave_realign import loss
from .train_corner_anchors import FIT, MODEL, OUT, WORK, digest, read, save

CAL = OUT / "calibration.json"


def load():
    stats = read(FIT)
    for path, h in stats["files"].items():
        if digest(path) != h:
            raise ValueError(path)
    if digest(model.__file__) != stats["engine"]:
        raise ValueError("Predictor changed")
    return joblib.load(MODEL)


def rows(models):
    groups = [[], []]
    for j, (k, p, g, rgb, raw) in enumerate(fit.cases("calibration")):
        for kind, draft in fit.faults(p, g, fit.SEED + j):
            data = model.evidence(rgb, draft, raw)
            x = model.features(data, draft, g)
            for i, clf in enumerate(models):
                s = model.likelihood(clf, x[i])
                offers = graph.moves(draft, g, s)
                v, q, info = offers[0] if offers else (0.0, draft, None)
                out = measure(draft, q, p, g)
                groups[i].append(
                    dict(
                        code=k,
                        kind=kind,
                        value=v,
                        proposal=info,
                        **out,
                        base=measure(draft, draft, p, g),
                        lost=loss(draft, q, p, g)["lost"],
                    )
                )
    return groups


def main():
    cv2.setNumThreads(1)
    samples = rows(load())
    save(WORK / "graph.json", samples)
    arms = []
    for x in samples:
        arm = fit.choose(x)
        # A separate review queue prioritises coverage at a high precision on the validation fold.
        queue = [
            s
            for s in arm["sweep"]
            if not s["intact"] and (s["falseAdd"] + s["falseCut"] <= 0.13 * s["moves"])
        ]
        arm["review"] = min(queue, key=lambda r: (r["missed"], -r["iou"], -r["cut"]))
        print(arm["selected"], arm["review"])
        arms.append(arm)
    save(
        CAL,
        dict(
            arms=arms,
            files={
                str(f): digest(f)
                for f in (FIT, Path(__file__), Path(graph.__file__), WORK / "graph.json")
            },
        ),
    )


if __name__ == "__main__":
    main()
