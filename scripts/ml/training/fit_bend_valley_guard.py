"""Calibrate how decisively two photo/face estimates must refute an established valley."""

import json

import numpy as np
from PIL import Image
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .. import roof_bend_valley_guard as model
from ..scene_training import atomic_json
from . import bend_guard_roster as roster
from . import bend_valley_development as dev
from .fit_valley_edge_routes import agreement


def fit():
    groups = dev.split()
    policy, heads = model.trial.registered()
    scores = []
    # Re-evaluate positive calibration troughs with up to one native pixel of
    # aerial-to-footprint registration error. All held-out truth is still sealed.
    for r in groups["calibration"]:
        lines = [q for q in r["current"]["lines"] if q["kind"] == "valley"]
        if not lines:
            continue
        g = r["g"]
        origin = np.asarray(r["origin"])
        test = [np.array(q["points"]) * g for q in lines]
        positive = (
            agreement(np.asarray(r["ref"]["valley"]).reshape(-1, 2, 2) * g, test).max(
                axis=0, initial=0
            )
            >= 0.5
        )
        if not positive.any():
            continue
        im = Image.open(dev.WORK / "training-photos" / (r["id"] + ".png")).convert("RGB")
        shapes = [Polygon(f["ring"], f["holes"]) for f in r["current"]["roofFaces"]]
        outline = unary_union(shapes).buffer(0.002 / g).buffer(-0.002 / g)
        if outline.geom_type != "Polygon":
            outline = max(outline.geoms, key=lambda p: p.area)
        outline = affinity.translate(outline, -origin[0], -origin[1])
        for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            view = im.transform(
                im.size,
                Image.Transform.AFFINE,
                (1, 0, dx, 0, 1, dy),
                resample=Image.Resampling.BILINEAR,
            )
            field = model.parent.parent.plane.field_model.infer(view, outline, g)
            photo = model.trial.ValleyPhoto(view, outline, g, field)
            image_x = [photo.sample(np.array(q["points"]) - origin) for q in lines]
            optical = model.trial.tree_scores(np.asarray(image_x), heads["valley"])
            geometric = model.trial.tree_scores(
                model.trial.shape_features(view, outline, g, field, r["current"], origin),
                heads["shape"],
            )
            scores.extend(np.c_[optical[positive], geometric[positive]])
    gate = np.array(policy["incumbentGate"])
    margins = np.max(np.asarray(scores) / gate, axis=1)
    # An incumbent must be below both experts' thresholds with at least a
    # two-fold margin, even on the least supported registered positive.
    strength = min(0.50, float(margins.min()) * 0.75)
    native, surface = (gate * strength).tolist()
    gsd = [r["g"] for r in groups["train"]]
    rule = dict(
        nativeFloor=native, surfaceFloor=surface, gsdRange=[min(gsd) * 0.95, max(gsd) * 1.05]
    )
    atomic_json(model.CARD, dict(version=model.VERSION, sha256=model.identity(), policy=rule))
    orig = json.loads((dev.OUT / "training.json").read_bytes())
    atomic_json(
        roster.OUT / "training.json",
        dict(
            trainingIds=orig["trainingIds"],
            validationIds=orig["validationIds"],
            parentModel=model.DIGEST(model.trial.CARD),
            parentTraining=model.DIGEST(dev.OUT / "training.json"),
            calibrationViews=len(scores),
            registeredPositives=len(scores) // 5,
            policy=rule,
        ),
    )
    print(rule, len(scores), "labelled calibration views", flush=True)


if __name__ == "__main__":
    fit()
