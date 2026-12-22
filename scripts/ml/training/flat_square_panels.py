"""Learn visible solar material from separate Australian annotation records."""

from pathlib import Path

import numpy as np
from shapely import contains_xy, union_all
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_panel_visibility as panels
from ..roof_terrace_evidence import RoofImage
from ..scene_roof_network import grid, read_source
from . import flat_square_trial as trial
from .fit_local_terraces import exported
from .small_eave_returns import read

ANNOTATIONS = Path("data/training/scene-proposals/5d25212ae015892a/supplemental.json")


def examples():
    out = []
    for case in read(ANNOTATIONS):
        directory = Path("data/scenes") / case["scene_id"]
        scene = read(directory / "latest.json")
        if scene["image_sha256"] != case["image_sha256"]:
            raise ValueError("Annotated solar image has changed")
        photo = read_source(directory, scene)
        _, g = grid(scene)
        objects = {o["id"]: o for o in scene["objects"]}
        annotations = {v["prediction_id"]: v["usable"] for v in case["labels"]}
        targets = [objects[uid] for uid in annotations]
        assert all(q["kind"] == "solar_panel" for q in targets)

        def make(obj):
            return Polygon(obj["ring"], obj.get("holes", []))

        roofs = [
            make(q)
            for q in objects.values()
            if q["kind"] == "building" and len(q.get("ring", [])) >= 3
        ]
        solar = [(make(q), annotations[q["id"]]) for q in targets]
        scene_values = []
        for roof in roofs:
            if not roof.is_valid or not any(
                roof.covers(p.representative_point()) for p, _ in solar
            ):
                continue
            r = RoofImage(photo, roof, g)
            features, xy = panels.samples(r)
            if not len(xy):
                continue
            xy = xy / r.scale + r.origin
            positives = [p for p, on in solar if on]
            pos = union_all(positives)
            inside = contains_xy(pos.buffer(-0.13 / g), *xy.T)
            # Treat the surrounding roof as bare only outside every recognised panel candidate.
            known = union_all([make(q) for q in objects.values() if q["kind"] == "solar_panel"])
            bare = ~contains_xy(known.buffer(0.40 / g), *xy.T)
            negatives = union_all([p for p, on in solar if not on])
            bare |= contains_xy(negatives.buffer(-0.13 / g), *xy.T)
            for choose, label in ((inside, 1), (bare, 0)):
                ids = np.flatnonzero(choose)
                if len(ids):
                    scene_values.append(
                        (
                            features[
                                ids[np.linspace(0, len(ids) - 1, min(180, len(ids))).astype(int)]
                            ],
                            label,
                        )
                    )
        for arr, label in scene_values:
            out.extend((v, label, case["spatial_group"]) for v in arr)
    return out


def fit():
    rows = examples()
    x, labels, groups = map(np.asarray, zip(*rows, strict=True))
    # Equalise positive and negative exposure per spatial group.
    weights = np.zeros(len(x))
    for g in np.unique(groups):
        for y in (0, 1):
            use = (groups == g) & (labels == y)
            if use.any():
                weights[use] = 1 / use.sum()
    weights *= len(x) / weights.sum()
    tree = HistGradientBoostingClassifier(
        max_iter=85,
        max_leaf_nodes=8,
        min_samples_leaf=18,
        learning_rate=0.075,
        l2_regularization=3,
        early_stopping=False,
        random_state=1426,
    ).fit(x, labels, sample_weight=weights)
    out = exported(tree, "panel")
    print(
        "Australian panel groups",
        len(set(groups)),
        "patches",
        list(np.bincount(labels)),
        flush=True,
    )
    np.savez_compressed(trial.WORK / "panel.npz", **out)
    return out
