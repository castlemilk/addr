"""Replay a new RGB aerial with the archived models. No evaluation labels, IDs or site rules."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import torch
from shapely import Polygon
from shapely.geometry.base import BaseGeometry

from . import combined_eave_realign as joint
from . import freeze_eave_realign as edge
from . import locate_eave_realign as centre
from . import square_eave_realign as square
from . import surfaces_eave_realign as surfaces
from .reserve_eave_realign import digest, read, source


@dataclass
class Prediction:
    footprint: Polygon
    level_draft: Polygon
    other_surface_draft: BaseGeometry
    registration_pixels: list
    action: str


class Predictor:
    def __init__(self):
        torch.set_num_threads(3)
        cv2.setNumThreads(1)
        self.edge_models = edge.trainer.samples.trained.load()
        self.models, self.thresholds = edge.trainer.load()
        self.wide = centre.blind.load()
        self.surfaces = surfaces.fit.load()
        meta = read(square.parent.FIT)
        if meta["source"] != digest(edge.trainer.LOCK):
            raise ValueError("Wrong model for this margin")
        self.pixels = meta["selectedPixels"]
        config = read(centre.FIT)
        for file, h in config["files"].items():
            if digest(Path(file)) != h:
                raise ValueError(file)
        self.cutoff = config["cutoff"]
        self.recess = joblib.load(centre.WEIGHTS)

    def predict(self, p, rgb, g, frame=None, others=()):
        observation = dict(
            p=p,
            g=g,
            code="",
            kind="input",
            photo={},
            edges=edge.trainer.samples.m.scan(p, rgb, g, self.edge_models),
        )
        if frame is not None:
            observation["frame"] = frame
        features = edge.trainer.options([observation])
        edge.trainer.predict(features, self.models)
        first = edge.main_choice(observation, features[0], self.thresholds, others)
        field, m = centre.fields(self.wide, [(p, rgb)])[0]
        proposal = centre.select(
            [centre.features(first, rgb, field, m)], self.recess, self.cutoff
        )[0]
        f, mat = surfaces.repair.predict(self.surfaces, [(p, rgb)])[0]
        levels = surfaces.process((first, (f, mat)))
        row = joint.combine(first, proposal, levels)
        final = square.apply(square.parent.apply(row, self.pixels))
        q = source.poly(final["shapes"]["after"])
        a, b = surfaces.repair.split(q, g, f, mat)
        state = "fitted side" if not q.equals(p) else "hold"
        return Prediction(q, a, b, proposal["delta"], state)
