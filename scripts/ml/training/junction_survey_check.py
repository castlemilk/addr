"""Judge the same two drawings in a common aerial frame using the independent flight."""

import numpy as np

from .. import roof_crest_span_geometry as geometry
from . import roof_return_judge as survey


class Registered:
    def __init__(self, photo, roof, g, points, judge, *, omit=None):
        frame = geometry.Roof(photo, roof, g, points)
        # The whole panel uses one independently fitted translation per building.
        # For a named incident, explicitly withhold the disputed crease and its copies.
        excluded = np.array([[-1000.0, -1000.0], [-999.0, -1000.0]]) if omit is None else omit
        shift = geometry.optics_offset(frame.anchors_for_shift(), excluded, np.zeros(2), 0.0)
        self.fitted = shift is not None
        self.shift = shift if self.fitted else np.zeros(2)
        self.judge = judge
        self.g = g

    def classify(self, lines):
        return self.judge.classify(np.asarray(lines).reshape(-1, 2, 2) + self.shift / self.g)


def reference_sets(photo, roof, g, points, native):
    fixed = survey.Judge(points, g)
    aligned = Registered(photo, roof, g, points, fixed)
    return fixed, aligned, survey.references(native, fixed), survey.references(native, aligned)
