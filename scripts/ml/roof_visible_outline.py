"""Conservative outline repair for one roof, without any reference or stored identifiers."""

from dataclasses import dataclass

import numpy as np

from . import roof_eave_gaps as gaps
from . import roof_eave_intersections as corners
from . import roof_visible_recovery as view


@dataclass
class Model:
    pixels: object
    bridge: tuple
    corner: tuple

    def predict(self, p, rgb, g, *, frame=None, neighbours=()):
        if (
            p.is_empty
            or not p.is_valid
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or not np.isfinite(g)
            or g <= 0
        ):
            raise ValueError("Invalid footprint or image")
        if frame is not None and (frame.is_empty or not frame.is_valid):
            raise ValueError("Invalid frame")
        near = list(neighbours)
        options = gaps.proposals(p, g)
        reg, threshold = self.bridge
        scores = reg.predict(gaps.evidence(options, rgb, g, self.pixels)) if options else []
        bridge, i = gaps.select(p, options, scores, threshold, frame)
        if i is not None and (
            options[i].support[10]
            or options[i].support[3] > np.deg2rad(10)
            or view.overlap(p, bridge, near)
        ):
            bridge = p
        q, reason = corners.resolve(p, bridge, rgb, g, self.pixels, self.corner, frame, near)
        if not q.is_valid or (p - q).area > 1e-6 or len(q.interiors) != len(p.interiors):
            raise ValueError("Unstable intersection")
        return q, reason

    def review(self, p, original, rgb, g, *, frame, neighbours=()):
        return view.recover(
            p, original, rgb, g, self.pixels, self.bridge, frame=frame, neighbours=neighbours
        )
