"""Replay the archived local outlines and original Vicmap chips. No human polygons here."""

from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from .. import roof_eave_routing as engine
from . import replay_canopy_corners as parts
from .reserve_eave_routing import digest, read

FOLDER = Path("docs/mooroolbark-residential/eave-choice")
SEAM = (
    parts.BASE
    / "eave/learned/canopy/wings/steps/turns/selection/continuity/sections/lower/colour/contact/student/ends/wall/contact/seam"
)
PIN = "8551f91a8beda7a1845ba0dab05a5f22357196a6c88b64e217ac5824f1b9c8f8"


def sources():
    before = parts.PREV / "predictions.json"
    middle = parts.BASE / "predictions.json"
    current = SEAM / "predictions.json"
    data = read(middle)
    if data["source"] != digest(before) or digest(current) != PIN:
        raise ValueError("Local outline archive changed")
    draws = data["rows"]
    frames = read(before)["rows"]
    changes = read(current)["changes"]
    if len(draws) != 190 or frames.keys() != draws.keys() or not changes.keys() <= draws.keys():
        raise ValueError("Incomplete local batch")
    shapes = {}
    for uid, r in draws.items():
        p = parts.polygon(r["footprint"])
        update = changes.get(uid, {})
        if "outline" in update:
            p = Polygon(update["outline"])
        elif "patches" in update:
            p = parts.envelopes(p, update["patches"])["projected"]
        if not p.is_valid:
            raise ValueError("Invalid source")
        shapes[uid] = p
    origins = {
        k: np.asarray(r["frame"]["bounds"][:2]) + r["frame"]["offset"] for k, r in frames.items()
    }
    for uid, r in draws.items():
        source = frames[uid]
        frame = source["frame"]
        offset = frame["offset"]
        photo = (parts.PREV / frame["src"]).resolve()
        if (
            offset != r["origin"]
            or frame["chipSha256"] != r["source"]
            or digest(photo) != r["source"]
        ):
            raise ValueError("Local image changed")
        rgb = cv2.imread(str(photo))[:, :, ::-1].copy()
        p = translate(shapes[uid], *offset)
        peers = []
        for key, origin in origins.items():
            delta = origin - origins[uid] + offset
            if key != uid and np.max(np.abs(delta)) < 2 * max(rgb.shape):
                peers.append(translate(shapes[key], *delta))
        protect = uid in changes or bool(r["parts"]) or bool(p.interiors)
        yield uid, p, rgb, source["g"], peers, protect, source


def predict():
    for uid, p, rgb, g, peers, protect, src in sources():
        retained = engine.result("retained", "existing footprint")
        if protect:
            act = engine.result("review", "protected assembly or opening")
        else:
            act = engine.route(p, rgb, g, peers, prior=retained)
        # This neighbourhood is an incomplete set of known local footprints.
        # Keep any positive evidence as a drawing to review, never a live join.
        yield dict(
            code=uid,
            g=g,
            action=act,
            before=list(p.exterior.coords),
            holes=[list(x.coords) for x in p.interiors],
            origin=src["frame"]["offset"],
            sha=src["photo"],
            frame=src["frame"]["chipSha256"],
            peers=len(peers),
        )


if __name__ == "__main__":
    from collections import Counter

    print(Counter(v["action"]["reason"] for v in predict()))
