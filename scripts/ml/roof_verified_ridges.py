"""Require a repeatable level crest before changing an existing hip into a ridge."""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from . import roof_height_ridges as v20

VERSION = "verified-height-ridges-v20.1"
REGISTRATION = v20.REGISTRATION.with_name(VERSION + ".json")


def roof_mask(size, roof):
    mask = np.zeros((size[1], size[0]), np.uint8)
    for i, ring in enumerate([roof.exterior, *roof.interiors]):
        cv2.fillPoly(mask, [np.rint(ring.coords).astype(np.int32)], int(i == 0))
    return mask


def level_on_second_profile(p, mask, surface):
    """Resample the earlier flight at nine stations using source-pixel roof membership."""
    delta = p[1] - p[0]
    pixels = np.linalg.norm(delta)
    if pixels * surface.gsd < 1.7:
        return False
    t = np.linspace(0.12, 0.88, 9)
    stations = p[0] + t[:, None] * delta
    normal = np.array([-delta[1], delta[0]]) / (pixels * surface.gsd)
    sites = stations[:, None] + np.array([-2.25, -1, 0, 1, 2.25])[None, :, None] * normal
    indices = np.rint(sites).astype(np.intp)
    x, y = indices[..., 0], indices[..., 1]
    inside = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    inside[inside] = mask[y[inside], x[inside]] > 0
    pos = (sites + 0.5) * surface.gsd + surface.offset
    coords = np.stack((pos[..., 1], pos[..., 0]))
    height = map_coordinates(
        surface.dsm, coords, order=1, mode="constant", cval=np.nan, prefilter=False
    )
    terrain = map_coordinates(
        surface.terrain, coords, order=1, mode="constant", cval=np.nan, prefilter=False
    )
    above = height - terrain
    valid = (inside & np.isfinite(above) & (above > 1.8) & (above < 35)).all(axis=1)
    if valid.sum() < 4:
        return False
    centre = height[valid, 2]
    along = t[valid] * pixels * surface.gsd
    slope, intercept = np.polyfit(along, centre, 1)
    down = (centre[:, None] - height[valid][:, [0, 4]]) / 2.25
    return bool(
        abs(slope) <= 0.11
        and np.max(abs(centre - along * slope - intercept)) <= 0.46
        and np.median(down, axis=0).min() > 0.045
        and (down.sum(axis=1) > 0.20).mean() >= 0.70
    )


def verify(photo, roof, surface, before, proposed):
    """Replay approved edits on the original graph so a retained hip keeps its identity and endpoints."""
    mask = None
    findings = {}
    layers = []
    for old, new in [(before, proposed), (before["reviewCrests"], proposed["reviewCrests"])]:
        edits = new["heightRidgeEdits"]
        held = []
        accepted = []
        for e in edits:
            output = e["after"]
            if e["method"] == "retype":
                k = v20.geometry_key(output)
                if k not in findings:
                    if mask is None:
                        mask = roof_mask(photo.size, roof)
                    findings[k] = level_on_second_profile(
                        np.asarray(output["points"]), mask, surface
                    )
                if not findings[k]:
                    held.append(e["before"]["id"])
                    continue
            accepted.append(
                (
                    e["method"],
                    e["before"]["id"] if e["before"] else None,
                    np.asarray(output["points"]) if output else None,
                    output["score"] if output else None,
                )
            )
        result = v20.update(old, accepted) if held else new
        layers.append({**result, "retainedHips": held})
    return {**layers[0], "reviewCrests": layers[1], "heightEvidence": proposed["heightEvidence"]}


@lru_cache(maxsize=2)
def release(raw, parent_raw):
    sha = v20.parent.model.pair_model.sha
    reg = json.loads(raw)
    if (
        reg["version"] != VERSION
        or reg["parent"] != sha(parent_raw)
        or reg["code"] != sha(Path(__file__).read_bytes())
    ):
        raise ValueError("Confirmed height model has changed")
    return sha(raw)


def predict(photo, roof, g, surface=None):
    parent_raw = v20.REGISTRATION.read_bytes()
    signature = release(REGISTRATION.read_bytes(), parent_raw)
    card, forest, _ = v20.release(parent_raw, v20.parent.REGISTRATION.read_bytes())
    before = v20.parent.predict(photo, roof, g)
    if before["checkpointSha256"] != card["parent"]:
        raise ValueError("Parent ridge model has changed")
    proposed = v20.refine(photo, roof, g, before, surface, forest, card["policy"])
    return {
        **verify(photo, roof, surface, before, proposed),
        "version": VERSION,
        "checkpointSha256": signature,
    }
