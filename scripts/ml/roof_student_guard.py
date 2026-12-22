"""Hold a strong uniform dark band at the join for inspection, even if height is convincing."""

from pathlib import Path

import numpy as np

from . import roof_student_detector as live
from .roof_contact_features import appearance
from .training.student_roof_data import DEST, digest, read


def darkness(mean, spread):
    # Change in intensity across the join, discounted for uneven illumination.
    return -mean - 2 * spread


def hold(decision, source, band, limit):
    return decision == "draw" and source == "measured" and (not np.isfinite(band) or band > limit)


def load(device="cpu"):
    w = read(DEST / "contrast.json")
    if w["model"] != digest(DEST / "model.json") or w["rule"] != digest(Path(__file__)):
        raise ValueError("Mismatch in decision rule")
    return live.load(device), w["limit"]


def propose(p, rgb, g, models, **context):
    earlier, limit = models
    result = live.propose(p, rgb, g, earlier, **context)
    if not result or not result.get("accepted") or result["decision"] != "draw":
        return result
    ring = result["accepted"]["part"][:4]
    chip = live.base.pixels.pixels.chips(rgb, [ring], g)[0]
    v = appearance(chip).astype("f4")
    if hold(result["decision"], result.get("source"), darkness(v[17], v[18]), limit):
        result.update(draft=result["accepted"], accepted=None, decision="dark join")
    return result
