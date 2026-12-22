"""Draw a second ridge beside an earlier one only when the native aerial separates both crests."""

import json

import numpy as np

from . import roof_line_continuity as continuity
from . import roof_wing_ridges as previous

trial = previous.trial
VERSION = "roof-wing-ridges-v33.2"
CARD = trial.CARD.with_name(VERSION + ".json")


def registered():
    card = json.loads(CARD.read_bytes())
    if (
        card["version"] != VERSION
        or card["code"] != trial.digest(__file__)
        or card["prior"] != previous.registered()
        or card["continuity"] != trial.digest(continuity.__file__)
    ):
        raise ValueError("Roof crest conflict policy differs from the registered model")
    return trial.digest(CARD)


def compute(im, roof, g, base, layer, checkpoint):
    ids = {r["id"] for r in base["lines"]}
    older = [r for r in base["lines"] if r["kind"] == "ridge"]
    additions = [r for r in layer["lines"] if r["id"] not in ids]
    keep, checks = [], []
    aerial = None
    for q in additions:
        blocked = []
        if q["kind"] == "ridge":
            for p in [*older, *[r for r in keep if r["kind"] == "ridge"]]:
                band = continuity.overlap(np.array(q["points"]), np.array(p["points"]), g)
                if band is None:
                    continue
                if aerial is None:
                    aerial = continuity.Aerial(im, roof, g)
                if not continuity.separated(aerial, band, [*base["lines"], *keep], q["kind"]):
                    blocked.append(p["id"])
        if blocked:
            checks.append(
                {**q, "source": "checkAdjacentCrestOrValley", "competesWith": blocked, "faces": []}
            )
        else:
            keep.append(q)
    if not checks:
        return {**layer, "version": VERSION, "checkpointSha256": checkpoint}
    # A withheld fold must not continue to split the surface or appear as an
    # accepted seam. Rebuild only from the baseline and the surviving additions.
    region = (
        trial.face_graph(base, roof, g, [*base["lines"], *keep], [r["points"] for r in keep])
        if keep
        else {k: base[k] for k in ("lines", "roofFaces", "visibleSeams", "faceAudit")}
    )
    return {
        **layer,
        **region,
        "version": VERSION,
        "checkpointSha256": checkpoint,
        "wingReview": [*checks, *layer["wingReview"]],
    }


def predict(im, roof, g):
    key = registered()
    base = trial.parent.predict(im, roof, g)
    candidate = trial.compute(im, roof, g, base, trial.config())
    selected = previous.select(base, candidate, previous.registered())
    return compute(im, roof, g, base, selected, key)
