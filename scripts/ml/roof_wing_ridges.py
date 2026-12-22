"""Carry forward whole-wing ridge acceptance; submit newly proposed summits for review."""

import json

from . import roof_wing_release as trial

VERSION = "roof-wing-ridges-v33.1"
CARD = trial.CARD.with_name(VERSION + ".json")


def registered():
    card = json.loads(CARD.read_bytes())
    if (
        card["version"] != VERSION
        or card["code"] != trial.digest(__file__)
        or card["sourceModel"] != trial.digest(trial.CARD)
    ):
        raise ValueError("Ridge release does not match the registered drawing")
    return trial.digest(CARD)


def select(base, experimental, checkpoint):
    peaks = list(base["apexes"])
    old = {r["id"] for r in peaks}
    extra = [{**q, "kind": "apex"} for q in experimental["apexes"] if q["id"] not in old]
    return {
        **experimental,
        "version": VERSION,
        "checkpointSha256": checkpoint,
        "apexes": peaks,
        "wingReview": [*extra, *experimental["wingReview"]],
    }


def predict(im, roof, g):
    key = registered()
    base = trial.parent.predict(im, roof, g)
    raw = trial.compute(im, roof, g, base, trial.config())
    return select(base, raw, key)
