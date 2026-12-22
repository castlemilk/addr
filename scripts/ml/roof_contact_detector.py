"""Opt-in inference with the same decision used to score the frozen candidate bank."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import roof_contact_decision as gate
from . import roof_contact_features as contact
from . import roof_contact_profile as profile
from . import roof_section_detector as base
from . import roof_section_relief as heights
from .training.section_contact_data import DEST, OUT, digest, read


def weights():
    w = read(DEST / "model.json")
    if (
        w["gate"] != digest(Path(gate.__file__))
        or w["relief"] != digest(Path(heights.__file__))
        or w["baseline"] != digest(OUT / "scale.json")
    ):
        raise ValueError("Different contact model")
    return w


def refined():
    w = weights()
    fitted = read(DEST / "profile.json")
    if fitted["model"] != digest(DEST / "model.json") or fitted["code"] != digest(
        Path(profile.__file__)
    ):
        raise ValueError("Different contact profile")
    return dict(w, limits=fitted["limits"])


def load(*, initial=False):
    return base.load(), weights() if initial else refined()


def route(*args, **kwargs):
    """Keep secondary span matches as review drafts until verified."""
    ranked = profile.decide(*args, **kwargs)
    first = gate.decide(*args, **kwargs)
    if ranked["action"] == "draw" and first["pick"] is None:
        return dict(ranked, pick=None, draft=ranked["pick"], action="check partial span")
    return dict(ranked, draft=None)


def propose(
    p,
    rgb,
    g,
    models,
    *,
    neighbours=None,
    seams=(),
    incomplete=False,
    scope="footprint",
    protected=False,
    surface=None,
    origin=(0.0, 0.0),
    spacing=0.5,
):
    """Provide a complete map (empty list if surveyed clear) for new auto selections.

    surface is an optional registered elevation grid and origin is the offset
    of the photo from the grid's upper left corner in metres, positive down.
    """
    if (
        protected
        or scope != "footprint"
        or not np.isfinite(g)
        or g <= 0
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or p.geom_type != "Polygon"
        or p.is_empty
        or p.interiors
        or not p.is_valid
        or len(p.exterior.coords) > 64
    ):
        return
    earlier, model = models
    lines = base.segments(rgb, g)
    choices = base.roof.offers(p, rgb, g, lines)
    other = () if neighbours is None else neighbours
    if not choices:
        result = dict(accepted=None, decision="no candidates", proposals=[])
    else:
        q = [item[1] for item in choices]
        edges = [item[0] for item in choices]
        x = base.roof.features(rgb, g, choices, lines)
        chips = base.pixels.pixels.chips(rgb, q, g)
        votes = base.select.votes(
            base.choices.responses(x, earlier[0]), base.pixels.predict(earlier[1], chips)
        )
        _, result = base.evaluate(
            p,
            edges,
            q,
            votes,
            x,
            g,
            earlier,
            neighbours=neighbours,
            seams=seams,
            incomplete=incomplete,
            rgb=rgb,
        )
        result["proposals"] = [
            dict(ring=q[i].tolist(), votes=votes[i].tolist()) for i in result["top"]
        ]
        if result["top"]:
            j = result["top"][0]
            vec = contact.row(p, q, votes, x, j, g, chips[j], other)
            h = (
                heights.relief(surface, p, q[j], g, origin, spacing)
                if surface is not None
                else None
            )
            dist = min((Polygon(q[j]).distance(z) * g for z in other), default=1000.0)
            choice = route(
                p,
                edges[j],
                q[j],
                j,
                g,
                result["accepted"],
                vec,
                h,
                model,
                clearance=dist,
                complete=neighbours is not None and not incomplete,
                seams=seams,
            )
            result.update(
                accepted=choice["pick"],
                draft=choice["draft"],
                decision=choice["action"],
                contact=choice["score"],
                source=choice["source"],
            )
    start = Polygon(result["accepted"]["outline"]) if result["accepted"] else p
    result["visual"] = base.colour.trace(start, rgb, g, neighbours=other, seams=seams)
    return result
