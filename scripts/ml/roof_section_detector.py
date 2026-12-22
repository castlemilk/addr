"""Research inference for one roof. No survey target or neighbouring IDs required."""

from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from . import roof_colour_eaves as colour
from . import roof_lower_guard as guard
from . import roof_lower_sections as roof
from . import roof_section_choice as select
from . import roof_section_support as safety
from .roof_level_support import segments
from .training import collect_section_choices as choices
from .training import train_section_pixels as pixels
from .training.section_rank_data import OUT, digest, read


def load():
    support = read(OUT / "scale.json")
    model = read(OUT / "model.json")
    photo = read(OUT / "appearance.json")
    if (
        digest(OUT / "appearance.npz") != photo["sha"]
        or digest(OUT / "appearance.json") != model["pixels"]
        or digest(OUT / "rank.json") != model["rankModel"]
        or digest(Path(safety.__file__)) != support["support"]
        or digest(Path(select.__file__)) != model["choice"]
    ):
        raise ValueError("Mismatched model components")
    return choices.models(), pixels.restore(), support["policy"]


def evaluate(
    p, edges, rings, a, x, g, models, *, neighbours=None, seams=(), incomplete=False, rgb=None
):
    (old, _), _, policy = models
    initial = guard.reviewed(
        p,
        edges,
        rings,
        a[:, 0],
        g,
        old,
        x,
        lambda: rgb,
        neighbours=neighbours,
        seams=seams,
        incomplete=incomplete,
    )
    before = initial if initial and "outline" in initial else None
    choice = select.choose(
        p,
        edges,
        rings,
        a,
        g,
        policy,
        neighbours=neighbours,
        seams=seams,
        previous=before,
        incomplete=incomplete,
        rgb=rgb,
    )
    choice = safety.review(
        p, choice, a, () if neighbours is None else neighbours, g, policy, seams=seams
    )
    return before, choice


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
):
    """Source-pixel footprint. 'visual' is optional photo-space evidence only."""
    if (
        protected
        or scope != "footprint"
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or not np.isfinite(g)
        or g <= 0
        or p.geom_type != "Polygon"
        or p.is_empty
        or p.interiors
        or not p.is_valid
        or len(p.exterior.coords) > 64
    ):
        return
    lines = segments(rgb, g)
    candidates = roof.offers(p, rgb, g, lines)
    other = () if neighbours is None else neighbours
    if candidates:
        q = [ring for _, ring, _ in candidates]
        x = roof.features(rgb, g, candidates, lines)
        evidence = choices.responses(x, models[0])
        a = select.votes(evidence, pixels.predict(models[1], pixels.pixels.chips(rgb, q, g)))
        _, result = evaluate(
            p,
            [j for j, _, _ in candidates],
            q,
            a,
            x,
            g,
            models,
            neighbours=neighbours,
            seams=seams,
            incomplete=incomplete,
            rgb=rgb,
        )
        result["proposals"] = [dict(ring=q[i].tolist(), votes=a[i].tolist()) for i in result["top"]]
    else:
        result = dict(accepted=None, decision="no candidates", proposals=[])
    start = Polygon(result["accepted"]["outline"]) if result["accepted"] else p
    result["visual"] = colour.trace(start, rgb, g, neighbours=other, seams=seams)
    return result
