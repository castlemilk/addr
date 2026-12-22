"""Opt-in research detector. Only the measured route accepts optional aligned heights."""

import numpy as np
from shapely import Polygon

from . import roof_contact_detector as previous
from . import roof_student_decision as gate
from . import roof_student_network as network
from . import roof_student_patch as patch
from .roof_eave_profiles import profiles
from .training.student_roof_data import DEST, read

base = previous.base


def weights():
    from .training.fit_roof_student import fingerprints

    w = read(DEST / "model.json")
    if w["input"] != fingerprints():
        raise ValueError("Different model or decision")
    return w


def load(device="cpu"):
    w = weights()
    students = {
        name: network.restore(DEST / (name + ".npz"), device)
        for name in ("laser", "student", "repeat")
    }
    return previous.load(), w, students


def apply(
    p,
    edge,
    ring,
    j,
    g,
    prior,
    vec,
    old,
    w,
    *,
    complete,
    clearance,
    seams=(),
    veto=False,
    h=None,
    **codes,
):
    guard = dict(clearance=clearance, complete=complete, seams=seams)
    if h is not None and not np.isfinite(h).all():
        h = None
    earlier = previous.route(p, edge, ring, j, g, prior, vec, h, old, **guard)
    choice = gate.decide(
        p, edge, ring, j, g, earlier["pick"], vec, w, veto=veto, h=h, **guard, **codes
    )
    if earlier["draft"] and not choice["pick"] and not veto:
        choice.update(draft=earlier["draft"], action="prior draft")
    return earlier, choice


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
    """p, neighbours and seams share RGB pixels. Grid origin is the image edge in grid metres."""
    if (
        protected
        or scope != "footprint"
        or not np.isfinite(g)
        or g <= 0
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
        or p.geom_type != "Polygon"
        or p.is_empty
        or not p.is_valid
        or p.interiors
        or len(p.exterior.coords) > 64
    ):
        return
    (earlier, old), w, students = models
    lines = base.segments(rgb, g)
    offers = base.roof.offers(p, rgb, g, lines)
    if not offers:
        return dict(accepted=None, draft=None, decision="no candidates", proposals=[])
    other = () if neighbours is None else list(neighbours)
    complete = neighbours is not None and not incomplete
    q = [item[1] for item in offers]
    edges = [item[0] for item in offers]
    x = base.roof.features(rgb, g, offers, lines)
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
        neighbours=other if neighbours is not None else None,
        seams=seams,
        incomplete=incomplete,
        rgb=rgb,
    )
    result["proposals"] = [dict(ring=q[i].tolist(), votes=votes[i].tolist()) for i in result["top"]]
    result["draft"] = None
    if not result["top"]:
        return result
    j = result["top"][0]
    vec = previous.contact.row(p, q, votes, x, j, g, chips[j], other)
    dist = min((Polygon(q[j]).distance(z) * g for z in other), default=1000.0)
    h = (
        previous.heights.relief(surface, p, q[j], g, origin, spacing)
        if surface is not None
        else None
    )
    codes = dict(sides=profiles(surface, q[j], g, origin, spacing)) if h is not None else {}
    if h is None or not np.isfinite(h).all():
        image = patch.photograph(rgb, patch.window(q[j], g))[None]
        net = {k: network.predict(m, image)[0] for k, m in students.items()}
        codes = dict(laser=net["laser"], student=(net["student"] + net["repeat"]) * 0.5)
    veto = not complete and base.guard.competing_edge(rgb, q[j], g)
    _, choice = apply(
        p,
        edges[j],
        q[j],
        j,
        g,
        result["accepted"],
        vec,
        old,
        w,
        complete=complete,
        clearance=dist,
        seams=seams,
        veto=veto,
        h=h,
        **codes,
    )
    result.update(
        accepted=choice["pick"],
        decision=choice["action"],
        draft=choice["draft"],
        score=choice["score"],
        source=choice.get("source"),
    )
    return result
