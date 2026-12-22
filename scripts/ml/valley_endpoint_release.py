"""Check whether an image-derived valley endpoint belongs in the assembled roof drawing."""

from functools import lru_cache

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from . import valley_endpoint_field as field
from . import valley_endpoint_routes as routes

ROUTES = field.CARD.with_name(field.VERSION + "-routes.npz")
GATE = field.CARD.with_name(field.VERSION + "-outlet.npz")


def options(image, roof, g, base, weights, directions):
    search = routes.Routes(image, roof, g)
    bank = search.bank
    ranked = [*field.ranked(bank, weights), *search.ranks(base, directions["codebook"], directions)]
    if not ranked:
        return []
    faces = [Polygon(f["ring"], f["holes"]).boundary for f in base["roofFaces"]]
    old = [(r["kind"], np.asarray(r["points"]) * g) for r in base["lines"]]
    result = []
    for line in ranked:
        p = np.asarray(line["points"])
        m = p * g
        is_route = "routeFeatures" in line
        if is_route:
            x = np.asarray(line.pop("routeFeatures"))
        else:
            x = np.r_[bank.features(bank.anchors[line["anchor"]], m[None])[0], np.zeros(10)]
        end = Point(p[1])
        prior = []
        for kind in ("ridge", "hip", "valley"):
            other = [q for k, q in old if k == kind]
            prior.extend(
                [
                    min((LineString(q).distance(Point(m[1])) for q in other), default=25),
                    min((np.linalg.norm(q - m[1], axis=1).min() for q in other), default=25),
                    min((np.linalg.norm(q - m[0], axis=1).min() for q in other), default=25),
                ]
            )
        context = [
            float(is_route),
            line["score"],
            len(bank.anchors),
            min((end.distance(f) * g for f in faces), default=25),
            len(faces),
            *np.minimum(prior, 25),
        ]
        result.append({**line, "x": np.r_[context, x].astype(np.float32).tolist()})
    return result


def sorted_options(raw, gate, mode):
    if not raw:
        return []
    ep = np.array([r["score"] for r in raw])
    q = field.probabilities(np.asarray([r["x"] for r in raw]), gate)
    values = {"endpoint": ep, "outlet": q, "combined": np.sqrt(q * ep)}[mode]
    return sorted(
        (
            dict(anchor=r["anchor"], points=r["points"], score=float(s))
            for r, s in zip(raw, values, strict=True)
        ),
        key=lambda r: -r["score"],
    )


@lru_cache(maxsize=2)
def load_weights(path, expected):
    if field.parent.trial.digest(path) != expected:
        raise ValueError("Outlet verifier weights changed")
    with np.load(path, allow_pickle=False) as w:
        return dict(w)


def infer(image, roof, g, base):
    cfg, weights = field.registered()
    if cfg["releaseCode"] != field.parent.trial.digest(__file__) or cfg[
        "routeCode"
    ] != field.parent.trial.digest(routes.__file__):
        raise ValueError("Endpoint decision changed")
    raw = options(image, roof, g, base, weights, load_weights(ROUTES, cfg["routeWeights"]))
    ranked = sorted_options(raw, load_weights(GATE, cfg["outletWeights"]), cfg["rule"]["mode"])
    graph = field.apply(base, roof, g, ranked, cfg["rule"])
    return {**graph, "checkpointSha256": field.parent.trial.digest(field.CARD)}, ranked


def predict(image, roof, g):
    graph, _ = infer(image, roof, g, field.parent.predict(image, roof, g))
    return graph
