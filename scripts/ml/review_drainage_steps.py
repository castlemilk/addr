"""Draw one line per drainage run and flag possible level changes for inspection."""

from . import roof_drainage_seams as seams
from .fieldwork_roof_outline import fits_eave

VERSION = "roof-drainage-seams-v3.1"


def resolve(graph, roof, g, scores, policy):
    assembled = seams.assemble(graph, roof, g, {uid: p[0] for uid, p in scores.items()})
    fallback = not fits_eave(assembled, roof, g)
    result = graph if fallback else assembled
    checks = []
    for q, drawn in seams.candidates(graph, g):
        support, step, valley = scores[q["id"]]
        if step >= policy["step"] and valley <= policy["stepValleyMax"]:
            checks.append(
                dict(
                    id=q["id"],
                    points=q["points"],
                    wasDrawn=drawn,
                    stepScore=round(step, 4),
                    valleyScore=round(valley, 4),
                    support=round(support, 4),
                )
            )
    return {
        **result,
        "raisedStepChecks": checks,
        "drainageReview": {"status": "retained prior drawing" if fallback else "reviewed runs"},
    }


def predict(image, roof, g, graph, *, views=(), factor=1.0, origin=(0.0, 0.0)):
    rows, optical, geometry = seams.features(
        image, roof, g, graph, views=views, factor=factor, origin=origin
    )
    scores = seams.score(rows, optical, geometry)
    return resolve(graph, roof, g, scores, seams.registered()[1]["policy"])
