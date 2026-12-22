"""Judge only. A corner addition cannot repair a pre-existing excess beyond tolerance."""

from collections import Counter

from shapely import Polygon

from . import score_visible_eaves as judge
from .collect_eave_shadow_join import digest, read, save
from .reserve_visible_eaves import OUT

DIAG = OUT / "residuals.json"


def classify():
    if (
        read(judge.run.LOCK) != judge.run.files()
        or digest(judge.SCORES) != read(judge.REPORT)["files"][str(judge.SCORES)]
    ):
        raise ValueError("Unverified scores")
    predictions = {p["code"]: p for p in read(judge.run.PRED)["local"]}
    rows = []
    for result in read(judge.SCORES)["edited"]:
        if result["values"]["after"]["maxM"] <= 0.35:
            continue
        r = predictions[result["code"]]
        g = r["g"]
        p = Polygon(*r["shapes"]["after"])
        y = Polygon(*result["truth"])
        # A tiny outward buffer adjustment bounds the arc discretisation error.
        limit = 0.3501 / g
        extra = (p - y.buffer(limit, quad_segs=64)).area * g**2
        missing = (y - p.buffer(limit, quad_segs=64)).area * g**2
        kind = {
            (True, True): "both",
            (True, False): "excess",
            (False, True): "gap",
            (False, False): "check",
        }[extra > 1e-6, missing > 1e-6]
        rows.append(
            dict(
                number=result["number"],
                kind=kind,
                reason=r["reason"],
                outsideM2=round(extra, 4),
                missingM2=round(missing, 4),
            )
        )
    return dict(
        lock=digest(judge.REPORT),
        counts=dict(Counter(r["kind"] for r in rows)),
        rows=sorted(rows, key=lambda r: -r["outsideM2"] - r["missingM2"]),
    )


if __name__ == "__main__":
    result = classify()
    save(DIAG, result)
    print(result["counts"], result["rows"][:3])
