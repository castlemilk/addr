"""Check the directional coverage of the frozen search. No reader marks or new outlines."""

from pathlib import Path

import numpy as np
from shapely import Polygon, union_all

from . import wide_eave_alternatives as first
from .prepare_eave_alternatives import OUT, digest, read, save

RADIUS = 3.7
INNER, OUTER = 2.5, 5.5


def centres(n):
    a = np.arange(n) * (2 * np.pi / n)
    return RADIUS * np.column_stack((np.cos(a), np.sin(a)))


def coverage(n):
    # Test continuous search discs at each 10 cm destination. This is an upper
    # bound on reachability. Cropping and actual RGB evidence can still fail.
    xs = np.arange(-55, 56)
    grid = np.stack(np.meshgrid(xs, xs), axis=-1).reshape(-1, 2)
    d2 = (grid**2).sum(1)
    points = grid[(d2 > 25**2) & (d2 < 55**2)] * 0.1
    votes = (
        np.linalg.norm(points[:, None] - centres(n), axis=-1) <= first.optical.WINDOW + 1e-9
    ).sum(1)
    return dict(
        starts=n,
        positions=len(points),
        minimum=int(votes.min()),
        fewerThanTwo=int((votes < 2).sum()),
    )


def check(p, rgb, g, near, frozen):
    frame = first.model.frame(p, g, rgb.shape)
    if frame is None or near is None:
        return dict(status="unknown", starts=[])
    xy, n, lens = frame

    def fit(x):
        return first.optical.inspect(first.optical.scan(rgb, g, *frame, x), n, lens)

    initial = fit(np.zeros(2))
    if initial["opposed"]:
        return dict(status="already supported", starts=[])
    # Keep every start with destination evidence. Check whether new directions
    # find a competing answer instead of counting near-identical pixels as votes.
    other = union_all(near)
    outcomes = []
    for idx, centre in enumerate(centres(16)):
        local = first.optical.scan(rgb, g, *frame, centre)
        delta, margin, spread = first.optical.search(local, n, lens)
        move = centre + delta
        if not INNER < np.linalg.norm(move) < OUTER or spread > 0.50:
            continue
        q = Polygon(xy + move / g)
        if first.model.frame(q, g, rgb.shape) is None:
            continue
        result = fit(move)
        if (
            result["sides"] < 4
            or not result["opposed"]
            or result["support"] <= initial["support"] + 0.15
        ):
            continue
        extra = q.difference(p).intersection(other).area * g * g
        outcomes.append(
            dict(
                start=idx,
                shift=move.round(4).tolist(),
                margin=round(float(margin), 4),
                spread=round(float(spread), 4),
                support=round(float(result["support"]), 4),
                conflict=bool(extra > 0.01 or p.intersection(other).area * g * g > 1),
            )
        )
    if not outcomes:
        return dict(status="no supported shift", starts=[])
    winner = max(outcomes, key=lambda r: r["support"])
    centre = np.asarray(frozen["shift"] if frozen else winner["shift"])
    close = [r for r in outcomes if np.linalg.norm(r["shift"] - centre) < 0.45]
    rivals = [
        r
        for r in outcomes
        if np.linalg.norm(r["shift"] - centre) > 0.70 and winner["support"] - r["support"] < 0.08
    ]
    if any(r["conflict"] for r in close):
        status = "mapped conflict"
    elif rivals or len(close) < 2:
        status = "ambiguous"
    else:
        status = "repeatable on same image"
    return dict(
        status=status,
        starts=outcomes,
        agreeing=len(close),
        newStartsAgreeing=sum(r["start"] % 2 for r in close),
        rivals=len(rivals),
    )


def main():
    first.trial.verify()
    locked = read(OUT / "wide.json")
    if (
        read(first.trial.LOCK) != first.trial.signature()
        or locked["source"] != digest(Path(first.__file__))
        or locked["lock"] != digest(first.trial.LOCK)
    ):
        raise ValueError("Changed earlier search")
    prior = {r["code"]: r for r in locked["cases"]}
    rows = []
    for a, p, rgb, _, near in first.trial.sample.sources():
        old = prior.get(a["code"])
        now = check(p, rgb, first.trial.reserve.G, near, old)
        if old and (
            old["sha"] != a["sha"]
            or now.get("agreeing", 0) - now.get("newStartsAgreeing", 0) != old["votes"]
        ):
            raise ValueError("Earlier vote count changed")
        rows.append(dict(code=a["code"], sha=a["sha"], **now))
    if [r["code"] for r in rows] != locked["checked"]:
        raise ValueError("Different input set")
    record = dict(
        coverage=[coverage(n) for n in (8, 12, 16)],
        source=digest(Path(__file__)),
        parent=digest(OUT / "wide.json"),
        reviewOnly=True,
        cases=rows,
    )
    save(OUT / "directions.json", record)
    print(record["coverage"])
    print([r for r in rows if r["starts"]])


if __name__ == "__main__":
    main()
