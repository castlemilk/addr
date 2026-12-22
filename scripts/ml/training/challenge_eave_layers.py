"""Repeat the two bad translations and block a neighbour at each new extension."""

from collections import Counter
from pathlib import Path

import cv2
from shapely.affinity import translate

from . import stable_eave_layers as stable
from .reserve_eave_layers import OUT, PRIOR, digest, read, save

FILE = OUT / "challenge.json"


def checks():
    if stable.signature() != read(stable.LOCK):
        raise ValueError("Unverified parent")
    stable.init()
    engine = stable.engine
    seen = Counter()
    frames = read(stable.archive.parts.PREV / "predictions.json")["rows"]
    wide = read(OUT / "wide.json")["id"]
    ids = {r["code"]: r for r in read(PRIOR / "extent.json")["audit"]}
    examples = []
    for row in read(stable.OUTPUT):
        k = row["code"]
        n = ids[k]["number"]
        if ids[k]["group"] != "accepted" and "full" not in row:
            continue
        file = stable.original(row, frames, wide)
        if digest(file) != row["sha"]:
            raise ValueError("Different image")
        p, q = stable.score.outlines(row)
        g = row["g"]
        if "full" in row:
            z = q.difference(p)
            other = z.representative_point().buffer(0.2 / g)
            verdict, why = engine.contact(p, q, g, [other])
            if verdict is not None:
                raise ValueError("Admitted conflicting neighbour")
            seen["crossing vetoes"] += 1
            examples.append(dict(number=n, case="neighbour", result=why))
        if ids[k]["group"] != "accepted":
            continue
        rgb = cv2.imread(str(file))[:, :, ::-1].copy()
        seen["clean " + row["frame"]["state"]] += 1
        for i, (dx, dy) in enumerate([(1, 0), (0, 1), (-1, 0), (0, -1)]):
            shifted = translate(p, 1.5 * dx / g, 1.5 * dy / g)
            decision = engine.check_frame(shifted, rgb, g)
            seen["shifted " + decision["state"]] += 1
            if (n, i) in ((141, 3), (203, 0)):
                # Deliberately offer an apparent continuation on the displaced input.
                # This checks the alignment decision, independent of the shape generator.
                rec = engine.predict(shifted, rgb, g, [], stable.heads)
                examples.append(
                    dict(
                        number=n,
                        case="shift",
                        dx=dx * 1.5,
                        dy=dy * 1.5,
                        frame=decision,
                        changed="full" in rec,
                    )
                )
    return dict(
        source=digest(Path(__file__)),
        model=digest(stable.LOCK),
        counts=dict(seen),
        examples=examples,
    )


if __name__ == "__main__":
    save(FILE, checks())
    print(read(FILE))
