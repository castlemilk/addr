"""Fit one threshold for independent agreement using the validation split only."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from .. import roof_wall_agreement as agree
from .wall_validation import OUT, current, dataset, digest, live, write


def calibrate():
    val = list(dataset("validation"))
    parent = current("validation")
    weights = dict(np.load(OUT / "walls.npz"))
    vals = []
    grouped = np.split(
        live.score([b["x"] for a in val for b in a["bank"]], weights),
        np.cumsum([len(a["bank"]) for a in val])[:-1],
    )
    for (r, old, _), a, scores in zip(parent, val, grouped, strict=True):
        if r["uid"] != a["uid"] or r["tile"] != a["tile"]:
            raise ValueError("Alignment")
        if not old or old.get("pick") or not a["bank"]:
            continue
        v = agree.match(a["p"], a["bank"], 0.125, a["near"], scores, old)
        if not v:
            continue
        q = Polygon(v["pick"]["part"])
        idx = next(i for i, b in enumerate(a["bank"]) if q.equals(Polygon(b["ring"])))
        quality = a["labels"][idx]
        vals.append(
            dict(**v, uid=a["uid"], hit=bool(min(quality) >= 0.65), bad=bool(quality[0] < 0.65))
        )
    grid = []
    for score in (0.0, 0.05, 0.1, 0.15, 0.20, 0.25):
        for contrast in (0.3, 0.5, 0.65):
            rule = dict(score=score, contrast=contrast, area=30.0, depth=5.0)
            accepted = [v for v in vals if agree.select(v, rule, {})]
            grid.append(
                dict(
                    **rule,
                    n=len(accepted),
                    good=sum(v["hit"] for v in accepted),
                    bad=sum(v["bad"] for v in accepted),
                )
            )
    valid = [r for r in grid if r["n"] >= 3 and r["good"] == r["n"]]
    rule = max(valid, key=lambda r: (r["good"], r["contrast"], r["score"]), default=None)
    print("Validation", len(vals), rule, flush=True)
    for v in vals:
        print(v["uid"][:11], round(v["score"], 3), round(v["contrast"], 2), v["hit"], v["bad"])
    write(
        OUT / "agreement.json",
        dict(
            rule=rule,
            reviewRule=dict(score=0.2, area=30.0, depth=5.0, contrast=0.3),
            validation=vals,
            grid=grid,
            module=digest(Path(agree.__file__)),
            parent=digest(OUT / "policy.json"),
            trainer=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    calibrate()
