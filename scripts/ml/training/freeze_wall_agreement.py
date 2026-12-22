"""Test cross-sensor review eligibility on an additional independent allocation."""

from pathlib import Path

import numpy as np
from shapely import from_wkt

from .. import roof_wall_agreement as agree
from . import outer_wall_roofs as more
from .freeze_wall_sections import (
    DEST,
    EVAL,
    OUT,
    G,
    collected,
    digest,
    inputs,
    live,
    policy,
    prior,
    read,
    register,
    tables,
    write,
)


def baseline(g):
    if g != more.NAME:
        return prior(g)
    b = read(more.OUT / "baseline.json")
    if (
        b["prior"] != digest(more.CACHE / "before.json")
        or b["model"] != policy()["prior"]
        or b["plan"] != digest(more.OUT / "reserve.json")
        or b["heights"] != digest(more.OUT / "surfaces.json")
    ):
        raise ValueError("Changed data")
    return read(more.CACHE / "before.json")


def draw(g, weights, rule, review):
    tasks = more.tasks() if g == more.NAME else tables(g)
    old = baseline(g)
    i = 0
    changes = {}
    shortlist = {}
    for job, (tile, items, near, _) in zip(tasks, inputs(DEST / g), strict=True):
        if tile != job[1]:
            raise ValueError("Wrong tile")
        data = collected(job)
        x = [b["x"] for a in data for b in a["bank"]]
        scores = np.split(
            live.score(x, weights) if x else [], np.cumsum([len(a["bank"]) for a in data])[:-1]
        )
        for item, a, s in zip(items, data, scores, strict=True):
            p = from_wkt(item["p"])
            uid = item["uid"]
            if uid != a["uid"]:
                raise ValueError("Different house")
            b = live.choose(p, a["bank"], G, near[uid], s, old[i], rule)
            if b is not old[i]:
                changes[str(i)] = b
                v = agree.match(p, a["bank"], G, near[uid], s, old[i])
                result = agree.select(v, review, old[i])
                if result is not old[i]:
                    shortlist[str(i)] = result["wallReview"]
            i += 1
    if i != len(old):
        raise ValueError("Missing examples")
    file = OUT / (g + "-changes.json")
    if g == more.NAME:
        write(file, changes)
    elif read(file) != read_back(changes):
        raise ValueError("Different earlier replay")
    output = OUT / (g + "-review.json")
    write(output, shortlist)
    print(g, i, len(changes), len(shortlist), flush=True)
    return dict(changes=digest(file), review=digest(output))


def read_back(obj):
    import json

    return json.loads(json.dumps(obj))


def main():
    if policy() != read(OUT / "policy.json"):
        raise ValueError("Changed policy")
    cfg = read(OUT / "agreement.json")
    if cfg["module"] != digest(Path(agree.__file__)) or cfg["parent"] != digest(
        OUT / "policy.json"
    ):
        raise ValueError("Different model")
    weights = dict(np.load(OUT / "walls.npz"))
    rule = read(OUT / "dev.json")["rule"]
    with register():
        waves = {g: draw(g, weights, rule, cfg["reviewRule"]) for g in (more.NAME, *EVAL)}
    write(
        OUT / "review-lock.json",
        dict(
            waves=waves,
            rule=digest(OUT / "agreement.json"),
            fresh=digest(more.OUT / "baseline.json"),
            runner=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
