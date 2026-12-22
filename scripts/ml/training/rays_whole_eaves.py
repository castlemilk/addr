"""New building panel and intact eaves that run along the exact camera boundary."""

from pathlib import Path

import numpy as np
from shapely import Polygon, box

from .. import roof_eave_completion as model
from .. import roof_extent_repairs as repair
from . import extent_whole_eaves as prev
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_whole_eaves import OUT, WORK, verify

PLAN = OUT / "rays-split.json"
DATA = WORK / "rays.json"
LOCK = OUT / "rays-lock.json"


def reserve():
    prev.reserve()
    used = verify()["evaluation"]["indices"] + read(prev.PLAN)["indices"]
    table = read(archive.GROUPS["holdout"].MANIFEST)["cases"]
    idx = sorted(set(range(len(table))) - set(used))
    groups = read(archive.HOLD)["groups"]
    former = groups["train"] + groups["calibration"] + groups["local"]
    for field in range(3):
        seen = {v[field] for v in former}
        if field != 1:
            seen.update(table[i][field] for i in used)
        if seen & {table[i][field] for i in idx}:
            raise ValueError("Split overlap")
    save(
        PLAN,
        dict(n=len(idx), indices=idx, prior=digest(OUT / "extent.json"), base=digest(prev.PLAN)),
    )
    return len(idx)


def touch(y):
    a = np.asarray(y.convex_hull.exterior.coords)
    d = np.diff(a, axis=0)
    u = model.unit(d[np.argmax(repair.length(d))])
    v = np.array([-u[1], u[0]])
    # Align each side in turn and put the nearest one on the support line.
    m = np.stack([u, v])
    x = a @ m.T
    return Polygon(
        np.asarray(
            box(
                x[:, 0].min() - 500, x[:, 1].min(), x[:, 0].max() + 500, x[:, 1].max()
            ).exterior.coords
        )
        @ m
    )


def examples():
    data = old.source("holdout")
    for j, i in enumerate(read(PLAN)["indices"]):
        x = prev.first.clean(data[i])
        r, y = prev.first.route.decode(x, j + 510000, "clip")
        bounds = np.array(r["p"].bounds)
        side = int(abs(bounds - y.bounds).argmax())
        frame = bounds + [-500, -500, 500, 500]
        frame[side] = bounds[side]
        yield dict(r, kind="crop", frame=box(*frame))
        yield dict(r, kind="touch", p=y, frame=touch(y))


def batch(net, rows):
    fields = repair.segment(net, [(r["p"], r["rgb"]) for r in rows])
    for r, f in zip(rows, fields, strict=True):
        p = r["p"]
        frame = r["frame"]
        g = r["g"]
        contour = prev.wider(p, frame, f, g) if r["kind"] != "touch" else p
        rays, actions = model.complete(p, frame, r["rgb"], g, f)
        names = dict(before=p, rays=rays)
        if r["kind"] != "touch":
            names["contour"] = contour
        yield dict(
            code=r["code"],
            photo=r["photo"],
            kind=r["kind"],
            g=g,
            contact=bool(list(model.ends(p, frame, g))),
            actions=actions,
            frame=prev.first.dump(frame),
            shapes={k: prev.first.dump(v) for k, v in names.items()},
        )


def infer(net, items):
    results = []
    group = []
    for i, r in enumerate(items):
        group.append(r)
        if len(group) == 24:
            results.extend(batch(net, group))
            group = []
        if i % 500 == 0:
            print(i)
    if group:
        results.extend(batch(net, group))
    return results


def signature():
    from . import check_whole_eaves as judge

    return {
        str(f): digest(f)
        for f in [
            Path(__file__),
            Path(model.__file__),
            Path(judge.__file__),
            DATA,
            PLAN,
            prev.LOCK,
        ]
    }


def main():
    count = reserve()
    prev.first.route.check("route.json")
    if prev.signature() != read(prev.LOCK)["files"]:
        raise ValueError("Missing context parent")
    net = prev.first.route.load()
    local = infer(net, prev.first.local_inputs())
    survey = infer(net, examples())
    if len(local) != 190 or len(survey) != 2 * count:
        raise ValueError("Missing rows")
    save(DATA, dict(local=local, survey=survey))
    save(LOCK, dict(files=signature()))
    print(digest(LOCK))


if __name__ == "__main__":
    main()
