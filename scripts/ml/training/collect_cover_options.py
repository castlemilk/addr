"""Build the old shortlist and independent wall choices without access to the answers."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely import Polygon, from_wkt

from .. import roof_attachment_consensus as earlier
from .. import roof_cover_roles as model
from . import fit_cover_roles as fit
from . import freeze_extension_check as old
from . import photo_cover_types as photo
from . import prepare_cover_roles as data
from .reserve_contact_check import digest, prev, read, write
from .reserve_cover_roofs import CACHE, NAME, OUT, jobs
from .wall_validation import current


def bundle():
    a = read(OUT / "appearance.json")
    if a["versions"] != photo.material() or a["model"] != digest(OUT / "appearance.npz"):
        raise ValueError("Wrong type classifier")
    return fit.weights(), dict(np.load(OUT / "appearance.npz"))


def base(g):
    if g == "validation":
        return [q for _, q, _ in current(g)]
    if g == NAME:
        with patch.object(old, "NAME", g):
            return old.base(g)
    return old.base(g)


def frames(g):
    tasks = jobs(g)
    if g == "validation":
        for job in tasks:
            t = job[1]
            items, near, _ = prev.inputs(t, job[2])
            yield job, items, near
    else:
        for job, (t, items, near, _) in zip(
            tasks, old.prior.inputs(old.prior.DEST / g), strict=True
        ):
            if job[1] != t:
                raise ValueError(t)
            yield job, items, near


def stamp(g):
    return [
        digest(Path(f))
        for f in (
            __file__,
            model.__file__,
            OUT / "fit.json",
            OUT / "appearance.json",
            old.OUT / "locked.json",
        )
    ] + [digest(data.path(j)) for j in jobs(g)]


def collect(g):
    src = base(g)
    before = read(old.OUT / (g + "-drawings.json")) if g in old.SETS else None
    w = bundle()
    params = old.cal.models()
    policy = read(old.first.OUT / "policy.json")["selected"]["policy"]
    records = []
    count = 0
    for job, items, near in frames(g):
        x, ij = data.load(job)
        v = model.score(x, w)
        cells = old.cal.cases(job, params)
        for i, (a, (b, args)) in enumerate(zip(items, cells, strict=True)):
            k = len(records)
            uid = a["uid"]
            if b["uid"] != uid:
                raise ValueError("Wrong image")
            p = from_wkt(a["p"])
            previous = src[k] or {}
            plans = old.cal.predict(p, near[uid], previous, b, args)
            _, baseline, why = earlier.variants(plans, policy)
            if before is not None:
                expected = before.get(str(k), {}).get("proposed")
                if bool(expected) != bool(baseline) or (
                    baseline
                    and not Polygon(expected["outline"]).equals(Polygon(baseline["outline"]))
                ):
                    raise ValueError("Baseline drift")
            ids = np.flatnonzero(ij[:, 0] == i)
            offers = model.evidence(
                p, b["bank"], 0.125, near[uid], previous, ij[ids, 1], x[ids], v[ids]
            )
            if baseline:
                baseline = dict(baseline, edge=b["bank"][baseline["index"]]["edge"])
            count += len(offers)
            records.append(
                dict(
                    index=k,
                    uid=uid,
                    tile=job[1],
                    p=a["p"],
                    sha=a["sha"],
                    baseline=baseline,
                    auto=previous.get("pick"),
                    why=why,
                    action=previous.get("action"),
                    offers=offers,
                )
            )
    if len(records) != len(src):
        raise ValueError("Incomplete run")
    print(g, len(records), count, sum(bool(r["baseline"]) for r in records), flush=True)
    write(CACHE / (g + "-options.json"), dict(stamp=stamp(g), rows=records))


def load(g):
    o = read(CACHE / (g + "-options.json"))
    if o["stamp"] != stamp(g):
        raise ValueError("Stale candidates")
    return o["rows"]


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(collect, sys.argv[1:]))
