"""Replay predictions with preserved geometry, then disturb the surviving eave measurements."""

from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from .. import roof_context_draft as context
from .. import roof_extent_repairs as repair
from . import judge_whole_eaves as judge
from . import rays_whole_eaves as trial
from .collect_eave_shadow_join import digest, read, save
from .freeze_whole_eaves import dump, local_inputs, poly
from .reserve_whole_eaves import OUT, SEED, WORK

DATA = WORK / "stress.json"
LOCK = OUT / "stress-lock.json"
REPORT = OUT / "stress.json"


def noisy(p, frame, seed):
    rng = np.random.default_rng(seed)
    a = np.array(p.exterior.coords[:-1])
    b = a + rng.normal(size=a.shape) * 1.5
    # Intersections with the crop stay on its known side, with free motion along it.
    f = np.array(frame.exterior.coords)
    for pt, end in zip(f[:-1], f[1:], strict=True):
        v = end - pt
        t = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        near = abs((a - pt) @ t) < 1e-4
        b[near] -= np.outer((b[near] - a[near]) @ t, t)
    q = Polygon(b, p.interiors)
    return q if q.is_valid and q.area > 0.8 * p.area else None


def guard(row, neighbours=()):
    src = poly(row["shapes"]["before"])
    q = poly(row["shapes"]["rays"])
    draft = context.protect(src, q, neighbours)
    return dict(
        code=row["code"],
        g=row["g"],
        kind=row["kind"],
        reason=draft.reason,
        shapes=dict(before=dump(src), protected=dump(draft.wider)),
    )


def repeat(net, part):
    fields = repair.segment(net, [(p, rgb) for _, p, rgb in part])
    for (r, p, rgb), f in zip(part, fields, strict=True):
        q = context.draft(p, poly(r["frame"]), rgb, r["g"], f)
        yield dict(
            code=r["code"],
            g=r["g"],
            kind="noisy",
            reason=q.reason,
            shapes=dict(before=dump(p), protected=dump(q.wider)),
        )


def lock():
    return dict(
        files={
            str(f): digest(f)
            for f in [
                DATA,
                Path(__file__),
                Path(context.__file__),
                trial.LOCK,
                WORK / "rays-scores.json",
            ]
        }
    )


def main():
    if trial.signature() != read(trial.LOCK)["files"]:
        raise ValueError("Wrong parent")
    data = read(trial.DATA)
    rows = list(local_inputs())
    local = []
    for row, r in zip(rows, data["local"], strict=True):
        neighbours = []
        for other in rows:
            if row is other:
                continue
            delta = np.array(other["origin"]) - row["origin"]
            if abs(delta).max() > max(row["rgb"].shape + other["rgb"].shape):
                continue
            if repair.same_grid(row, other):
                neighbours.append(translate(other["p"], *delta))
        local.append(guard(r, neighbours))
    clean = [guard(r) for r in data["survey"][::2]]
    net = trial.prev.first.route.load()
    jobs = []
    out = []
    skips = []
    for i, r in enumerate(data["survey"][::2]):
        p = noisy(poly(r["shapes"]["before"]), poly(r["frame"]), SEED + i)
        if p is None:
            skips.append(r["code"])
            continue
        path = Path(r["photo"]["path"])
        if digest(path) != r["photo"]["sha256"]:
            raise ValueError("Picture mismatch")
        jobs.append((r, p, np.asarray(Image.open(path).convert("RGB"))))
        if len(jobs) == 24:
            out.extend(repeat(net, jobs))
            jobs = []
    if jobs:
        out.extend(repeat(net, jobs))
    save(DATA, dict(local=local, clean=clean, noisy=out, excluded=skips))
    save(LOCK, lock())
    y = {r["code"]: poly(r["truth"]) for r in read(WORK / "rays-scores.json")["crop"]}
    metrics = {
        k: judge.metrics([judge.score(r, y[r["code"]]) for r in group])
        for k, group in [("clean", clean), ("noisy", out)]
    }
    save(REPORT, dict(lock=digest(LOCK), metrics=metrics, excluded=len(skips)))
    print(metrics)


if __name__ == "__main__":
    main()
