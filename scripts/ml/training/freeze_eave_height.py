"""Regenerate the local trial and a paired strip challenge without using target answers."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from . import contour_eave_height as shape
from . import layers_eave_height as batch
from .reserve_eave_height import (
    GROUPS,
    OLD,
    OUT,
    PRIOR,
    WORK,
    bank,
    digest,
    maps,
    prior,
    read,
    save,
)

LOCAL = OUT / "outlines.json"
CASES = WORK / "strips.json"
LOCK = OUT / "outlines-lock.json"
rank = batch.model


def inspect_one(r, p, im, near, guide):
    g = r["g"]
    skip = r["frame"]["state"] != "local" or r["decision"] == "protected"
    kwargs = dict(guide=guide, evidence=r.get("evidence"), protected=skip)
    result = shape.propose(p, im, g, near, rank.heads, **kwargs)
    q = Polygon(result["full"]) if "full" in result else p
    if "full" in result:
        change = q.difference(p)
        if change.area < 1e-6 or p.difference(q).area * g * g > 0.01:
            raise ValueError("Bad proposal")
        blocker = change.representative_point().buffer(0.10 / g)
        second = shape.propose(p, im, g, near + [blocker], rank.heads, **kwargs)
        if "full" in second or second["route"] != "blocked":
            raise ValueError("Missed conflicting building")
        result["blocker"] = second["reason"]
    vote = rank.choose(q, im, g, r.get("layers", {}), not skip)
    if vote.get("route") == "split":
        prior.pieces(q, {**vote, "status": "split"})
    return dict(
        code=r["code"],
        sha=r["sha"],
        g=g,
        pad=r["pad"],
        before=prior.engine.coords(p),
        holes=r["holes"],
        frame=r["frame"]["state"],
        levels=vote,
        **result,
    )


def local():
    rank.init()
    _, guides = prior.run.supervisor.identity()
    frames = read(prior.archive.parts.PREV / "predictions.json")["rows"]
    wide = read(OLD / "wide.json")["id"]
    starts = {v["code"]: v for v in read(PRIOR / "predictions.json")["local"]}
    initial = {r["code"]: r for r in read(prior.OUTPUT)}
    for k, _, _, g, near, _, pad, _ in prior.run.base.local_inputs():
        r = initial[k]
        if g != r["g"]:
            raise ValueError("Different scale")
        path = prior.original(r, frames, wide)
        if digest(path) != r["sha"]:
            raise ValueError("Different source")
        rgb = np.asarray(Image.open(path).convert("RGB"))
        delta = r["pad"] - pad
        if delta:
            near = [translate(v, delta, delta) for v in near]
        a = guides[k]
        offset = np.asarray(starts[k]["origin"]) + r["pad"]
        guide = translate(Polygon(a["ring"], a["holes"]), *offset) if a else None
        _, p = prior.score.outlines(r)
        yield inspect_one(r, p, rgb, near, guide)


def candidates(r):
    p = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    if not p.is_valid or p.is_empty or p.interiors:
        return
    g = r["metresPerPixel"]
    xy = shape.ccw(p.simplify(0.07 / g))
    if len(xy) != 4:
        return
    seed = int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16)
    j = int(np.argmin(shape.photo.mag(np.roll(xy, -1, axis=0) - xy)))
    xy = np.roll(xy, -((j + 2 * (seed % 2) - 1) % 4), axis=0)
    edge = xy[2] - xy[1]
    width = shape.photo.mag(edge) * g
    v = shape.photo.unit(edge)[::-1] * [1, -1]
    arms = xy[[1, 2]] - xy[[0, 3]]
    length = float(np.min(arms @ v) * g)
    if not 2.2 < width < 9 or length < 2.1 * width or min(shape.photo.unit(arms) @ v) < 0.985:
        return
    amount = min(length * 0.55, np.random.default_rng(seed).uniform(0.35, 2.0) * width, 12.0)
    for variant, shift in [("clean", 0.0), ("short", amount)]:
        z = xy.copy()
        z[1:3] -= v * shift / g
        if not Polygon(z).is_valid:
            continue
        yield variant, z, v, width


def strip(job):
    r, context = job
    tests = list(candidates(r))
    if len(tests) != 2:
        return []
    im = np.asarray(bank.image(r))
    g = r["metresPerPixel"]
    near = maps.shapes(context)
    out = []
    for kind, z, v, width in tests:
        patch = z.copy()
        patch[[0, 3]] = z[[1, 2]] - v * 0.5 * width / g
        p = Polygon(z)
        res = shape.propose(
            p, im, g, near, rank.heads, evidence=dict(path="turn", patch=patch, outline=z)
        )
        blind = z.copy()
        blind[1:3] += v * width / g
        b, _ = shape.edges.contact(p, Polygon(blind), g, near)
        out.append(
            dict(
                code=r["id"],
                kind=kind,
                sha=r["image"]["sha256"],
                g=g,
                before=z.tolist(),
                holes=[],
                naive=prior.engine.coords(b) if b is not None else z.tolist(),
                **res,
            )
        )
    return out


def signature():
    if batch.signature() != read(batch.LOCK):
        raise ValueError("Mismatched level model")
    files = [
        Path(__file__),
        Path(shape.__file__),
        Path(shape.edges.__file__),
        Path(__file__).with_name("score_eave_height.py"),
        Path(prior.score.__file__),
        batch.LOCK,
        prior.OUTPUT,
        LOCAL,
        CASES,
    ]
    return {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files}


def main():
    local_rows = list(local())
    if len(local_rows) != 190:
        raise ValueError("Incomplete local set")
    save(LOCAL, local_rows)
    print("Local predictions", len(local_rows), flush=True)
    groups = {}
    with ProcessPoolExecutor(3, initializer=rank.init) as pool:
        for name, source in GROUPS.items():
            context = read(source.CONTEXT)
            jobs = ((x, context[x["id"]]) for x in batch.sources(name))
            groups[name] = [row for both in pool.map(strip, jobs, chunksize=10) for row in both]
            print(name, len(groups[name]), flush=True)
    save(CASES, groups)
    save(LOCK, signature())
    print(digest(LOCK))


if __name__ == "__main__":
    main()
