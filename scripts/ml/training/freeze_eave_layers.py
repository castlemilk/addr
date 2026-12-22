"""Freeze full footprint and roof-level predictions before any reference scoring."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import confirm_eave_ownership as supervisor
from . import countercheck_stepped_eaves as counter
from . import freeze_stepped_eaves as base
from . import predict_eave_layers as engine
from .reserve_eave_layers import (
    HOLD,
    OUT,
    PEERS,
    PRE,
    PREV,
    PRIOR,
    SETS,
    WORK,
    bank,
    data,
    digest,
    maps,
    read,
    save,
)

LOCK = OUT / "forecast-lock.json"
LOCAL = OUT / "local.json"
SURVEY = WORK / "forecast.json"


def init():
    global heads
    base.init()
    heads = engine.weights()


def record(k, p, rgb, g, near, pad, sha, **kw):
    z = engine.predict(p, rgb, g, near, heads, **kw)
    return dict(
        code=k,
        g=g,
        sha=sha,
        pad=pad,
        before=engine.coords(p),
        holes=[list(a.coords) for a in p.interiors],
        peers=len(near),
        **z,
    )


def locals_only():
    _, guides = supervisor.identity()
    fixed = {r["code"]: r for r in read(PREV / "isolated-local.json")}
    starts = {r["code"]: r for r in read(PRIOR / "predictions.json")["local"]}
    first = {r["code"]: r for r in read(PRE / "predictions.json")["local"]}
    second = {r["code"]: r for r in read(PRE / "second.json")}
    wide = read(OUT / "wide.json")
    for k, p, rgb, g, near, protect, pad, sha in base.local_inputs():
        r = first[k]
        prior = fixed[k]
        if (
            prior["sha"] != sha
            or r["image"] != sha
            or prior["pad"] != pad
            or not translate(p, -pad, -pad).equals_exact(
                Polygon(prior["before"], prior["holes"]), 1e-6
            )
        ):
            raise ValueError("Mismatched parent")
        if prior["actions"].get("trial"):
            p = Polygon(np.array(prior["actions"]["trial"]) + pad)
            protect = True
        if wide["id"] == k:
            file = WORK / "chips" / (k + ".png")
            sha = digest(file)
            view = cv2.imread(str(file))[:, :, ::-1].copy()
            ext = (len(view) - len(rgb)) // 2
            if (
                ext <= 0
                or sha != wide["chipSha256"]
                or not np.array_equal(view[ext:-ext, ext:-ext], rgb)
            ):
                raise ValueError("New context changed the original aerial")
            pad += ext
            p = translate(p, ext, ext)
            near = [translate(v, ext, ext) for v in near]
            rgb = view
        a = guides[k]
        original = (
            translate(Polygon(a["ring"], a["holes"]), *(np.array(starts[k]["origin"]) + pad))
            if a
            else None
        )
        proposal = None
        if r["selected"]:
            patch = np.asarray(r["selected"]["patch"]) + pad
            clipped = bool(
                (patch >= np.array(rgb.shape[1::-1]) - pad).any() or (patch < pad).any()
            )
            proposal = dict(
                kind=r["reason"],
                q=np.asarray(r["actions"]["trial"]) + pad,
                patch=patch,
                checks=second[k]["checks"],
                clipped=clipped,
            )
        yield record(
            k, p, rgb, g, near, pad, sha, protected=protect, guide=original, proposal=proposal
        )


def external(job):
    r, context = job
    p = Polygon(r["eave"]["ring"], r["eave"].get("holes", []))
    rgb = np.asarray(bank.image(r))
    g = r["metresPerPixel"]
    near = maps.shapes(context)
    proposal = None
    if not p.is_empty and p.is_valid:
        reason, active, _ = base.model.recover(p, rgb, g, near, base.heads, base.ranker, False)
        vote = active.get("trial")
        if vote:
            proposal = dict(
                kind=reason,
                q=engine.coords(vote["ring"]),
                patch=vote["rect"],
                checks=counter.compare(p, rgb, g, [vote["rect"]], base.heads)[0],
                clipped=False,
            )
    return record(r["id"], p, rgb, g, near, 0, r["image"]["sha256"], proposal=proposal)


def signature():
    split = read(HOLD)
    for f, field in [
        (PEERS, "context"),
        (OUT / "packet.json", "packet"),
        (OUT / "wide.json", "wide"),
    ]:
        if digest(f) != split[field]:
            raise ValueError("Unbound inputs")
    src = [
        Path(__file__),
        Path(__file__).with_name("score_eave_layers.py"),
        Path(__file__).with_name("score_eave_routing.py"),
        Path(__file__).with_name("reserve_eave_layers.py"),
        *[
            Path(v.__file__)
            for v in [
                base,
                supervisor,
                counter,
                engine,
                engine.alignment,
                engine.m,
                engine.fit,
                maps,
            ]
        ],
        Path(engine.contact.__code__.co_filename),
        Path(engine.logits.__code__.co_filename),
        PRE / "predictions.json",
        PRE / "second.json",
        PRIOR / "predictions.json",
        PREV / "isolated-local.json",
        PREV / "isolated-report.json",
        HOLD,
        OUT / "weights.json",
        LOCAL,
        SURVEY,
    ]
    return {str(v.resolve().relative_to(Path.cwd())): digest(v) for v in src}


def main():
    init()
    local = list(locals_only())
    save(LOCAL, local)
    print("Local locked", len(local), flush=True)
    context = read(PEERS)
    results = {}
    with ProcessPoolExecutor(5, initializer=init) as pool:
        for part in SETS:
            jobs = [(r["input"], context[r["input"]["id"]]) for r in data(part)]
            results[part] = list(pool.map(external, jobs, chunksize=6))
            print(part, len(results[part]), flush=True)
    save(SURVEY, results)
    save(LOCK, signature())
    print("Locked", digest(LOCK))


if __name__ == "__main__":
    main()
