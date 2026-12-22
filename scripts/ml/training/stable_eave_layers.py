"""Recheck local repairs and level stability without changing the fitted models."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import freeze_eave_layers as run
from . import local_eave_routing as archive
from . import predict_eave_layers as engine
from . import score_eave_layers as score
from .reserve_eave_layers import (
    HOLD,
    OUT,
    PRE,
    SETS,
    WORK,
    bank,
    data,
    digest,
    manifest,
    read,
    save,
)

LOCK = OUT / "stable-lock.json"
OUTPUT = OUT / "stable-local.json"
SURVEY = WORK / "stable.json"
REPLAY = ("steps", "returns")
FIRST = "fc7faa060ba6b2a99799cf5dbef63f8bb9d2a213ea58888f3e7fddbf828c2013"


def original(r, frames, extra):
    k = r["code"]
    if k == extra:
        return WORK / "chips" / (k + ".png")
    if r["pad"]:
        return WORK.parent / "eave-routing/extent/chips" / (k + ".png")
    return archive.parts.PREV / frames[k]["frame"]["src"]


def anchored(p, q):
    """Both shapes should share a chain of two unchanged edges, in either winding."""
    a, b = engine.m.ccw(p), engine.m.ccw(q)

    def arcs(x):
        return x[(np.arange(len(x))[:, None] + np.arange(3)) % len(x)]

    return bool(np.any(np.max(abs(arcs(a)[:, None] - arcs(b)[None, :]), axis=(2, 3)) < 1e-4))


def visible_shell(q):
    if not q.interiors:
        return q
    shell = Polygon(q.exterior)
    if shell.is_valid and sum(Polygon(z).area for z in q.interiors) < 1:
        return shell
    return None


def pieces(q, layers):
    if layers.get("status") != "split":
        return q, Polygon()
    upper = Polygon(layers["proposed"]).intersection(q)
    lower = Polygon(layers["cover"]).intersection(q)
    if (
        not upper.is_valid
        or upper.is_empty
        or not lower.is_valid
        or lower.is_empty
        or lower.intersection(upper).area > 1e-5
        or q.symmetric_difference(lower.union(upper)).area > 1e-5
    ):
        raise ValueError("Area changed during split")
    return upper, lower


def stable(q, rgb, g, old, heads):
    """Only sample adjacent pixel positions. The emitted geometry stays in its original frame."""
    layer = deepcopy(old)
    shell = visible_shell(q)
    if shell is None:
        return {}
    if q.interiors:
        if engine.check_frame(shell, rgb, g)["state"] != "local":
            return {}
        layer = engine.divide(shell, rgb, g, heads)
        layer["subpixel"] = True
    if layer.get("status") == "split":
        cases = []
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            alt = engine.divide(translate(shell, dx, dy), rgb, g, heads)
            same = (
                "cover" in alt
                and Polygon(layer["cover"])
                .symmetric_difference(translate(Polygon(alt["cover"]), -dx, -dy))
                .area
                < 1e-4
            )
            cases.append(
                dict(
                    score=alt.get("score", 0), agreed=bool(same and alt.get("status") == "split")
                )
            )
        layer["checks"] = cases
        if not all(a["agreed"] for a in cases):
            layer["status"] = "review"
        pieces(q, layer)
    return layer


def guarded(row, rgb, heads, protect=False):
    r = deepcopy(row)
    if r["decision"] == "protected" or protect:
        return r
    p, q = score.outlines(r)
    levels = r.get("layers", {})
    if r["decision"] == "restored corner" and not anchored(p, q):
        r["withheld"] = r.pop("full")
        r["decision"] = "check other edges"
        q = p
        levels = engine.divide(q, rgb, r["g"], heads)
    r["layers"] = stable(q, rgb, r["g"], levels, heads)
    return r


def local(heads):
    frames = read(archive.parts.PREV / "predictions.json")["rows"]
    wide = read(OUT / "wide.json")["id"]
    for r in read(run.LOCAL):
        path = original(r, frames, wide)
        if digest(path) != r["sha"]:
            raise ValueError("Pixel source changed")
        im = cv2.imread(str(path))[:, :, ::-1].copy()
        yield guarded(r, im, heads)


def roster():
    full = read(PRE / "splits.json")
    return dict(steps=full["confirmation"], returns=full["unseen"])


def verify_sets():
    groups = {**read(HOLD)["groups"], **roster()}
    for column in range(3):
        used = set()
        for batch in groups.values():
            values = {r[column] for r in batch if r[column] is not None}
            if used.intersection(values):
                raise ValueError("Repeated building, tile or image")
            used.update(values)


def inputs(key):
    if key in SETS:
        return data(key)
    rows = bank.roster(dict(steps="confirmation", returns="unseen")[key])
    if manifest(rows) != roster()[key]:
        raise ValueError("Unexpected sample")
    return [v for _, v in rows]


def init():
    global heads
    cv2.setNumThreads(1)
    heads = engine.weights()


def one(job):
    r, earlier = job
    g = r["metresPerPixel"]
    if earlier is None:
        p = Polygon(r["eave"]["ring"], r["eave"].get("holes", []))
        rgb = np.asarray(bank.image(r))
        frame = engine.check_frame(p, rgb, g)
        layer = engine.divide(p, rgb, g, heads) if frame["state"] == "local" else {}
        earlier = dict(
            code=r["id"],
            before=engine.coords(p),
            holes=[list(v.coords) for v in p.interiors],
            g=g,
            sha=r["image"]["sha256"],
            layers=layer,
            decision="partition only",
            frame=frame,
            overlap=0,
        )
    elif r["id"] != earlier["code"] or r["image"]["sha256"] != earlier["sha"]:
        raise ValueError("Wrong survey image")
    elif not earlier["holes"] and earlier.get("layers", {}).get("status") != "split":
        return earlier, earlier
    else:
        rgb = np.asarray(bank.image(r))
    source = Polygon(earlier["before"], earlier["holes"])
    if not source.is_valid or source.is_empty:
        if earlier.get("full") or earlier.get("layers"):
            raise ValueError("Action on invalid source")
        return earlier, earlier
    return earlier, guarded(earlier, rgb, heads)


def signature():
    if digest(run.LOCK) != FIRST:
        raise ValueError("Changed first trial")
    score.verify()
    return {
        str(p.resolve().relative_to(Path.cwd())): digest(p)
        for p in [
            run.LOCK,
            Path(__file__),
            Path(__file__).with_name("judge_eave_layers.py"),
            PRE / "splits.json",
            OUTPUT,
            SURVEY,
            score.REPORT,
        ]
    }


def main():
    init()
    verify_sets()
    score.verify()
    save(OUTPUT, list(local(heads)))
    prior = read(run.SURVEY)
    tables = {}
    with ProcessPoolExecutor(3, initializer=init) as pool:
        for key in (*SETS, *REPLAY):
            xs = inputs(key)
            orig = prior[key] if key in prior else [None] * len(xs)
            jobs = [(x["input"], s) for x, s in zip(xs, orig, strict=True)]
            tables[key] = list(pool.map(one, jobs, chunksize=8))
            print(key, len(jobs), flush=True)
    save(SURVEY, tables)
    save(LOCK, signature())
    print("Locked", digest(LOCK))


if __name__ == "__main__":
    main()
