"""Seal straight eave and anchored alternatives before looking at their scores."""

from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon

from .. import roof_corner_anchors as model
from .. import roof_eave_graph as graph
from ..roof_extent_repairs import capture
from ..roof_straight_runs import count, regular
from . import calibrate_corner_anchors as calib
from . import freeze_whole_eaves as io
from . import train_corner_anchors as fit
from .sam_corner_anchors import CACHE
from .train_corner_anchors import FIT, MODEL, OUT, PRIOR, WORK, digest, read, save

CAL = calib.CAL
PRED = WORK / "predictions.json"
LOCK = OUT / "lock.json"


def project(p, draft, g, data, clf):
    """Keep a visible bay open. A single projecting shoulder cannot replace its entire return."""
    if (
        draft.equals(p)
        or p.interiors
        or count(draft) >= count(p)
        or regular(p) >= 0.95
        or regular(draft) < 0.999
    ):
        return draft, []
    _, events = graph.constrained(p, draft, data, g, clf, 1)
    if not events:
        return draft, []
    a, t, n, span = model.spans(draft)
    old = np.asarray(p.exterior.coords)[:-1]
    moved = a.copy()
    used = []
    for e in events:
        i = e["i"]
        j = (i + 1) % len(a)
        d = e["distance"]
        if not e["both"]:
            step = span[i - 1 if t[i - 1] @ n[i] < 0 else j] * g
            pos = (old - a[i]) @ t[i] / span[i]
            gap = (old - a[i]) @ n[i] * g
            if d > 0.60 * step or not ((pos > 0.20) & (pos < 0.8) & (abs(gap - d) < 0.21)).any():
                continue
        z = moved.copy()
        z[[i, j]] += n[i] * d / g
        q = Polygon(z)
        if (
            q.is_valid
            and q.area > draft.area
            and np.all(np.sum((np.roll(z, -1, 0) - z) * t, axis=1) * g > 0.23)
        ):
            moved = z
            used.append(e)
    return (Polygon(moved), used) if used else (draft, [])


def plan(p, g, image, raw, models, cuts, draft=None, frame=None):
    """Make candidate and final choices solely from the locator, pixels and frozen features."""
    data = model.evidence(image, p, raw)
    if draft is None:
        draft = p
    offers = {}
    info = {}
    shapes = dict(before=p)
    x = model.features(data, p, g)
    for k, (name, clf) in enumerate(zip(("colour", "fused"), models, strict=True)):
        predictions = model.likelihood(clf, x[k])
        choices = graph.moves(p, g, predictions)
        score, q, action = choices[0] if choices else (0.0, p, None)
        offers[name] = (score, q, action)
        shapes[name] = q if score >= cuts[k] else p
        info[name] = dict(
            strength=score,
            action=action,
            count=len(choices),
            runner=choices[1][0] if len(choices) > 1 else 0.0,
        )
    value, offer, b = offers["fused"]
    shapes["option"] = offer
    status = "keep"
    selected = p
    # Require a consistent change on the same run. Borderlines stay proposals.
    c, _, a = offers["colour"]
    if b and value >= cuts[1]:
        if raw is None or data.match < 0.42:
            status = "uncertain instance"
        elif (
            frame is not None
            and p.boundary.intersection(frame.boundary.buffer(0.5)).length * g > 1.0
        ):
            status = "incomplete capture"
        elif (
            not a or a["index"] != b["index"] or abs(a["move"] - b["move"]) > 0.27 or c < cuts[0]
        ):
            status = "disagreement"
        else:
            selected, status = offer, "two cues"
    shapes["after"] = selected
    shapes["free"] = draft
    anchored, pins = project(p, draft, g, data, models[1])
    shapes["anchored"] = anchored
    # No wholesale redraw may bypass the endpoint check. Movements on irregular roofs are separate.
    shapes["review"] = anchored if pins else selected
    return shapes, dict(status=status, mask=data.match, pins=pins, arms=info)


def parameters():
    stats = read(CAL)
    for f, h in stats["files"].items():
        if digest(f) != h:
            raise ValueError(f)
    return calib.load(), [r["selected"]["cut"] for r in stats["arms"]]


def signature():
    files = [
        Path(__file__),
        Path(__file__).with_name("judge_corner_anchors.py"),
        Path(graph.__file__),
        Path(model.__file__),
        MODEL,
        FIT,
        CAL,
        io.REG,
        PRIOR / "retained.json",
        PRIOR / "outputs.json",
        PRIOR / "results.json",
        Path(__file__).with_name("judge_whole_eaves.py"),
        Path(__file__).with_name("score_eave_routing.py"),
        Path(__file__).with_name("protect_eave_realign.py"),
    ]
    for p in [WORK / "onnx", CACHE]:
        files.extend(sorted(p.glob("*.npz")))
    if len(list(CACHE.glob("*.npz"))) != 213 or len(list((WORK / "onnx").glob("*.npz"))) != 12:
        raise ValueError("Incomplete capture")
    return {str(p): digest(p) for p in files}


def record(rows, k, kind, p, g, photo, image, raw, models, cuts, draft=None, frame=None):
    shapes, audit = plan(p, g, image, raw, models, cuts, draft, frame)
    if not all(
        a.is_valid and not a.is_empty and a.geom_type == "Polygon" for a in shapes.values()
    ):
        raise ValueError(k)
    rows.append(
        dict(
            code=k,
            kind=kind,
            photo=photo,
            g=g,
            audit=audit,
            shapes={key: io.dump(z) for key, z in shapes.items()},
        )
    )


def predict():
    cv2.setNumThreads(1)
    models, cuts = parameters()
    registry = read(io.REG)
    variants = [x for x in read(PRIOR / "outputs.json") if x["group"] == "local"]
    rows = []
    for v, r in zip(variants, read(PRIOR / "retained.json"), strict=True):
        k = r["code"]
        if k != v["code"] or r["g"] != v["g"]:
            raise ValueError("Unpaired")
        p = io.poly(r["shapes"]["after"])
        draft = io.poly(v["shapes"]["full"])
        image, raw = fit.load(v["photo"]["path"], v["photo"]["sha256"])
        record(
            rows,
            k,
            "local",
            p,
            r["g"],
            v["photo"],
            image,
            raw,
            models,
            cuts,
            draft,
            capture(registry[k]),
        )
    if len(rows) != 190:
        raise ValueError("Missing rows")
    for j, (k, mark, g, rgb, raw) in enumerate(fit.cases("check")):
        for kind, locator in fit.faults(mark, g, fit.SEED + j + 100):
            record(rows, k, kind, locator, g, {}, rgb, raw, models, cuts)
    return rows


def freeze():
    fit.verify()
    baseline = signature()
    rows = predict()
    if baseline != signature():
        raise ValueError("Inputs changed")
    save(PRED, rows)
    save(LOCK, dict(output=digest(PRED), n=len(rows), files=baseline))
    print("sealed", len(rows))


if __name__ == "__main__":
    freeze()
