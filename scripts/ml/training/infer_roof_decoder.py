"""Predict both roof extents. Soft straight runs can add and remove vertices from the locator."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely import box
from shapely.affinity import translate
from shapely.geometry import shape

from .. import roof_connected_eaves as coords
from .. import roof_straight_runs as lines
from . import train_roof_decoder as fit
from .judge_whole_eaves import measure
from .run_corner_anchors import PRED as PARENT
from .run_corner_anchors import io
from .train_roof_decoder import OUT, WORK, digest, m, read

LOCK = OUT / "predictions-lock.json"
PRED = WORK / "decisions.json"
NAMES = ["pixels", "pyramid"]


def save(f, d):
    with f.open("x") as out:
        json.dump(d, out, sort_keys=True, allow_nan=False, separators=(",", ":"))


def development(role):
    for j, (k, r, s) in enumerate(fit.training(role)):
        y = shape(r["full"])
        with Image.open(s["photo"]) as im:
            rgb = np.array(im.convert("RGB"))
        g = s["g"]
        for name, p in [
            ("intact", y),
            ("box", y.minimum_rotated_rectangle),
            ("hull", y.convex_hull),
            ("offset", translate(y, (0.63 if j % 2 else -0.64) / g, 0.42 / g)),
        ]:
            yield k, name, rgb, p, g, r["sha"], y


def local():
    for s in read(PARENT):
        if s["kind"] != "local":
            continue
        src = s["photo"]
        if digest(src["path"]) != src["sha256"]:
            raise ValueError("Changed image")
        with Image.open(src["path"]) as im:
            rgb = np.array(im.convert("RGB"))
        yield s["code"], "local", rgb, io.poly(s["shapes"]["before"]), s["g"], src["sha256"], None


def polygon(field, rgb, p, g):
    h, w = rgb.shape[:2]
    matrix, _ = coords.scene(p, rgb, g)
    if matrix is None:
        return p, p, 0.0
    unit, r, inv = lines.bounds(p, g, matrix)
    # Network and original imagery have the same pixel centres after the inverse resize.
    resize = np.array(
        [
            [w / m.SIZE, 0, 0.5 * w / m.SIZE - 0.5],
            [0, h / m.SIZE, 0.5 * h / m.SIZE - 0.5],
            [0, 0, 1.0],
        ]
    )
    fg, upper, extra, edge, convex, step = [
        cv2.warpAffine(a, matrix @ resize, (144, 144)) for a in field
    ]
    pri = lines.fit.smooth(lines.mask(r, (144, 144)))
    grad = lines.fit.gradients(coords.photo(rgb, matrix))
    cues = edge + 0.6 * np.maximum(step, convex)
    full = lines.straight(
        0.76 * fg + 0.1 * np.maximum(upper, extra) + 0.14 * pri, cues, grad, unit, 32
    )
    primary = lines.straight(0.90 * upper + 0.10 * pri, cues, grad, unit, 32)

    def decode(q):
        if not lines.fit.ok(r, q) or p.interiors:
            return p
        v = coords.warp(q, inv)
        return v if box(0, 0, w - 1, h - 1).covers(v) else p

    complete = decode(full)
    if complete.equals(p):
        return p, decode(primary), 0.0
    proposal = lines.mask(full, fg.shape).astype(bool)
    parent = lines.mask(r, fg.shape).astype(bool)
    diff = proposal ^ parent
    if not diff.any():
        return p, decode(primary), 0.0
    agreement = np.where(proposal, fg, 1 - fg)
    edge_score = cv2.morphologyEx(
        proposal.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")
    )
    support = float(cues[edge_score > 0].mean())
    quality = (
        0.67 * float(agreement[diff].mean())
        + 0.18 * float(np.quantile(agreement[diff], 0.15))
        + 0.15 * support
    )
    return complete, decode(primary), float(quality)


class Engine:
    def __init__(self):
        self.stats = fit.load_stats()
        self.nets = {k: fit.load(k) for k in NAMES}

    @torch.inference_mode()
    def draw(self, rgb, p, g, key):
        x, feat = fit.inputs(rgb, key, self.stats)
        h, w = rgb.shape[:2]
        hint = m.spatial(m.fill(p, w, h))

        def pack(a):
            z = torch.tensor(a)
            return torch.stack([torch.rot90(z, k, (-2, -1)) for k in range(4)])

        inputs = [pack(a) for a in (x, hint, feat)]
        result = {}
        for k, net in self.nets.items():
            raw = net(*inputs).sigmoid()
            heads = (
                torch.stack([torch.rot90(arm, -i, (-2, -1)) for i, arm in enumerate(raw)])
                .mean(0)
                .numpy()
            )
            result[k] = polygon(heads, rgb, p, g)
        return result


def calibrate(net):
    scores = {k: [] for k in NAMES}
    for _, kind, rgb, p, g, key, y in development("calibration"):
        proposals = net.draw(rgb, p, g, key)
        for name, (q, _, v) in proposals.items():
            scores[name].append(
                dict(kind=kind, v=v, base=measure(p, p, y, g), candidate=measure(p, q, y, g))
            )
    policy = {}
    for name, rows in scores.items():
        grid = []
        for threshold in np.arange(0.45, 1.06, 0.025):
            chosen = [s for s in rows if s["v"] >= threshold]
            results = [s["candidate"] if s["v"] >= threshold else s["base"] for s in rows]
            grid.append(
                dict(
                    cut=float(threshold),
                    changes=len(chosen),
                    intact=sum(s["kind"] == "intact" for s in chosen),
                    bad=sum(
                        s["candidate"]["falseAdd"] or s["candidate"]["falseCut"] for s in chosen
                    ),
                    lost=sum(s["base"]["maxM"] <= 0.35 < s["candidate"]["maxM"] for s in chosen),
                    missed=sum(r["maxM"] > 0.35 for r in results),
                    iou=float(np.mean([r["iou"] for r in results])),
                )
            )
        choices = [s for s in grid if not (s["intact"] + s["bad"] + s["lost"])]
        policy[name] = dict(
            sweep=grid,
            selected=min(choices, key=lambda z: (z["missed"], -z["iou"], -z["cut"])),
            rows=rows,
        )
    return policy


def predict(net, policy):
    from itertools import chain

    out = []
    for k, kind, rgb, p, g, key, _ in chain(local(), development("check")):
        choices = net.draw(rgb, p, g, key)
        drawings = dict(before=io.dump(p))
        scores = {}
        for name, (q, primary, v) in choices.items():
            scores[name] = v
            drawings[name] = io.dump(q)
            drawings[name + "_main"] = io.dump(primary)
            drawings[name + "_auto"] = io.dump(q if v >= policy[name]["selected"]["cut"] else p)
        out.append(dict(code=k, source=key, g=g, kind=kind, drawings=drawings, scores=scores))
    return out


def files():
    for record in (fit.FIT, OUT / "capture.json"):
        for path, h in read(record)["files"].items():
            if digest(path) != h:
                raise ValueError(path)
    names = [
        Path(__file__),
        Path(m.__file__),
        Path(lines.__file__),
        Path(coords.__file__),
        Path(lines.fit.__file__),
        fit.FIT,
        OUT / "capture.json",
        PARENT,
        Path(__file__).with_name("score_roof_decoder.py"),
    ]
    return {str(p): digest(p) for p in names}


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    base = files()
    net = Engine()
    policy = calibrate(net)
    print([v["selected"] for v in policy.values()])
    data = predict(net, policy)
    if base != files():
        raise ValueError("Source drift")
    if not LOCK.exists():
        save(PRED, data)
        save(LOCK, dict(files=base, policy=policy, outputs=digest(PRED)))
    if (
        read(LOCK)["files"] != base
        or read(LOCK)["outputs"] != digest(PRED)
        or read(PRED) != json.loads(json.dumps(data))
        or read(LOCK)["policy"] != policy
    ):
        raise ValueError("Prediction variation")
    print(len(data), "sealed and verified")


if __name__ == "__main__":
    main()
