"""Test the vector head on intact roofs and translations, then lock it before review."""

import json
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import torch

from . import infer_roof_decoder as base
from . import side_roof_decoder as s
from .infer_roof_decoder import digest, io, measure, read, save

OUT = s.OUT
PRED = s.DIR / "predictions.json"
LOCK = OUT / "predictions-lock.json"


def displacement(logits, g, p):
    # Normal displacement in metres, positive outward. No evidence can be inferred at a search boundary.
    c = logits.shape[-1] // 2
    r = s.RADIUS
    bins = np.arange(-r, r + 1)
    z = logits[:, c - r : c + r + 1]
    weights = np.exp(z - z.max(1, keepdims=True))
    peak = bins[np.argmax(weights, axis=1)]
    keep = np.abs(bins[None] - peak[:, None]) <= 3
    mass = np.sum(keep * weights, axis=1)
    distance = np.sum(keep * weights * bins[None], axis=1) / mass * 0.1
    quality = mass / weights.sum(1)
    eligible = (np.abs(peak) < r - 1) & (np.abs(distance) > 0.14) & (s.edges.spans(p)[3] * g >= 1.0)
    return np.where(eligible, distance, 0), quality


class Engine:
    def __init__(self):
        self.stats = s.fit.load_stats()
        self.nets = {k: s.load(k) for k in s.ARMS}

    @torch.inference_mode()
    def propose(self, p, rgb, g, key):
        _, latent = s.fit.inputs(rgb, key, self.stats)
        x = torch.tensor(s.ribbons(rgb, latent, p, g))
        return {k: displacement(net(x).numpy(), g, p) for k, net in self.nets.items()}


def apply(p, size, g, pair, minimum):
    d, q = pair
    return s.intersect(p, g, np.where(q >= minimum, d, 0.0), size)


def calibration(engine):
    # Choose from calibration only. Never disturb intact prompts, even if the area change is small.
    batch = []
    for _, kind, rgb, p, g, key, y in base.development("calibration"):
        batch.append((kind, p, y, g, (rgb.shape[1], rgb.shape[0]), engine.propose(p, rgb, g, key)))
    rules = {}
    for name in s.ARMS:
        sweep = []
        for floor in [j / 20 for j in range(21)] + [1.01]:
            m = [
                (k, measure(p, apply(p, size, g, d[name], floor), y, g))
                for k, p, y, g, size, d in batch
            ]
            sweep.append(
                dict(
                    floor=floor,
                    bad=sum(v["falseAdd"] or v["falseCut"] for _, v in m),
                    intact=sum(v["changed"] and k == "intact" for k, v in m),
                    moved=sum(v["changed"] for k, v in m),
                    missed=sum(v["maxM"] > 0.35 for _, v in m),
                    iou=float(np.mean([v["iou"] for _, v in m])),
                )
            )
        admissible = [v for v in sweep if not (v["bad"] or v["intact"])]
        chosen = min(admissible, key=lambda v: (v["missed"], -v["iou"], -v["floor"]))
        rules[name] = dict(chosen=chosen, grid=sweep)
    return rules


def hashes():
    paths = base.files()
    for k, h in read(OUT / "fit.json")["files"].items():
        if digest(k) != h:
            raise ValueError(k)
        paths[k] = h
    for path in [
        OUT / "fit.json",
        Path(__file__),
        Path(__file__).with_name("assess_roof_decoder.py"),
        base.LOCK,
    ]:
        paths[str(path)] = digest(path)
    return paths


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    before = hashes()
    engine = Engine()
    rules = calibration(engine)
    print([r["chosen"] for r in rules.values()])
    rows = []
    for k, kind, rgb, p, g, sha, _ in chain(base.local(), base.development("check")):
        result = engine.propose(p, rgb, g, sha)
        shapes = {"before": io.dump(p)}
        size = rgb.shape[1], rgb.shape[0]
        for tag, pair in result.items():
            for suffix, floor in [("", 0.0), ("_auto", rules[tag]["chosen"]["floor"])]:
                shapes[tag + suffix] = io.dump(apply(p, size, g, pair, floor))
        rows.append(
            dict(
                code=k,
                kind=kind,
                source=sha,
                g=g,
                drawings=shapes,
                signals={k: [v.tolist() for v in pair] for k, pair in result.items()},
            )
        )
    rows = json.loads(json.dumps(rows, allow_nan=False))
    if before != hashes():
        raise ValueError("Source changed")
    if not LOCK.exists():
        save(PRED, rows)
        save(LOCK, dict(files=before, outputs=digest(PRED), rules=rules))
    if read(LOCK) != dict(files=before, outputs=digest(PRED), rules=rules) or read(PRED) != rows:
        raise ValueError("Prediction drift")
    print(len(rows), "sealed and reloaded")


if __name__ == "__main__":
    main()
