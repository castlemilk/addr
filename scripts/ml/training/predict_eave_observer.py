"""Run the exact side decoder with a passive observer. No blind or local labels enter this pass."""

from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely import Polygon

from .. import roof_eave_observer as events
from . import project_roof_decoder as run
from . import train_eave_observer as fit
from .capture_eave_observer import OUT, PREV, WORK, digest, read, verify

LOCK = OUT / "predictions-lock.json"
PRED = WORK / "events.json"
SELECTED = WORK / "selected.json"
BASE = run.base
SIDE = run.s
RULES = OUT / "calibration.json"
NAMES = ("old_rgb", "old_sam", "rgb", "sam")
TOLERANCES = (0.1, 0.2, 0.35)


class Observer:
    def __init__(self):
        self.stats = SIDE.fit.load_stats()
        self.nets = dict(
            zip(
                NAMES,
                [SIDE.load("rgb"), SIDE.load("features"), fit.net("rgb"), fit.net("features")],
                strict=True,
            )
        )

    @torch.inference_mode()
    def infer(self, photo, p, g, key, trace=False):
        latent = fit.latent(photo, key, self.stats)
        data = torch.tensor(SIDE.ribbons(photo, latent, p, g))
        pairs = {}
        details = {}
        for k, net in self.nets.items():
            logits = net(data).numpy()
            pairs[k] = run.displacement(logits, g, p)
            if trace:
                details[k] = events.observe(p, g, logits, pairs[k], SIDE.RADIUS)
        return pairs, details


def combo(pairs, tol):
    return events.consensus(pairs["sam"], pairs["rgb"], tol)


def calibrate(engine):
    cases = []
    for code, kind, rgb, p, g, key, target in BASE.development("calibration"):
        pairs, _ = engine.infer(rgb, p, g, key)
        cases.append((code, kind, p, g, (rgb.shape[1], rgb.shape[0]), pairs, target))
    rules = {}
    for tag in (*NAMES, "paired"):
        grid = []
        for tol in TOLERANCES if tag == "paired" else [None]:
            for floor in [j / 20 for j in range(21)] + [1.01]:
                bad = []
                intact = []
                m = []
                for code, kind, p, g, size, pairs, y in cases:
                    pair = combo(pairs, tol) if tol else pairs[tag]
                    values = run.measure(p, run.apply(p, size, g, pair, floor), y, g)
                    if values["falseAdd"] or values["falseCut"]:
                        bad.append([code, kind])
                    if kind == "intact" and values["changed"]:
                        intact.append(code)
                    m.append(values)
                grid.append(
                    dict(
                        floor=floor,
                        tolerance=tol,
                        bad=bad,
                        intact=intact,
                        moved=sum(v["changed"] for v in m),
                        missed=sum(v["maxM"] > 0.35 for v in m),
                        iou=float(np.mean([v["iou"] for v in m])),
                    )
                )
        safe = [v for v in grid if not (v["bad"] or v["intact"])]
        best = min(safe, key=lambda v: (v["missed"], -v["iou"], -v["floor"]))
        if tag.startswith("old_"):
            expected = read(run.LOCK)["rules"]["features" if tag == "old_sam" else "rgb"]["chosen"]
            if any(best[k] != expected[k] for k in ("floor", "iou", "missed", "moved")):
                raise ValueError("Changed baseline")
        rules[tag] = dict(chosen=best, sweep=grid)
        print(tag, best)
    return rules


def transfer():
    catalog = read(fit.CAT)
    for r in read(SELECTED):
        if "code" not in r:
            continue
        src = catalog[r["key"]]
        if src["role"] != "check" or digest(r["file"]) != src["sha"]:
            raise ValueError(r["key"])
        with Image.open(r["file"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        yield r["code"], "transfer", rgb, Polygon(r["ring"]), src["g"], src["sha"], None


def bindings():
    verify()
    hashes = dict(read(fit.FIT)["files"])
    for k, h in hashes.items():
        if digest(k) != h:
            raise ValueError(k)
    for arm, r in read(fit.FIT)["arms"].items():
        f = WORK / (arm + ".pt")
        if digest(f) != r["model"]:
            raise ValueError("Weight drift")
        hashes[str(f)] = r["model"]
    if digest(run.PRED) != read(run.LOCK)["outputs"]:
        raise ValueError("Unpaired parent")
    for f in [
        Path(__file__),
        Path(events.__file__),
        Path(run.__file__),
        Path(run.measure.__code__.co_filename).relative_to(Path.cwd()),
        Path(__file__).with_name("score_eave_routing.py").relative_to(Path.cwd()),
        Path(__file__).with_name("select_eave_observer.py"),
        Path(__file__).with_name("capture_eave_observer.py"),
        Path(__file__).with_name("prepare_eave_observer.cjs"),
        PREV / "decision.json",
        fit.FIT,
        SELECTED,
        run.LOCK,
        run.PRED,
        OUT / "plan.md",
    ]:
        hashes[str(f)] = digest(f)
    for r in read(fit.CAT).values():
        if digest(r["photo"]) != r["sha"]:
            raise ValueError(r["photo"])
        f = WORK / "features" / (r["sha"] + ".npz")
        hashes[str(f)] = digest(f)
    return hashes


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    before = bindings()
    engine = Observer()
    rules = calibrate(engine)
    fit.seal(RULES, rules)
    parent = {(r["code"], r["kind"]): r for r in read(run.PRED)}
    rows = []
    for code, kind, rgb, p, g, key, _ in chain(BASE.local(), BASE.development("check"), transfer()):
        pairs, details = engine.infer(rgb, p, g, key, True)
        size = rgb.shape[1], rgb.shape[0]
        drawings = dict(before=run.io.dump(p))
        stages = {}
        pairs["paired"] = combo(pairs, rules["paired"]["chosen"]["tolerance"])
        for tag, pair in pairs.items():
            for suffix, floor in [("", 0.0), ("_auto", rules[tag]["chosen"]["floor"])]:
                name = tag + suffix
                q = run.apply(p, size, g, pair, floor)
                drawings[name] = run.io.dump(q)
                stages[name] = events.explain(p, g, pair, floor, size, q)
        if kind != "transfer":
            prev = parent.pop((code, kind))
            if prev["source"] != key or prev["g"] != g:
                raise ValueError(code)
            for a, b in [("features", "old_sam"), ("rgb", "old_rgb")]:
                for suffix in ("", "_auto"):
                    if not run.io.poly(prev["drawings"][a + suffix]).equals_exact(
                        run.io.poly(drawings[b + suffix]), 1e-7
                    ):
                        raise ValueError("Different parent output " + str(code))
        rows.append(
            dict(
                code=code,
                kind=kind,
                g=g,
                sha=key,
                drawings=drawings,
                stages=stages,
                heads=details,
                size=size,
            )
        )
    if parent or before != bindings():
        raise ValueError("Incomplete replay")
    fit.seal(PRED, rows)
    fit.seal(
        LOCK, dict(files=before, predictions=digest(PRED), rules=digest(RULES), count=len(rows))
    )
    print("Sealed and verified", len(rows))


if __name__ == "__main__":
    main()
