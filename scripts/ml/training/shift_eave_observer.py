"""Test whether the normal offsets actually describe one common image displacement."""

from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely import box
from shapely.affinity import translate

from . import predict_eave_observer as p
from .capture_eave_observer import OUT, WORK, digest, read

LOCK = OUT / "shift-lock.json"
PRED = WORK / "shifts.json"


def shift_vote(sam, rgb):
    n = np.array([e["normal"] for e in sam])
    length = np.array([e["metres"] for e in sam])
    votes = np.array([[e["offset"] for e in h] for h in [sam, rgb]]).T
    good = np.array(
        [
            all(e["state"] in ("eligible", "stable") for e in pair)
            for pair in zip(sam, rgb, strict=True)
        ]
    )
    best = None
    for i, j in combinations(np.where(good)[0], 2):
        a = n[[i, j]]
        if abs(np.linalg.det(a)) < 0.7:
            continue
        v = np.linalg.solve(a, votes[[i, j]].mean(1))
        use = good & (np.max(np.abs(votes - (n @ v)[:, None]), 1) <= 0.25)
        if (
            use.sum() < 4
            or np.min(n[use] @ a.T, axis=0).max() > -0.8
            or np.max(n[use] @ a.T, axis=0).min() < 0.8
        ):
            continue
        w = np.sqrt(length[use])
        v = np.linalg.lstsq(n[use] * w[:, None], votes[use].mean(1) * w, rcond=None)[0]
        errors = np.abs(votes - (n @ v)[:, None])
        if np.max(errors[use]) > 0.25:
            continue
        fraction = float(length[use].sum() / length.sum())
        dev = float(np.mean(errors[use]))
        if best is None or (fraction, -dev) > (best["support"], -best["residual"]):
            best = dict(
                motion=v.tolist(),
                support=fraction,
                residual=dev,
                edges=np.flatnonzero(use).tolist(),
            )
    return best


def apply(roof, size, g, v, floor):
    if not v:
        return roof, "inconsistent"
    if not 0.35 <= np.linalg.norm(v["motion"]) <= 1.4:
        return roof, "magnitude"
    if v["support"] + 1e-9 < floor:
        return roof, "support"
    q = translate(roof, *(np.array(v["motion"]) / g))
    if not box(0, 0, size[0] - 1, size[1] - 1).covers(q):
        return roof, "frame"
    return q, "shift"


def verified():
    a = read(p.LOCK)
    if (
        a["files"] != p.bindings()
        or a["predictions"] != digest(p.PRED)
        or a["rules"] != digest(p.RULES)
    ):
        raise ValueError("Run drift")


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    verified()
    engine = p.Observer()
    data = []
    for code, kind, rgb, roof, g, key, target in p.BASE.development("calibration"):
        _, detail = engine.infer(rgb, roof, g, key, True)
        data.append(
            (
                code,
                kind,
                roof,
                g,
                rgb.shape[1::-1],
                target,
                shift_vote(detail["sam"], detail["rgb"]),
            )
        )
    sweep = []
    for floor in [0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0, 1.01]:
        m = []
        bad = []
        intact = []
        for k, t, roof, g, size, y, v in data:
            q, reason = apply(roof, size, g, v, floor)
            z = p.run.measure(roof, q, y, g)
            if z["falseAdd"] or z["falseCut"]:
                bad.append([k, t])
            if z["changed"] and t == "intact":
                intact.append(k)
            m.append(z)
        sweep.append(
            dict(
                floor=floor,
                bad=bad,
                intact=intact,
                missed=sum(v["maxM"] > 0.35 for v in m),
                moved=sum(v["changed"] for v in m),
                iou=float(np.mean([v["iou"] for v in m])),
            )
        )
    chosen = min(
        [z for z in sweep if not z["bad"] and not z["intact"]],
        key=lambda z: (z["missed"], -z["iou"], -z["floor"]),
    )
    results = []
    for r in read(p.PRED):
        roof = p.run.io.poly(r["drawings"]["before"])
        v = shift_vote(r["heads"]["sam"], r["heads"]["rgb"])
        q, reason = apply(roof, r["size"], r["g"], v, chosen["floor"])
        results.append(
            dict(key=[r["code"], r["kind"]], vote=v, status=reason, shape=p.run.io.dump(q))
        )
    p.fit.seal(PRED, results)
    p.fit.seal(
        LOCK,
        dict(
            chosen=chosen,
            sweep=sweep,
            predictions=digest(PRED),
            parent=digest(p.LOCK),
            script=digest(Path(__file__)),
            plan=digest(OUT / "shift-plan.md"),
        ),
    )
    print(chosen, len(results), sum(r["status"] == "shift" for r in results))


if __name__ == "__main__":
    main()
