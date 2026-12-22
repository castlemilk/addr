"""Vary one end only where adjacent sides agree and both image heads prefer the same repair."""

from pathlib import Path

import cv2
import numpy as np
import torch
from shapely import Polygon

from . import calibrate_eave_pairs as cal
from . import solve_eave_pairs as s
from .capture_eave_pairs import OUT, digest, verify
from .infer_roof_decoder import development, measure
from .train_eave_observer import seal

RULES = OUT / "corner.json"


def angled(p, g):
    """Two held corners per orientation. Undoing this slip can exactly restore the old side."""
    a, t, n, span = s.spans(p)
    for sign in [-1, 1]:
        for end in [0, 1]:
            for i in np.argsort(-span):
                j = (i + end) % len(a)
                u = t[(i + (1 if end else -1)) % len(a)]
                if (
                    abs(u @ n[i]) < 0.998
                    or abs(t[i] @ t[i - 1]) > 0.063
                    or abs(t[i] @ t[(i + 1) % len(a)]) > 0.063
                    or span[i] * g < 3.0
                ):
                    continue
                amount = sign * min(0.95, 0.16 * span[i] * g)
                v = a.copy()
                v[j] += amount / g * u / (u @ n[i])
                q = Polygon(v)
                if not q.is_valid or q.area < 0.75 * p.area or min(s.spans(q)[3]) < 0.32 / g:
                    continue
                yield ("angle_in" if sign == -1 else "angle_out") + str(end), q
                break


def choices(p, g, logits, xy):
    if p.interiors:
        return []
    a, t, n, span = s.spans(p)
    moves = []
    for i in range(len(a)):
        left, right = t[i - 1], t[(i + 1) % len(a)]
        if left @ right > -0.995:
            continue
        axis = left - right
        axis = axis / np.linalg.norm(axis)
        if not 0.03 <= abs(t[i] @ axis) <= 0.24 or span[i] * g < 2.5:
            continue
        diff = -span[i] * g * (t[i] @ axis) / (n[i] @ axis)
        c = n[i] @ xy
        if not 0.35 < abs(diff) <= 1.65:
            continue
        possible = [(0.0, 0.0), (-diff, 0.0), (0.0, diff)]
        if np.max(abs(np.asarray(possible) + c)) > 2.37:
            continue
        scores = []
        # Score the two hypotheses around the same registered start. Retain the zero hypothesis.
        for head in logits.values():
            z = head[i]
            likely = np.exp(z - z.max())
            scores.append(
                [
                    float(
                        (likely * np.exp(-((s.A - c - x) ** 2 + (s.B - c - y) ** 2) / 0.08)).sum()
                    )
                    for x, y in possible
                ]
            )
        prob = np.array(scores)
        selected = np.argmax(prob, axis=1)
        if not selected[0] or not (selected == selected[0]).all():
            continue
        pick = int(selected[0])
        top = prob[:, pick]
        ratio = np.log((top + 1.0e-18) / (np.max(np.delete(prob, pick, axis=1), axis=1) + 1.0e-18))
        if top.min() < 0.15:
            continue
        moves.append(
            dict(
                index=i,
                ends=[float(z) for z in possible[pick]],
                evidence=float(ratio.min()),
                mass=scores,
            )
        )
    return sorted(moves, key=lambda r: -r["evidence"])


def apply(p, g, size, choices, floor):
    if not choices or choices[0]["evidence"] < floor:
        return p, "held"
    high = choices[0]
    proposals = [
        dict(
            reason="eligible", ends=high["ends"] if i == high["index"] else (0.0, 0.0), support=1.0
        )
        for i in range(len(p.exterior.coords) - 1)
    ]
    q, state = s.fit(p, g, size, proposals, 0.0)
    if state != "fitted":
        return p, state
    moved = np.linalg.norm(s.spans(q)[0] - s.spans(p)[0], axis=1) * g
    if np.sum(moved > 0.001) != 1 or moved.max() < 0.35:
        return p, "conflict"
    return q, "fitted"


def samples(role):
    for k, t, img, p, g, key, y in development(role):
        yield k, t, img, p, g, key, y
        if t == "intact":
            for tag, q in angled(p, g):
                yield k, tag, img, q, g, key, y


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    verify()
    e = cal.Engine()
    examples = []
    for k, t, img, p, g, key, y in samples("calibration"):
        z = e.score(img, p, g, key)
        reg = s.align(p, g, z["joint"])
        for mode in ["native", "archive"]:
            xy = [0, 0] if mode == "native" else reg["motion"] if reg else None
            moves = choices(p, g, z, xy) if xy is not None else []
            examples.append((k, t, mode, p, g, img.shape[1::-1], y, moves))
    results = []
    for f in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 1000.0]:
        bad = []
        gains = []
        moves = []
        loss = []
        for k, t, mode, p, g, size, y, options in examples:
            q, why = apply(p, g, size, options, f)
            if why != "fitted":
                continue
            m = measure(p, q, y, g)
            old = measure(p, p, y, g)
            name = [k, t, mode]
            if m["falseCut"] or m["falseAdd"] or t == "intact" or m["iou"] < old["iou"]:
                bad.append(name)
            if m["maxM"] <= 0.35 < old["maxM"]:
                gains.append(name)
            if old["maxM"] <= 0.35 < m["maxM"]:
                loss.append(name)
            moves.append(name)
        results.append(dict(floor=f, bad=bad, fixed=gains, moved=moves, lost=loss))
    best = max(
        [r for r in results if not r["bad"] and not r["lost"]],
        key=lambda r: (len(r["fixed"]), r["floor"]),
    )
    seal(
        RULES,
        dict(
            cases=len(examples),
            chosen=best,
            sweep=results,
            files={str(p): digest(p) for p in [OUT / "corner-plan.md", Path(__file__), cal.RULES]},
        ),
    )
    print(
        "Calibration trials",
        len(examples),
        [(x["floor"], len(x["fixed"]), len(x["bad"])) for x in results],
        "selected",
        best["floor"],
    )


if __name__ == "__main__":
    main()
