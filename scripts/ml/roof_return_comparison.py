"""Optional one-sided return correction after reviewing an overdrawn edge.

Only compare two existing rectangles. The main outline, shared wall, opposite
side and outer eave depth are fixed. No reference geometry is used.
"""

import numpy as np
from shapely import Polygon

from . import roof_wall_detector as guard
from . import roof_wall_sections as geo
from .roof_oblique_eaves import samples


def side(rgb, z, g, q, n):
    if n:
        q = q[::-1]
    v = q[0] - q[-1]
    v /= np.linalg.norm(v)
    pts = q[0] + (q[1] - q[0]) * np.linspace(0.10, 0.90, 25)[:, None, None]
    # Negative offsets are under the proposed roof. Compare the coherent
    # interior to both the apparent strip and the ground beyond the return.
    s = np.array(
        [-1.85, -1.55, -1.25, -0.82, -0.5, -0.27, -0.12, 0.12, 0.27, 0.5, 0.82, 1.25, 1.55, 1.85]
    )
    loc = pts + s[None, :, None] * v / g
    if np.min(np.minimum(loc, np.array(z.shape[::-1]) - 1 - loc)) < 0:
        return
    h = samples(z, loc)
    c = samples(rgb, loc).astype("f4")
    plant = c[..., 1] - np.maximum(c[..., 0], c[..., 2]) > 6
    inner = h[:, :3].mean(1)
    outer = h[:, -3:].mean(1)
    mid = h[:, 4:7].mean(1)
    transition = np.linalg.norm(c[:, 5] - c[:, 8], axis=1)
    return dict(
        drop=float(np.median(inner - outer)),
        fallsEarly=float(np.mean(inner - mid > 1.20)),
        greenInside=float(plant[:, 3:7].mean()),
        greenOutside=float(plant[:, 7:11].mean()),
        edge=float(np.median(transition)),
        support=float(np.mean(transition > 35)),
    )


def compare(p, rgb, z, g, pick, bank, near, seams=()):
    if (
        not pick
        or not pick.get("review")
        or pick.get("level") != "unverified"
        or pick.get("clearance") != "clear"
        or z is None
        or near is None
        or g <= 0
        or not np.isfinite(z).all()
        or rgb.shape[:2] != z.shape
    ):
        return
    q = np.asarray(pick["part"], float)
    if q.shape != (4, 2):
        return
    edge = bank[pick["index"]]["edge"]
    pool = guard.context(p, bank, g, near)
    if pool is None:
        return
    choices = []
    for i, row in enumerate(bank):
        if row["edge"] != edge or i == pick["index"]:
            continue
        v = np.asarray(row["ring"], float)
        if v.shape != q.shape:
            continue
        for end in (0, 1):
            a, b = (q[::-1], v[::-1]) if end else (q, v)
            if not np.allclose(a[2:], b[2:], rtol=0, atol=0.02 / g):
                continue
            move = (b[:2] - a[:2]) * g
            delta = np.linalg.norm(move[0])
            if not 0.5 <= delta <= 2.25 or np.linalg.norm(move[0] - move[1]) > 0.05:
                continue
            if np.dot(move[0], a[-1] - a[0]) <= 0 or np.linalg.norm(b[0] - b[-1]) * g < 3:
                continue
            initial = side(rgb, z, g, q, end)
            revised = side(rgb, z, g, v, end)
            if not initial or not revised:
                continue
            if (
                initial["fallsEarly"] < 0.55
                or revised["fallsEarly"] > 0.20
                or revised["drop"] < 1.5
                or revised["greenInside"] > 0.1
                or revised["greenOutside"] < 0.30
                or initial["greenInside"] < 0.30
                or revised["edge"] < 45
                or revised["support"] < 0.55
            ):
                continue
            if geo.clearance(p, v, g, pool, seams) != "clear":
                continue
            shape = geo.join(p, edge, v)
            if shape is None or shape.difference(Polygon(pick["outline"])).area > 1e-5:
                continue
            choices.append(
                dict(
                    review=True,
                    level="unverified",
                    index=i,
                    part=v.tolist(),
                    outline=list(shape.exterior.coords),
                    source="nearer return",
                    offset=float(delta),
                    sides=[initial, revised],
                )
            )
    return max(choices, key=lambda r: r["sides"][1]["edge"], default=None)
