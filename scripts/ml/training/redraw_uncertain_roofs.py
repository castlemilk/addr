"""Source-bound AI redraws for the low-confidence edge queue. Offline and review only."""

import os

import numpy as np
from shapely.geometry import Polygon

from .roof_redraw import OUT, WORK, digest, label, photo_path, read, source, unproject, write

RUN = WORK / "returns"
REPORT = OUT / "returns"


def window(ring):
    points = np.asarray(ring, float)
    delta = np.roll(points, -1, axis=0) - points
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    theta = float(np.angle(np.sum(np.exp(4j * angle) * np.linalg.norm(delta, axis=1) ** 1.25)) / 4)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy = points @ rot
    x, y = (xy.max(0) + xy.min(0)) / 2 @ rot.T
    return [float(x), float(y), float(np.ptp(xy, axis=0).max() * 1.38), theta]


def inventory():
    raw = read(OUT / "current.json")
    cards = []
    for row in raw["cases"]:
        for j, a in enumerate(row["annotations"]):
            if not any(e["confidence"] == "low" for e in a["edges"]):
                continue
            code = str(row["n"]) + ("b" if j else "")
            ctx = row.get("context")
            path = (
                WORK / "chips" / (ctx["id"] + ".png")
                if ctx
                else photo_path(row["store"]) / (row["id"] + ".png")
            )
            im, off = source(row, True)
            cards.append(
                dict(
                    code=code,
                    n=row["n"],
                    index=j,
                    id=row["id"],
                    revision=row["revision"],
                    frame=row["frame"],
                    photo=row["sha256"],
                    context=digest(path),
                    src=os.path.relpath(path, RUN),
                    size=list(im.shape[1::-1]),
                    offset=off.tolist(),
                    window=window(a["ring"]),
                )
            )
    write(RUN / "targets.json", cards)
    return cards


def decode(code):
    if "," in code:
        return [[int(t[:2]), int(t[2:])] for t in code.split(",")]
    v = list(map(int, code.split()))
    x, y = divmod(v[0], 100)
    points = [[x, y]]
    for j, z in enumerate(v[1:]):
        if j % 2:
            y = z
        else:
            x = z
        points.append([x, y])
    if x != points[0][0] and y != points[0][1]:
        points.append([points[0][0], y] if len(v) % 2 else [x, points[0][1]])
    if points[-1] == points[0]:
        points.pop()
    return points


def project(ring, win):
    x, y, d, t = win
    c, s = np.cos(t), np.sin(t)
    return ((np.array(ring) - [x, y]) @ [[c, -s], [s, c]] * 100 / d + 50).round(4).tolist()


def redraw():
    cards = inventory()
    rows = {r["n"]: r for r in read(OUT / "current.json")["cases"]}
    lines = (REPORT / "traces.txt").read_text().splitlines()
    attempts = {line.split()[0]: line for line in lines}
    if set(attempts) != {v["code"] for v in cards} or len(lines) != len(cards):
        raise ValueError("Trace inventory changed")
    result = []
    preview = {}
    for card in cards:
        k = card["code"]
        r = rows[card["n"]]
        a = r["annotations"][card["index"]]
        old = project(a["ring"], card["window"])
        left, right = attempts[k].split(" :")
        hidden, comment = right.split(" ", 1)
        _, tag, code = left.split(" ", 2)
        ps = decode(code) if code != "keep" else old
        preview[k] = dict(p=ps, old=old)
        if len(ps) != len(set(map(tuple, ps))) or not Polygon(ps).is_valid:
            print("Invalid", k, ps)
            continue
        ring = (
            a["ring"]
            if code == "keep"
            else unproject(tag + " " + " ".join(f"{x:02}{y:02}" for x, y in ps), card["window"])
        )
        im, off = source(r, True)
        try:
            new = label(dict(n=r["n"], g=r["g"]), tag, ring, im, off)
        except ValueError:
            print("Bounds", k)
            continue
        indices = list(range(len(ps))) if hidden == "all" else list(map(int, hidden.split(",")))
        if min(indices) < 0 or max(indices) >= len(ps):
            print("Edge", k, len(ps), indices)
            continue
        for i, e in enumerate(new["edges"]):
            if i in indices:
                e["confidence"] = "low"
                e["uncertain"] = True
            e["status"] = "unresolved" if e["confidence"] == "low" else "supported"
        if code == "keep":
            new = a
        result.append(
            dict(
                **card,
                drawn=new,
                comment=comment,
                retained=code == "keep",
                reviewOnly=True,
                trainingEligible=False,
                humanReviewed=False,
            )
        )
    write(RUN / "preview.json", preview)
    print("Valid", len(result), len(cards))
    if len(result) != len(cards):
        raise ValueError("Review needs repair")
    write(
        REPORT / "redraws.json",
        dict(
            source=digest(OUT / "current.json"), traces=digest(REPORT / "traces.txt"), cases=result
        ),
    )


if __name__ == "__main__":
    redraw()
