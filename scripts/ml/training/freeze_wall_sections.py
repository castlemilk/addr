"""Freeze all wall choices, including null decisions, before accessing evaluation labels."""

from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt

from .. import roof_shadow_front as shadow
from .. import roof_wall_detector as live
from .. import roof_wall_sections as wall
from .blind_student_inputs import inputs
from .collect_oblique_eaves import previous
from .collect_wall_sections import CHIPS, collected, laser_bank, raster, versions
from .reserve_wall_roofs import CACHE, DEST, NAME, OUT, digest, older, read, register, write
from .wall_replay import tables

EVAL = (older.NAME, NAME, "trial", "confirm")
G = 0.125


def prior(g):
    if g == NAME:
        b = read(OUT / "baseline.json")
        if (
            b["prior"] != digest(CACHE / "before.json")
            or b["model"] != digest(older.OUT / "model.json")
            or b["heights"] != digest(OUT / "surfaces.json")
            or b["plan"] != digest(OUT / "reserve.json")
        ):
            raise ValueError("Baseline changed")
        return read(CACHE / "before.json")
    _, old = previous(g)
    delta = read(older.OUT / (g + "-changes.json"))
    return [delta.get(str(i), a) for i, a in enumerate(old)]


def policy():
    return dict(
        detector=digest(Path(live.__file__)),
        features=versions(),
        sampler=digest(Path(shadow.__file__)),
        validation=digest(OUT / "dev.json"),
        weights=digest(OUT / "walls.npz"),
        prior=digest(older.OUT / "model.json"),
        baseline=digest(OUT / "baseline.json"),
        runner=digest(Path(__file__)),
    )


def replay(g, weights, rule):
    before = prior(g)
    changes, shadows = {}, {}
    if g == older.NAME:
        lasers = laser_bank(g)
        values = read(older.CACHE / "laser-scores.json")
    i = 0
    for job, (t, items, near, _) in zip(tables(g), inputs(DEST / g), strict=True):
        rows = collected(job)
        if job[1] != t:
            raise ValueError("Different order")
        features = [b["x"] for s in rows for b in s["bank"]]
        scores = live.score(features, weights) if features else np.empty(0)
        groups = np.split(scores, np.cumsum([len(r["bank"]) for r in rows])[:-1])
        surface = raster(job[-1]) if g == older.NAME and "path" in job[-1] else None
        for j, (r, item, ss) in enumerate(zip(rows, items, groups, strict=True)):
            uid = item["uid"]
            if r["uid"] != uid:
                raise ValueError("Different subject")
            p = from_wkt(item["p"])
            a = before[i]
            b = live.choose(p, r["bank"], G, near[uid], ss, a, rule)
            if b is not a:
                changes[str(i)] = b
            # Shadow tests are diagnostic only, against the earlier blind laser ranking.
            if surface is not None and r.get("origin") is not None and values[i]:
                raw = lasers[t][j]
                if raw["uid"] != uid or len(raw["bank"]) != len(values[i]):
                    raise ValueError("Different laser proposals")
                best = raw["bank"][int(np.argmax(values[i]))]
                rgb = cv2.imread(str(CHIPS / (uid + ".png")))[:, :, ::-1].copy()
                z = wall.grid(rgb, G, surface, r["origin"], 0.5)
                q = best["ring"]
                front = shadow.fit(p, best["edge"], q, G, rgb, z)
                if front:
                    local = live.context(p, [best], G, near[uid])
                    if local is not None and wall.clearance(p, front["part"], G, local) in (
                        "clear",
                        "remote",
                    ):
                        shadows[str(i)] = dict(prior=q, fit=front)
            i += 1
    if i != len(before):
        raise ValueError("Partial run")
    print(g, i, len(changes), "changes", len(shadows), "shadow drafts")
    stamp = {}
    for kind, data in (("changes", changes), ("shadows", shadows)):
        path = OUT / (g + "-" + kind + ".json")
        write(path, data)
        stamp[kind] = digest(path)
    return stamp


def freeze():
    lock = policy()
    if (OUT / "policy.json").exists() and lock != read(OUT / "policy.json"):
        raise ValueError("Use a new experiment for changed weights")
    write(OUT / "policy.json", lock)
    dev = read(OUT / "dev.json")
    if dev["model"] != lock["weights"] or not dev["rule"]:
        raise ValueError("No calibrated policy")
    weights = dict(np.load(OUT / "walls.npz"))
    old = older.OUT / "predictions.json"
    write(
        OUT / "predictions.json",
        dict(read(old), base=digest(old), model=digest(OUT / "policy.json")),
    )
    with register():
        results = {g: replay(g, weights, dev["rule"]) for g in EVAL}
    write(
        OUT / "sealed.json",
        dict(
            policy=digest(OUT / "policy.json"),
            results=results,
            local=digest(OUT / "predictions.json"),
        ),
    )


if __name__ == "__main__":
    freeze()
