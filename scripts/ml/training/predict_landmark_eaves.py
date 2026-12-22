"""Infer only from native colour, frozen SAM features and disjoint input eaves in the same scene."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from . import predict_eave_pairs as prev
from . import solve_eave_pairs as s
from . import train_landmark_eaves as train
from .capture_landmark_eaves import LOCK, OUT, WORK, digest, read, verify
from .train_eave_observer import seal

PRED = WORK / "predictions.json"
BIND = OUT / "predictions-lock.json"
CAT = WORK.parent / "roof-decoder/catalog.json"


class Engine:
    def __init__(self):
        self.net = train.reload()
        self.stats = train.prev.prior.side.fit.load_stats()

    @torch.no_grad()
    def score(self, rgb, p, g, sha):
        bank, _ = train.e.strips(rgb, train.features(rgb, sha, self.stats), p, g)
        x = torch.tensor(bank)
        return {
            k: head(x).numpy()
            for k, head in [
                ("fusion", self.net),
                ("joint", self.net.joint),
                ("colour", self.net.colour),
            ]
        }


def vote(name, obs, catalog):
    """One building, one vote. Require consistency in the target frame before borrowing information."""
    own = obs[name][0]
    if not own:
        return [0.0, 0.0], []
    v = np.array(own["motion"])
    roof = obs[name][1]
    neighbours = []
    for k, (reg, q) in obs.items():
        if not reg or catalog[k]["base"] != catalog[name]["base"] or reg["support"] < 0.70:
            continue
        if not 7 < q.distance(roof) < 350 or any(r.distance(q) < 7 for _, r in neighbours):
            continue
        neighbours.append((k, q))
    if not neighbours:
        return v.tolist(), []
    a = np.array([obs[k][0]["motion"] for k, _ in neighbours])
    d = np.median(a, axis=0)
    if np.linalg.norm(d - v) > 0.50 or np.median(np.linalg.norm(a - d, axis=1)) > 0.30:
        return v.tolist(), []
    return (0.60 * v + 0.40 * d).tolist(), [k for k, _ in neighbours]


def repair(p, g, logits, xy):
    """Look for a common shift on a single run. Require both returns to be perpendicular."""
    options = {k: s.propose(p, g, z, xy, 1e6) for k, z in logits.items()}
    a, t, n, lengths = s.spans(p)
    offers = []
    if p.interiors:
        return []
    for i in range(len(a)):
        j = (i + 1) % len(a)
        if lengths[i] * g < 2 or max(abs(t[i - 1] @ t[i]), abs(t[i] @ t[j])) > 0.055:
            continue
        vals = [w[i] for w in options.values()]
        if any(r["reason"] != "eligible" for r in vals):
            continue
        ends = np.array([r["ends"][0] for r in vals])
        v = float(np.median(ends))
        if np.ptp(ends) > 0.14 or not 0.22 <= abs(v) <= 0.85:
            continue
        score = min(r["support"] for r in vals)
        offers.append(dict(index=i, ends=[v, v], evidence=score))
    return sorted(offers, key=lambda x: -x["evidence"])


def move(p, g, size, opts, floor):
    if not opts or opts[0]["evidence"] < floor:
        return p, "held"
    m = opts[0]
    plan = [
        dict(reason="eligible", support=1.0, ends=m["ends"] if i == m["index"] else [0.0, 0.0])
        for i in range(len(p.exterior.coords) - 1)
    ]
    return s.fit(p, g, size, plan, 0.0)


def slip(p, g, size):
    _, t, _, length = s.spans(p)
    for i, d in enumerate(length * g):
        if d < 2 or abs(t[i] @ t[i - 1]) > 0.055 or abs(t[i] @ t[(i + 1) % len(t)]) > 0.055:
            continue
        for a in [-0.52, 0.52]:
            q, r = move(p, g, size, [dict(index=i, ends=[a, a], evidence=1.0)], 0.0)
            if r == "fitted":
                yield q


def calibrate(engine):
    trials = []
    for _k, t, rgb, p, g, sha, y in prev.pivot.samples("calibration"):
        size = rgb.shape[1::-1]
        for q in [p] + (list(slip(p, g, size)) if t == "intact" else []):
            tag = t if q is p else "slip"
            z = engine.score(rgb, q, g, sha)
            reg = s.align(q, g, z["fusion"])
            for mode, xy in [("native", [0, 0]), ("archive", reg and reg["motion"])]:
                if not xy:
                    continue
                for name, fn, apply in [
                    ("side", repair, move),
                    ("corner", prev.pivot.choices, prev.pivot.apply),
                ]:
                    opts = fn(q, g, z, xy)
                    v, state = apply(q, g, size, opts, 0.0)
                    if state != "fitted":
                        trials.append((name, tag, mode, None, False, False, False))
                        continue
                    old = prev.pivot.measure(q, q, y, g)
                    new = prev.pivot.measure(q, v, y, g)
                    bad = bool(
                        tag == "intact"
                        or new["falseAdd"]
                        or new["falseCut"]
                        or new["iou"] < old["iou"]
                        or old["maxM"] <= 0.35 < new["maxM"]
                    )
                    trials.append(
                        (
                            name,
                            tag,
                            mode,
                            opts[0]["evidence"],
                            bad,
                            new["maxM"] <= 0.35 < old["maxM"],
                            new["iou"] > old["iou"],
                        )
                    )
    policy = {}
    for name in ["side", "corner"]:
        rows = [r for r in trials if r[0] == name]
        sweep = []
        for f in (
            [0.45, 0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01]
            if name == "side"
            else [0.5, 1, 1.5, 2, 3, 4, 6, 1000]
        ):
            keep = [r for r in rows if r[3] is not None and r[3] >= f]
            sweep.append(
                dict(
                    floor=f,
                    bad=sum(int(r[4]) for r in keep),
                    fixed=sum(int(r[5]) for r in keep),
                    better=sum(int(r[6]) for r in keep),
                    drawn=len(keep),
                )
            )
        best = max(
            (r for r in sweep if not r["bad"]), key=lambda r: (r["fixed"], r["better"], r["floor"])
        )
        policy[name] = dict(chosen=best, cases=len(rows), sweep=sweep)
        print(name, len(rows), best)
    seal(OUT / "rules.json", policy)
    return {k: r["chosen"]["floor"] for k, r in policy.items()}


def fresh():
    for i, r in enumerate(read(WORK / "check.json")):
        if "code" not in r:
            continue
        f = r["file"]
        rec = read(WORK / "catalog.json")[r["key"]]
        if digest(f) != rec["sha"] or rec["role"] != "check":
            raise ValueError(r["key"])
        yield (
            f"H{i:02}",
            "new",
            np.array(Image.open(f).convert("RGB")),
            Polygon(r["ring"]),
            rec["g"],
            rec["sha"],
            None,
        )


def infer(data, policy, xy, neighbours):
    k, t, size, p, g, sha, z, reg = data
    own = reg["motion"] if reg and t == "local" else [0.0, 0.0]
    choices = {}
    drawn = dict(before=p)
    for name, key, align, margin in [
        ("fusion", "fusion", xy, 1.0),
        ("solo", "fusion", own, 1.0),
        ("rgb_only", "colour", xy, 3.0),
        ("sam_pair", "joint", xy, 1.0),
    ]:
        opts = s.propose(p, g, z[key], align, margin)
        if name == "fusion":
            choices["paired"] = opts
        drawn[name], _ = s.fit(p, g, size, opts, 0.0)
    allowed = t != "local" or (reg and reg["support"] >= 0.60)
    choices["side"] = repair(p, g, z, xy) if allowed else []
    choices["corner"] = prev.pivot.choices(p, g, z, xy) if allowed else []
    selected = "held"
    drawn["checked"] = p
    for key, fn in [("corner", prev.pivot.apply), ("side", move)]:
        q, state = fn(p, g, size, choices[key], policy[key])
        if state == "fitted":
            drawn["checked"] = q
            selected = key
            break
    drawn["photo_fit"] = s.translate_view(drawn["fusion"], xy, g)
    drawn["photo_rigid"] = s.translate_view(p, xy, g)
    return dict(
        code=k,
        kind=t,
        size=size,
        g=g,
        sha=sha,
        reg=reg,
        offset=xy,
        neighbours=neighbours,
        choices=choices,
        selected=selected,
        drawings={k: prev.io.dump(q) for k, q in drawn.items()},
    )


def main():
    verify()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    engine = Engine()
    policy = calibrate(engine)
    cat = {r["code"]: r for r in read(CAT)}
    data = []
    obs = {}
    for source in [prev.previous.BASE.local(), prev.pivot.samples("check"), fresh()]:
        for k, t, img, p, g, sha, _ in source:
            z = engine.score(img, p, g, sha)
            reg = s.align(p, g, z["fusion"])
            data.append((k, t, img.shape[1::-1], p, g, sha, z, reg))
            if t == "local":
                r = cat[k]
                if sha != r["sha"]:
                    raise ValueError(k)
                obs[k] = (reg, translate(p, *r["origin"]))
    out = [
        infer(row, policy, *(vote(row[0], obs, cat) if row[1] == "local" else ([0.0, 0.0], [])))
        for row in data
    ]
    if len(set((a["code"], a["kind"]) for a in out)) != 253 or len(out) != 253:
        raise ValueError(len(out))
    files = [
        Path(__file__),
        LOCK,
        train.FIT,
        train.WEIGHT_FILE,
        WORK / "catalog.json",
        WORK / "check.json",
        CAT,
        OUT / "rules.json",
        OUT / "sources.json",
        OUT / "landmarks.json",
        *sorted((WORK / "features").glob("*.npz")),
    ]
    seal(PRED, out)
    seal(
        BIND,
        dict(count=len(out), predictions=digest(PRED), files={str(f): digest(f) for f in files}),
    )
    print(len(out), "locked")


if __name__ == "__main__":
    main()
