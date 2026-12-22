"""Freeze an independent confirmation before looking at any new survey comparison."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely import from_wkt

from .. import roof_student_detector as live
from .. import roof_student_guard as guard
from .fit_roof_student import measured
from .replay_roof_student import verify
from .reserve_student_check import CHECK
from .student_photo_inputs import TEST, network, patch
from .student_reference_heights import cloud
from .student_roof_data import CHIPS, DEST, WORK, digest, prev, read, write


def calibrate():
    verify()
    train = measured()
    x, y = train["x"], train["y"]
    t = y[:, :2].min(1) >= 0.65
    z = guard.darkness(x[t, 62], x[t, 63])
    w = dict(
        limit=float(np.quantile(z, 0.95)),
        count=len(z),
        rule=digest(Path(guard.__file__)),
        model=digest(DEST / "model.json"),
        calibration=digest(Path(__file__)),
    )
    write(DEST / "contrast.json", w)
    return w["limit"]


def refine(item, vec, limit):
    a = item["measured"]
    if vec is not None:
        band = float(guard.darkness(vec[62], vec[63]))
        if guard.hold(a["action"], a.get("source"), band, limit):
            return dict(a, action="dark join", draft=a["pick"], pick=None, band=band)
    return a


def check():
    info = read(WORK / "check.json")
    if (
        info["photo"] != digest(WORK / "check.npy")
        or info["plan"] != digest(CHECK / "reserve.json")
        or info["base"] != digest(prev.OUT / "scale.json")
    ):
        raise ValueError("Different wave")
    rows = info["rows"]
    x = np.load(WORK / "check.npy")
    sites = {r["tile"]: r["site"] for r in read(CHECK / "sources.json")["tiles"] if "photo" in r}
    groups = defaultdict(list)
    n = len(x)
    inputs = np.empty((n, 64, 64, 3), dtype="u1")
    for r in rows:
        if "position" in r:
            groups[r["tile"]].append(r)
            img = cv2.imread(str(CHIPS / (r["uid"] + ".png")))[:, :, ::-1].copy()
            inputs[r["position"]] = patch.photograph(img, patch.window(r["ring"], r["g"]))
    heights = np.full((n, 52), np.nan, dtype="f4")
    sides = np.full((n, 38), np.nan, dtype="f4")
    for t, source in read(CHECK / "surfaces.json")["tiles"].items():
        if "path" not in source:
            continue
        if source["sha256"] != digest(Path(source["path"])):
            raise ValueError("Changed grid")
        for i, h, s in cloud(t, sites[t], groups[t], source, with_edges=True):
            heights[i] = h
            if s is not None:
                sides[i] = s
    torch.set_num_threads(3)
    old = live.previous.refined()
    w = live.weights()
    codes = {}
    for name in ("laser", "student", "repeat", "control", "counterpart"):
        net = network.restore(
            DEST / (name + ".npz"), "mps" if torch.backends.mps.is_available() else "cpu"
        )
        codes[name] = np.vstack(
            [network.predict(net, b) for b in np.array_split(inputs, 1 + len(inputs) // 192)]
        )
    out = []
    for r in rows:
        i = r.get("position")
        if i is None:
            empty = dict(pick=r["prior"], draft=None, action="no proposal", score=None)
            result = dict(control=empty, old=empty, measured=empty, base=r["prior"], photo=empty)
        else:
            args = (
                from_wkt(r["p"]),
                r["edge"],
                r["ring"],
                r["j"],
                r["g"],
                r["prior"],
                x[i],
                old,
                w,
            )
            kwargs = dict(clearance=r["clearance"], complete=True)
            raw = dict(
                laser=codes["laser"][i], student=(codes["student"][i] + codes["repeat"][i]) * 0.5
            )
            base, photo = live.apply(*args, **kwargs, **raw)
            _, control = live.apply(
                *args, **kwargs, control=(codes["control"][i] + codes["counterpart"][i]) * 0.5
            )
            before, after = live.apply(*args, **kwargs, h=heights[i], sides=sides[i], **raw)
            result = dict(
                control=control, old=before, measured=after, base=base["pick"], photo=photo
            )
        out.append(dict(result, uid=r["uid"], key=r["key"]))
    write(WORK / "check-sealed.json", out)
    print("Check", len(rows), n, int(np.isfinite(heights).all(1).sum()))
    return rows, out, x


def records(g):
    file = WORK / ("check.json" if g == "check" else g + "-photo.json")
    return read(file)["rows"], read(WORK / (g + "-sealed.json"))


def freeze():
    limit = calibrate()
    runs = {}
    for g in (*TEST, "check"):
        if g == "check":
            rows, out, x = check()
        else:
            rows, out = records(g)
            x = np.load(WORK / (g + "-photo.npz"))["x"]
        updated = []
        for a, r in zip(out, rows, strict=True):
            if r["uid"] != a["uid"] or r["key"] != a["key"]:
                raise ValueError("Mismatched group")
            updated.append(refine(a, x[r["position"]] if "position" in r else None, limit))
        f = WORK / (g + "-guarded.json")
        write(f, updated)
        runs[g] = dict(raw=digest(WORK / (g + "-sealed.json")), guarded=digest(f))
    write(
        CHECK / "freeze.json",
        dict(
            groups=runs,
            policy=digest(DEST / "contrast.json"),
            plan=digest(CHECK / "reserve.json"),
            baseline=digest(DEST / "freeze.json"),
            inputs=digest(WORK / "check.json"),
        ),
    )


if __name__ == "__main__":
    freeze()
