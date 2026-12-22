"""Lock score combinations on a geographically separate calibration cohort."""

import shutil
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import roof_lower_selection as engine
from . import fit_extended_lower_sections as extra
from . import fit_lower_sections as basic
from .collect_lower_sections import (
    OUT,
    PREVIOUS,
    WORK,
    digest,
    files,
    labels,
    load,
    read,
    split_check,
    write,
)
from .lower_section_neighbours import exclusions
from .select_patch_support import infer


def policy(z, rows, y, other, clearance):
    picks = []
    i = 0
    for row in rows:
        n = row["count"]
        if n:
            j = int(np.argmax(z[i : i + n]))
            q = Polygon(row["q"][j])
            near = any(q.distance(p) * 0.125 <= clearance for p in other[row["uid"]])
            picks.append((z[i + j], *y[i + j], near))
        i += n
    out = {}
    for name in ("aerial", "mapped"):
        valid = [(s, p, r) for s, p, r, near in picks if name == "aerial" or not near]
        worst = max(s for s, p, r in valid if p < 0.65)
        cut = float(np.ceil(worst * 100) / 100)
        ok = [(p, r) for s, p, r in valid if s > cut]
        out[name] = dict(
            cut=cut,
            passed=len(ok),
            false=sum(int(p < 0.65) for p, r in ok),
            recovered=sum(int(p >= 0.65 and r >= 0.65) for p, r in ok),
        )
    return out


def calibrate():
    OUT.mkdir(parents=True, exist_ok=True)
    other = exclusions("calibration")
    rows, x = load("calibration")
    y = labels("calibration", rows)
    scores = []
    weights = {}
    for head in engine.HEADS:
        fn = head + ".npz"
        shutil.copyfile(WORK / fn, OUT / fn)
        weights[head] = digest(OUT / fn)
        with np.load(OUT / fn) as ck:
            scores.append(infer(x, dict(ck)))
        np.testing.assert_allclose(scores[-1], np.load(WORK / (head + ".npy")), atol=1e-7)
    clearance = 0.25
    stats = {key: policy(z, rows, y, other, clearance) for key, z in engine.combine(scores).items()}
    method = max(
        stats,
        key=lambda k: (
            stats[k]["mapped"]["recovered"],
            stats[k]["aerial"]["recovered"],
            stats[k]["mapped"]["passed"],
        ),
    )
    calibration = stats[method]
    train, v = load("train")
    extra_data = read(WORK / "additional.json")
    info = dict(
        method=method,
        clearance=clearance,
        stats=stats,
        weights=weights,
        training=dict(
            complete=sum(r["kind"] == "intact" for r in train),
            lower=sum(r["kind"] == "level" for r in train),
            examples=len(v),
            extra=len(extra_data["data"]),
            extraExamples=sum(r["count"] for r in extra_data["data"]),
            extraSha=digest(WORK / "additional.json"),
            basic=digest(Path(basic.__file__)),
            extended=digest(Path(extra.__file__)),
        ),
        parent=digest(PREVIOUS / "predictions.json"),
        challenge=digest(PREVIOUS / "stress-predictions.json"),
        features=files("train"),
        code=digest(Path(engine.__file__)),
        selection=digest(Path(__file__)),
        splits=split_check(),
        **{k: calibration[k]["cut"] for k in calibration},
    )
    print(method, stats)
    write(OUT / "model.json", info)


def weights():
    info = read(OUT / "model.json")
    if (
        info["code"] != digest(Path(engine.__file__))
        or info["features"] != files("train")
        or info["selection"] != digest(Path(__file__))
        or info["parent"] != digest(PREVIOUS / "predictions.json")
        or info["challenge"] != digest(PREVIOUS / "stress-predictions.json")
    ):
        raise ValueError("Model source changed")
    trees = {}
    for head in engine.HEADS:
        path = OUT / (head + ".npz")
        if digest(path) != info["weights"][head]:
            raise ValueError("Invalid weights")
        with np.load(path) as ck:
            trees[head] = dict(ck)
    return dict(info, trees=trees)


if __name__ == "__main__":
    calibrate()
