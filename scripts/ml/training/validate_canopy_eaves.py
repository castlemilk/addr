"""Learn an eave-continuity veto on separate roofs with untouched RGB and simulated outline loss."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from .. import canopy_eave_continuation as canopy
from ..roof_boundary_guidance import _green, _sample
from ..scene_training import atomic_json
from . import first_valley_sources as data
from .train_valley_selection import CANDIDATE, OUT, WORK
from .validate_valley_geographies import digest, read, write


def trial(r):
    g = r["metresPerPixel"]
    uid = r["id"]
    eave = r["eave"]
    roof = orient(Polygon(eave["ring"], eave["holes"]).simplify(0.1 / g), sign=1)
    pts = np.asarray(roof.exterior.coords[:-1])
    sz = len(pts)
    if not roof.is_valid or not 4 <= sz <= 40:
        return None
    with Image.open(r["image"]["path"]) as f:
        im = f.convert("RGB")
    rgb = np.asarray(im)
    intact = canopy.propose(im, roof, g)
    if intact:
        intact = dict(
            intact,
            delta=round(
                roof.symmetric_difference(Polygon(intact["ring"], intact["holes"])).area * g * g, 3
            ),
        )
    defects = []
    for i, point in enumerate(pts):
        a, b = pts[i - 1] - point, pts[(i + 1) % sz] - point
        lengths = np.linalg.norm([a, b], axis=1) * g
        if (
            min(lengths) < 3.8
            or a[0] * b[1] - a[1] * b[0] >= 0
            or abs(a @ b) > np.linalg.norm(a) * np.linalg.norm(b) * 0.26
        ):
            continue
        u = a / (lengths[0] / g)
        v = b / (lengths[1] / g)
        corner = (
            point
            + np.array([j * u + k * v for j in (-0.28, 0, 0.28) for k in (-0.28, 0, 0.28)]) / g
        )
        green = float(_green(_sample(rgb, corner)).mean())
        if green >= 0.32:
            defects.append((green, i, u, v, min(4.8, 0.56 * lengths.min()) / g))
    clipped = None
    if defects:
        _, i, u, v, cut = max(defects, key=lambda q: q[0])
        point = pts[i]
        ring = np.vstack([pts[:i], point + u * cut, point + v * cut, pts[i + 1 :]])
        damaged = Polygon(ring, roof.interiors)
        if damaged.is_valid and damaged.area < roof.area:
            pre = damaged.symmetric_difference(roof).area * g * g
            proposal = canopy.propose(im, damaged, g)
            post = (
                Polygon(proposal["ring"], proposal["holes"]).symmetric_difference(roof).area * g * g
                if proposal
                else pre
            )
            clipped = dict(beforeM2=round(pre, 4), afterM2=round(post, 4), offer=proposal)
    return dict(id=uid, intact=intact, clipped=clipped)


def assess(results, cut):
    false = 0
    wrong = 0
    recovered = 0
    offered = 0
    before = 0
    after = 0
    trials = 0
    untouched = 0
    for r in results:
        if not r:
            continue
        untouched += 1
        false += bool(r["intact"] and r["intact"]["crossedMaterialShare"] >= cut)
        c = r["clipped"]
        if c:
            trials += 1
            before += c["beforeM2"]
            accepted = c["offer"] and c["offer"]["crossedMaterialShare"] >= cut
            offered += bool(accepted)
            after += c["afterM2"] if accepted else c["beforeM2"]
            if accepted:
                recovered += int(c["afterM2"] < c["beforeM2"] - 0.05)
                wrong += int(c["afterM2"] > c["beforeM2"] + 0.05)
    return dict(
        untouched=untouched,
        movedIntact=false,
        cornersClipped=trials,
        accepted=offered,
        improved=recovered,
        worsened=wrong,
        beforeUnmatchedM2=round(before, 3),
        afterUnmatchedM2=round(after, 3),
    )


def main():
    result = {}
    values = {}
    for split in ("train", "calibration"):
        src = data.population(split)
        with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
            values[split] = list(pool.map(trial, src, chunksize=8))
    candidates = np.arange(0.10, 0.96, 0.025).round(4)
    curve = [(float(t), assess(values["train"], t)) for t in candidates]
    # Preserve genuine setbacks. One new error on a complete surveyed outline counts as
    # two errors on the controlled corner repair because intact outlines are more common.
    t, training = max(
        curve,
        key=lambda z: (
            z[1]["improved"] - z[1]["worsened"] - 2 * z[1]["movedIntact"],
            z[1]["improved"],
            z[0],
        ),
    )
    result = dict(
        minimumCrossedMaterial=round(t, 4),
        training=training,
        calibration=assess(values["calibration"], t),
        beforeVeto={s: assess(v, 0) for s, v in values.items()},
    )
    write(OUT / "canopy-controls.json", result)
    from ..roof_valley_selection import MODEL

    card = read(CANDIDATE)
    if not {"rectangularBank", "repeatedJunction"} <= card.keys():
        raise ValueError("Fit the valley agreement checks before registering the trial")
    card["canopy"] = dict(
        minimumCrossedMaterial=result["minimumCrossedMaterial"], calibration=result["calibration"]
    )
    card["weightFiles"] = {}
    for kind, sha in card["weights"].items():
        source = WORK / f"{kind}-weights.npz"
        if digest(source) != sha:
            raise ValueError("The candidate weights changed after calibration")
        target = MODEL.with_name(f"{MODEL.name}-{kind}.npz")
        if not target.is_file() or digest(target) != sha:
            target = MODEL.with_name(f"{MODEL.name}-{kind}-{sha}.npz")
            with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as tmp:
                tmp.write(source.read_bytes())
                tmp.close()
                if digest(Path(tmp.name)) != sha:
                    raise ValueError("The candidate weights changed during registration")
                Path(tmp.name).replace(target)
        card["weightFiles"][kind] = target.name
    # A running scene always reads a complete generation, including both learned checks.
    atomic_json(MODEL.with_suffix(".json"), card)
    write(OUT / "development.json", card)
    print(result, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
