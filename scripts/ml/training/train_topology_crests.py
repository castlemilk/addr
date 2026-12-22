"""Learn which independent surface intersections are ridges using separate Christchurch roofs."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_surface_crests as surface
from ..scene_training import atomic_json
from . import roof_return_judge as judge_data
from . import topology_roofs as panel
from . import train_surveyed_endpoints as archive
from .prepare_parallel_folds import compressed, saved

WEIGHTS = surface.base.REGISTRATION.with_name("surface-crest-weights-v27.json")
EXAMPLES = panel.OUT / "training-examples.json.gz"


def examples(uid):
    cv2.setNumThreads(1)
    group, row = archive.selection()[uid]
    ds = archive.data if group == "new" else archive.data.src
    im, roof, g, b, native = ds.inputs(uid) if group == "new" else ds.inputs(uid, original=True)
    raw = archive.data.src.last
    early = raw.raw.points(uid, b, g, register=ds.EARLY)
    late = raw.verification.points(uid, b, g, register=ds.TRAIN_LATE if group == "new" else ds.LATE)
    check = judge_data.Judge(late, g)
    image = surface.base.parent.Aerial(im, roof, g, native)
    tracks = surface.tracks(surface.Planes(early), roof, g) if len(early) >= 50 else []
    samples = []
    seen = set()

    def add(kind, p):
        key = tuple(np.round(p.ravel(), 2))
        if key in seen:
            return
        seen.add(key)
        label = check.profile(p)
        if label < 0:
            return
        x = surface.features(early, image, p)
        if x is not None:
            samples.append([kind, int(label), x.round(7).tolist()])

    for q in tracks:
        p = surface.registered(image, early, q)
        u, length = surface.unit(p)
        add("surface", p)
        if length >= 4:
            add("inner", p.mean(0) + np.array([[-1.85], [1.85]]) * u)
        for gap in (-0.85, 0.85):
            add("parallel", p + gap * surface.normal(u))
    for q in sorted(image.lines, key=lambda r: -surface.unit(r)[1])[:28]:
        if surface.unit(q)[1] > 2.6:
            add("photo", q)
    cal = int(archive.data.previous.order("calibrate-endpoint/" + row["tile"])[:5], 16) % 4 == 0
    return dict(id=uid, tile=row["tile"], validation=cal, samples=samples)


def train():
    panel.OUT.mkdir(parents=True, exist_ok=True)
    if EXAMPLES.is_file():
        rows = saved(EXAMPLES)
    else:
        with ProcessPoolExecutor(7) as pool:
            rows = list(pool.map(examples, sorted(archive.selection()), chunksize=2))
        compressed(EXAMPLES, rows)
    reserved = panel.roster()[1]
    if (
        {r["id"] for r in rows} != archive.selection().keys()
        or set(reserved) & archive.selection().keys()
        or {r["tile"] for r in rows} & {r["tile"] for r in reserved.values()}
    ):
        raise ValueError("Training, calibration or confirmation reservation changed")
    weight = archive.fit(rows, "ridge")
    learned = dict(
        features=list(surface.FEATURES),
        ridge=weight,
        samples=panel.digest(EXAMPLES),
        surfaces=panel.digest(surface.__file__),
        trainer=panel.digest(__file__),
        fitFlights=[panel.digest(archive.data.TRAIN_LATE), panel.digest(archive.data.src.LATE)],
    )
    if WEIGHTS.exists() and panel.read(WEIGHTS) != learned:
        raise ValueError("Frozen surface crest weights changed")
    atomic_json(WEIGHTS, learned)
    print(
        {k: v for k, v in weight.items() if k not in ("mean", "scale", "coef", "bias")}, flush=True
    )


if __name__ == "__main__":
    train()
