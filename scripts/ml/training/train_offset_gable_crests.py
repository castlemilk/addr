"""Fit a crest confidence for short roof wings, including adjacent shadow and planar samples."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_endpoint_completion as base
from ..scene_training import atomic_json
from . import offset_gable_roofs as panel
from . import roof_return_judge as survey
from . import train_surveyed_endpoints as earlier
from .prepare_parallel_folds import compressed, saved

WEIGHTS = base.REGISTRATION.with_name("offset-gable-crest-weights-v26.json")
EXAMPLES = panel.OUT / "crest-training.json.gz"


def examples(uid):
    cv2.setNumThreads(1)
    group, row = earlier.selection()[uid]
    data = earlier.data
    photo, roof, g, b, original = (
        data.inputs(uid) if group == "new" else data.src.inputs(uid, original=True)
    )
    early = data.src.last.raw.points(
        uid, b, g, register=data.EARLY if group == "new" else data.src.EARLY
    )
    late = data.src.last.verification.points(
        uid, b, g, register=data.TRAIN_LATE if group == "new" else data.src.LATE
    )
    judge = survey.Judge(late, g)
    image = base.parent.Aerial(photo, roof, g, original)
    samples = []
    for p in sorted(image.lines, key=lambda q: -base.unit(q)[1])[:30]:
        u, length = base.unit(p)
        if length < 3.1:
            continue
        n = np.array([-u[1], u[0]])
        for sign, shift in ((-1, 0), (1, 0), (-1, -0.85), (1, 0.85)):
            centre = p.mean(0) + sign * max(0, (length - 3.8) / 2) * u + shift * n
            q = centre + np.array([[-1], [1]]) * min(length / 2, 1.9) * u
            target = judge.profile(q)
            if target == -1:
                continue
            x = base.features(early, q)
            if x is not None:
                samples.append(
                    ["wing" if shift == 0 else "beside-wing", int(target), x.round(7).tolist()]
                )
    calibration = int(data.previous.order("calibrate-endpoint/" + row["tile"])[:5], 16) % 4 == 0
    return dict(id=uid, tile=row["tile"], validation=calibration, samples=samples)


def train():
    panel.OUT.mkdir(parents=True, exist_ok=True)
    if EXAMPLES.exists():
        records = saved(EXAMPLES)
    else:
        with ProcessPoolExecutor(7) as pool:
            records = list(pool.map(examples, sorted(earlier.selection()), chunksize=2))
        compressed(EXAMPLES, records)
    if set(earlier.selection()) & panel.roster()[1].keys():
        raise ValueError("Training and confirmation roofs overlap")
    weights = earlier.fit(records, "ridge")
    card = dict(
        ridge=weights,
        features=list(base.FEATURES),
        examples=panel.digest(EXAMPLES),
        trainingFlights=[
            panel.digest(earlier.data.TRAIN_LATE),
            panel.digest(earlier.data.src.LATE),
        ],
        trainer=panel.digest(__file__),
    )
    if WEIGHTS.exists() and earlier.data.src.last.read(WEIGHTS) != card:
        raise ValueError("Frozen short-wing weights changed")
    atomic_json(WEIGHTS, card)
    print(
        "Separate training and calibration:",
        {k: v for k, v in weights.items() if k not in ("mean", "scale", "coef", "bias")},
        flush=True,
    )


if __name__ == "__main__":
    train()
