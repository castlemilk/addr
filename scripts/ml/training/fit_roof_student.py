"""Train the photo and optional measured checks. Hold out whole map tiles to set thresholds."""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .. import roof_student_decision as gate
from .cache_laser_student import signal
from .measure_section_relief import relief_bank
from .section_contact_labels import development as ranges
from .section_contact_labels import load
from .student_development import DEV, development
from .student_edge_cache import ext, sides
from .student_photo_inputs import NAMES, TEST, network, patch, previous
from .student_roof_data import DEST, WORK, digest, prev, read, write


def split_check():
    def ids(g):
        f = prev.WORK / "fit-contact.json" if g == "fit" else WORK / (g + "-photo.json")
        return {r["uid"] for r in read(f)["rows"]}

    train = ids("fit")
    cal = set.union(*(ids(g) for g in DEV))
    tests = {}
    seen = train | cal
    if train & cal:
        raise ValueError("Overlapping fitting samples")
    for g in TEST:
        s = ids(g)
        if s & seen:
            raise ValueError("Cross split sample")
        tests[g] = len(s)
        seen.update(s)
    return dict(fit=len(train), development=len(cal), test=tests)


def measured():
    chunks = []
    for g in ("fit", "validation"):
        x, y = ranges(g)
        hh = relief_bank(g)
        meta = [r for r in load(g)[0] if "position" in r]
        chunks.append(
            dict(
                x=x,
                y=y,
                h=hh,
                sides=sides(g),
                uid=[r["uid"] for r in meta],
                tile=[r["tile"] for r in meta],
            )
        )
    data = {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    return {k: v[np.isfinite(data["h"]).all(1)] for k, v in data.items()}


def photos():
    groups = [dict(development(g), laser=signal(g)) for g in DEV]
    return {k: np.concatenate([r[k] for r in groups]) for k in groups[0]}


def train(pair, match, contained, ids, *, surface):
    models = []
    for layer, raw in enumerate(pair):
        scale = StandardScaler().fit(raw[ids])
        x = np.clip(scale.transform(raw[ids]), -3, 3)
        objectives = [(match, 0.6), (contained, 0.4)] if surface else [(match, 1.0)]
        for response, value in objectives:
            y = response[ids]
            c = 0.02 if layer == 1 and surface else 0.03
            reg = LogisticRegression(C=c, max_iter=500).fit(x, y, sample_weight=np.where(y, 3, 1))
            models.append(
                dict(
                    layer=layer,
                    mean=scale.mean_.tolist(),
                    scale=scale.scale_.tolist(),
                    bias=float(reg.intercept_[0]),
                    coef=reg.coef_[0].tolist(),
                    weight=value / 2,
                )
            )
    return models


def learn(method, z):
    x, y, tiles, u = z["x"], z["y"], z["tile"], z["uid"]
    match = y[:, :2].min(1) >= 0.65
    contains = y[:, 0] >= 0.65
    eligible = (y[:, 2] > 1.25) & (y[:, 3] == 0)
    h = z.get("h")
    drop = None
    if method == "measured":
        pair = gate.features(x, h=h, sides=z["sides"])
    elif method == "photo":
        student = (z["student"] + z["repeat"]) * 0.5
        pair = gate.features(x, laser=z["laser"], student=student)
        drop = gate.support(z["laser"], student)
    else:
        pair = gate.features(x, control=(z["control"] + z["counterpart"]) * 0.5)
    scores = np.zeros(len(y))

    def fit(ids):
        return train(pair, match, contains, ids, surface=h is not None)

    for i, j in GroupKFold(n_splits=5).split(x, groups=tiles):
        if set(u[i]) & set(u[j]):
            raise ValueError("Crop overlap")
        scores[j] = gate.score(tuple(v[j] for v in pair), fit(i))
    strong, weak = gate.agreement(x, scores, sides=z.get("sides"), h=h, drop=drop)

    def assess(mask):
        use = eligible & mask
        return dict(
            choices=len(set(u[use])),
            recovered=len(set(u[use & match])),
            false=len(set(u[use & ~contains])),
        )

    report = dict(
        views=len(x),
        buildings=len(set(u)),
        tiles=len(set(tiles)),
        available=assess(match),
        auto=assess(strong),
        includingReview=assess(weak),
        averagePrecision=float(average_precision_score(match[eligible], scores[eligible])),
    )
    print(method, report, flush=True)
    return report, fit(np.arange(len(y)))


def fingerprints():
    return dict(
        decision=digest(Path(gate.__file__)),
        edges=digest(Path(ext.__file__)),
        network=digest(Path(network.__file__)),
        patch=digest(Path(patch.__file__)),
        original=digest(prev.DEST / "model.json"),
        profile=digest(prev.DEST / "profile.json"),
        base=digest(prev.OUT / "scale.json"),
        checkpoints={k: digest(DEST / (k + ".npz")) for k in (*NAMES, "laser")},
    )


def run():
    previous.refined()
    meta = dict(
        splits=split_check(),
        input=fingerprints(),
        fitter=digest(Path(__file__)),
        training=digest(DEST / "teaching.json"),
        validation={},
    )
    z = photos()
    for k in ("control", "photo", "measured"):
        meta["validation"][k], meta[k] = learn(k, measured() if k == "measured" else z)
    write(DEST / "model.json", meta)


if __name__ == "__main__":
    run()
