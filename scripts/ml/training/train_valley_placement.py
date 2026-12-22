"""Learn trough placement from aerial seams and two distinct laser surveys of fitting roofs."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_trough_evidence as evidence
from ..scene_training import atomic_json
from . import local_valley_review as logistic
from . import roof_return_judge as later_survey
from . import survey_valley_continuity as continuity
from . import train_surveyed_endpoints as fitting
from . import valley_placement_roofs as panel
from .prepare_parallel_folds import compressed, saved

WEIGHTS = evidence.surfaces.base.REGISTRATION.with_name("valley-placement-weights-v28.json")
EXAMPLES = panel.OUT / "training-examples.json.gz"


def examples(uid):
    cv2.setNumThreads(1)
    group, r = fitting.selection()[uid]
    ds = fitting.data if group == "new" else fitting.data.src
    im, roof, g, b, orig = ds.inputs(uid) if group == "new" else ds.inputs(uid, original=True)
    source = fitting.data.src.last
    early = source.raw.points(uid, b, g, register=ds.EARLY)
    late = source.verification.points(
        uid, b, g, register=ds.TRAIN_LATE if group == "new" else ds.LATE
    )
    judge = later_survey.Judge(late, g)
    f = evidence.Frame(im, roof, g, early, orig)
    rows = []
    seen = set()

    def add(kind, p):
        key = tuple(np.round(sorted(map(tuple, p)), 2).flat)
        if key in seen:
            return
        seen.add(key)
        label = judge.profile(p)
        if label < 0 or (label == 3 and not continuity.continuous_trough(late, p)):
            return
        optical = evidence.optical_features(f, p)
        x = evidence.physical_features(f, p) if f.planes else None
        rows.append(
            dict(
                source=kind,
                label=int(label),
                optical=optical.round(6).tolist(),
                physical=x.round(6).tolist() if x is not None else None,
            )
        )

    if f.planes:
        for p in evidence.tracks(f):
            add("surface", p)
            for offset in (-0.82, 0.82):
                add("parallel", p + offset * evidence.normal(evidence.unit(p)[0]))
    for p in sorted(evidence.photo_candidates(f), key=lambda q: -evidence.unit(q)[1])[:65]:
        add("image", p)
    validation = (
        int(fitting.data.previous.order("calibrate-endpoint/" + r["tile"])[:5], 16) % 4 == 0
    )
    return dict(id=uid, tile=r["tile"], validation=validation, samples=rows)


def fit(records, mode):
    source = [
        [
            r
            for r in case["samples"]
            if r[mode] is not None and (mode == "physical" or r["source"] == "image")
        ]
        for case in records
    ]
    sets = []
    for validation in (False, True):
        subset = [
            s
            for rows, c in zip(source, records, strict=True)
            if c["validation"] == validation
            for s in rows
        ]
        sets.append(
            (np.asarray([s[mode] for s in subset]), np.asarray([s["label"] == 3 for s in subset]))
        )
    (x, y), (vx, vy) = sets
    # Stronger regularisation on the image-only features limits isolated high scores on metal roofs.
    if mode == "physical":
        filtered = [
            {**r, "samples": [[v["source"], v["label"], v[mode]] for v in samples]}
            for r, samples in zip(records, source, strict=True)
        ]
        return fitting.fit(filtered, "valley")
    w = logistic.fit(x, y)
    from scipy.special import expit

    beta = np.asarray(w["weights"])
    pred = expit(((vx - w["mean"]) / w["scale"]) @ beta[1:] + beta[0])
    levels = {}
    for name, precision in (("automatic", 0.92), ("review", 0.80)):
        acceptable = []
        for cutoff in np.arange(0.50, 0.997, 0.005):
            mask = pred >= cutoff
            tp = int(vy[mask].sum())
            fp = int(mask.sum()) - tp
            if tp >= 5 and tp / (tp + fp) >= precision:
                acceptable.append((tp, -fp, -cutoff))
        tp, fp, cutoff = max(acceptable) if acceptable else (0, 0, -1.01)
        levels[name] = dict(threshold=round(float(-cutoff), 3), matched=tp, false=-fp)
    return dict(
        mean=w["mean"],
        scale=w["scale"],
        coef=beta[1:].tolist(),
        bias=float(beta[0]),
        thresholds=levels,
        trainPos=int(y.sum()),
        trainNeg=int((~y).sum()),
        calibrationPos=int(vy.sum()),
    )


def train():
    panel.OUT.mkdir(parents=True, exist_ok=True)
    if EXAMPLES.is_file():
        rows = saved(EXAMPLES)
    else:
        with ProcessPoolExecutor(7) as pool:
            rows = list(pool.map(examples, sorted(fitting.selection()), chunksize=2))
        compressed(EXAMPLES, rows)
    if {r["id"] for r in rows} != fitting.selection().keys() or {r["tile"] for r in rows} & {
        r["tile"] for r in panel.roster()[1].values()
    }:
        raise ValueError("Valley training intersects the confirmation sample")
    learned = dict(
        physical=fit(rows, "physical"),
        optical=fit(rows, "optical"),
        features=list(evidence.FEATURES),
        opticalFeatures=list(evidence.PHOTO_FEATURES),
        samples=panel.source.digest(EXAMPLES),
        extractor=panel.source.digest(evidence.__file__),
        trainer=panel.source.digest(__file__),
        fittingFlights=[
            panel.source.digest(fitting.data.TRAIN_LATE),
            panel.source.digest(fitting.data.src.LATE),
        ],
    )
    if WEIGHTS.exists() and panel.source.read(WEIGHTS) != learned:
        raise ValueError("Frozen valley weights changed")
    atomic_json(WEIGHTS, learned)
    for k in ("physical", "optical"):
        print(
            k,
            {n: v for n, v in learned[k].items() if n not in ("mean", "scale", "bias", "coef")},
            flush=True,
        )


if __name__ == "__main__":
    train()
