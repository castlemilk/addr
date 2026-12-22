"""Train the returning-eave branch on surveyed development roofs, select on separate calibration roofs."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import pitch_junction_evidence as evidence
from .. import roof_line_field as field
from .. import wing_valley_spans as wing
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import bench_pitch_junctions as trial
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from . import verify_pitch_junctions as verify
from .fit_roof_line_selector import targets
from .pitch_junction_data import OUT, WORK
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write
from .train_stepped_roof import table


def sample(job):
    group, r = job
    cv2.setNumThreads(1)
    uid, g = r["id"], r["g"]
    folder = aerial.WORK / group
    im, views = aerial.photographs(folder, r)
    graph = folder / "graphs" / (uid + ".json")
    base = read(bench.WORK / "before" / group / (uid + ".json"))
    assert digest(graph) == base["eave"] and base["photo"] == r["photo"]
    roof = shell(read(graph))
    if group in ("fit", "rankfit"):
        prior = base["lines"] + field.additions(im, roof, g, base["lines"])
    else:
        prior = trial.wider(group)[uid]["lines"]
    xy, x = wing.observation(im, views, roof, g, prior, trial.trial()[0])
    if group in ("fit", "rankfit"):
        ref = bench.truth(r, verify.answers(group)[uid])["valley"]
        y = targets(xy * g, ref)
        dest = WORK / "wing-fit" / (uid + ".npz")
        dest.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(dest, x=x, y=y)
        return uid, len(x)
    head = field.segment_heads(
        evidence.CARD.with_suffix(".wing.npz"), read(OUT / "wing-training.json")["weights"]
    )["valley"]
    return uid, wing.ranked(xy, x, head)


def train():
    jobs = bench.jobs(["fit", "rankfit"])
    bench.parallel(sample, jobs)
    xs, ys, ws = [], [], []
    for _, r in jobs:
        with np.load(WORK / "wing-fit" / (r["id"] + ".npz")) as data:
            if len(data["y"]):
                xs.append(data["x"])
                ys.append(data["y"])
                ws.extend([1 / np.sqrt(len(data["y"]))] * len(data["y"]))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.array(ws)
    for c in (True, False):
        w[y == c] *= len(y) / (2 * w[y == c].sum())
    clf = HistGradientBoostingClassifier(
        random_state=31079,
        max_iter=130,
        max_depth=4,
        max_leaf_nodes=14,
        min_samples_leaf=28,
        learning_rate=0.065,
        l2_regularization=8,
        early_stopping=False,
    )
    clf.fit(x, y, sample_weight=w)
    path = evidence.CARD.with_suffix(".wing.npz")
    np.savez_compressed(path, **{"valley_" + n: v for n, v in table(clf, x, 4).items()})
    write(
        OUT / "wing-training.json",
        dict(
            roofs=len(jobs),
            roofsWithJunctions=len(xs),
            survivingPairs=len(y),
            surveyMatches=int(y.sum()),
            weights=digest(path),
        ),
    )


def calibrate():
    group = "calibrate"
    jobs = bench.jobs([group])
    cases = read(WORK / "calibrate-evidence.json")
    pools = dict(bench.parallel(sample, jobs))
    policy = read(OUT / "verification-calibration.json")["policy"]
    levels = [
        0.5,
        0.65,
        0.72,
        0.78,
        0.82,
        0.86,
        0.9,
        0.92,
        0.94,
        0.95,
        0.96,
        0.97,
        0.98,
        0.99,
        1.000001,
    ]
    counts = np.zeros((len(levels), 4), int)
    for _, r in jobs:
        uid, g = r["id"], r["g"]
        c = cases[uid]
        keep, add = evidence.resolve(c["core"], c["wide"], c["ranked"], g, policy)
        prior = c["core"] + keep + add
        previous = trial.metric_lines(prior, "valley", g)
        truth = bench.truth(r, verify.answers(group)[uid])["valley"]
        before = dict(line_match_pairs(truth, previous))
        candidates = field.select(pools[uid], {"valley": levels[0]}, g, prior=prior)
        for i, level in enumerate(levels):
            extra = trial.metric_lines([q for q in candidates if q["score"] >= level], "valley", g)
            hits = len(line_match_pairs(truth, previous + extra)) - len(before)
            counts[i] += [hits, len(extra) - hits, int(hits > 0), int(bool(extra))]
    hit, fp, roofs, _ = counts.T
    # Seek a genuine gain at no worse than incumbent valley precision on calibration.
    baseline = read(OUT / "verification-calibration.json")["counts"]["valley"]["baseline"]
    precision = baseline[0] / sum(baseline)
    allowed = (hit / (np.maximum(hit + fp, 1)) >= precision) & (roofs >= 3)
    score = np.where(allowed, hit - 0.45 * fp, -1e3)
    score[-1] = 0
    best = len(levels) - 1 - int(np.argmax(score[::-1]))
    report = dict(
        roofs=len(jobs),
        levels=levels,
        counts=counts.tolist(),
        floor=levels[best],
        increment=counts[best].tolist(),
        incumbentPrecision=precision,
    )
    write(OUT / "wing-calibration.json", report)
    card = read(evidence.CARD)
    card.update(
        engine=digest(Path(evidence.__file__)),
        wingEngine=digest(Path(wing.__file__)),
        wingWeights=read(OUT / "wing-training.json")["weights"],
        wingTraining=digest(OUT / "wing-training.json"),
        wingCalibration=digest(OUT / "wing-calibration.json"),
        wingFloor=levels[best],
    )
    write(evidence.CARD, card)
    print("Junctions", levels[best], counts[best], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("train", "calibrate"))
    {"train": train, "calibrate": calibrate}[cli.parse_args().stage]()
