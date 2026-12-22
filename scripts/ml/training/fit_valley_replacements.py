"""Fit a comparison of the current valley and its replacement before opening fresh survey answers."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import pitch_junction_evidence as evidence
from .. import pitch_junction_spans as spans
from .. import roof_line_field as field
from .. import valley_span_replacement as swap
from .. import wing_valley_spans as wing
from . import bench_pitch_junctions as trial
from . import bench_roof_line_field as bench
from . import drainage_roof_samples as aerial
from . import verify_pitch_junctions as verify
from .pitch_junction_data import OUT, WORK
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write
from .train_stepped_roof import table
from .valley_span_metrics import measure


def samples(job):
    group, r = job
    cv2.setNumThreads(1)
    uid, g = r["id"], r["g"]
    folder = aerial.WORK / group
    im, views = aerial.photographs(folder, r)
    graph = folder / "graphs" / (uid + ".json")
    base = read(bench.WORK / "before" / group / (uid + ".json"))
    assert digest(graph) == base["eave"] and base["photo"] == r["photo"]
    roof = shell(read(graph))
    core = base["lines"]
    if group in ("fit", "rankfit"):
        wide = field.additions(im, roof, g, core)
    else:
        wide = trial.wider(group)[uid]["lines"][len(core) :]
    card = read(evidence.CARD)
    session, ranker = trial.trial()
    pool = spans.pool(session, ranker, im, roof, g)
    rows, x = evidence.evidence(im, views, roof, g, core, wide, pool)
    ranked = evidence.scored(
        rows, x, field.segment_heads(evidence.CARD.with_suffix(".npz"), card["selector"])
    )
    branch = wing.offers(im, views, roof, g, core + wide)
    keep, add, _ = evidence.complete(core, wide, ranked, branch, g, card, review=False)
    pre = core + keep + add
    opts = swap.alternatives(pre, ranked + branch, g, limit=5)
    x = swap.paired_features(im, views, roof, g, pre, opts, session)
    if group in ("fit", "rankfit"):
        ref = bench.truth(r, verify.answers(group)[uid])["valley"]
        old = measure(ref, trial.metric_lines(pre, "valley", g))
        before = set(old["matches"])
        y = []
        for o in opts:
            after = swap.apply(pre, [o], g, 0, 0)
            m = measure(ref, trial.metric_lines(after, "valley", g))
            found = set(m["matches"])
            y.append(
                not (before - found)
                and (
                    bool(found - before)
                    or (
                        m["coveredM"] > old["coveredM"] + 0.65
                        and len(m["whole"]) >= len(old["whole"])
                    )
                    or (len(m["whole"]) > len(old["whole"]) and m["coveredM"] >= old["coveredM"])
                )
            )
        p = WORK / "swap-fit" / (uid + ".npz")
        p.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(p, x=x, y=np.array(y, bool))
        return uid, len(opts)
    head = field.segment_heads(
        evidence.CARD.with_suffix(".swap.npz"), read(OUT / "swap-training.json")["weights"]
    )["valley"]
    return uid, dict(prior=pre, options=swap.classify(opts, x, head))


def train():
    jobs = bench.jobs(["fit", "rankfit"])
    bench.parallel(samples, jobs)
    xs, ys, ws = [], [], []
    for _, r in jobs:
        with np.load(WORK / "swap-fit" / (r["id"] + ".npz")) as data:
            if len(data["y"]):
                xs.append(data["x"])
                ys.append(data["y"])
                ws.extend([1 / np.sqrt(len(data["y"]))] * len(data["y"]))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.asarray(ws)
    for c in (True, False):
        w[y == c] *= len(y) / (2 * w[y == c].sum())
    clf = HistGradientBoostingClassifier(
        random_state=4151,
        max_iter=90,
        max_depth=3,
        max_leaf_nodes=8,
        min_samples_leaf=18,
        learning_rate=0.055,
        l2_regularization=7,
        early_stopping=False,
    )
    clf.fit(x, y, sample_weight=w)
    p = evidence.CARD.with_suffix(".swap.npz")
    np.savez_compressed(p, **{"valley_" + k: v for k, v in table(clf, x, 3).items()})
    write(
        OUT / "swap-training.json",
        dict(
            roofs=len(jobs),
            roofsWithAlternatives=len(xs),
            alternatives=len(y),
            improvements=int(y.sum()),
            weights=digest(p),
        ),
    )


def calibrate():
    group = "calibrate"
    jobs = bench.jobs([group])
    cases = dict(bench.parallel(samples, jobs))
    levels = [0.5, 0.60, 0.70, 0.76, 0.82, 0.86, 0.90, 0.92, 0.94, 0.96, 0.98, 1.000001]
    tally = np.zeros((len(levels), 5))
    for _, r in jobs:
        uid, g = r["id"], r["g"]
        c = cases[uid]
        ref = bench.truth(r, verify.answers(group)[uid])["valley"]
        pre = measure(ref, trial.metric_lines(c["prior"], "valley", g))
        before = set(pre["matches"])
        for i, t in enumerate(levels):
            out = swap.approved(c["prior"], c["options"], g, t)
            m = measure(ref, trial.metric_lines(out, "valley", g))
            found = set(m["matches"])
            tally[i] += [
                len(found) - len(before),
                len(before - found),
                m["coveredM"] - pre["coveredM"],
                len(m["whole"]) - len(pre["whole"]),
                sum(a is not b for a, b in zip(out, c["prior"], strict=True)),
            ]
    gain, lost, metres, full, changed = tally.T
    valid = (gain >= 0) & (metres >= 0) & (full >= 0) & (lost <= 1 + gain * 0.35)
    merit = np.where(valid, 6 * gain + metres + full - 3 * lost - 0.08 * changed, -1e4)
    idx = len(levels) - 1 - int(np.argmax(merit[::-1]))
    write(
        OUT / "swap-calibration.json",
        dict(
            roofs=len(jobs),
            levels=levels,
            grid=tally.round(4).tolist(),
            threshold=levels[idx],
            selected=tally[idx].round(4).tolist(),
        ),
    )
    card = read(evidence.CARD)
    card.update(
        engine=digest(Path(evidence.__file__)),
        swapEngine=digest(Path(swap.__file__)),
        swapWeights=read(OUT / "swap-training.json")["weights"],
        swapThreshold=levels[idx],
        swapTraining=digest(OUT / "swap-training.json"),
        swapCalibration=digest(OUT / "swap-calibration.json"),
    )
    write(evidence.CARD, card)
    print("Pairwise replacements", levels[idx], tally[idx], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("train", "calibrate"))
    {"train": train, "calibrate": calibrate}[cli.parse_args().stage]()
