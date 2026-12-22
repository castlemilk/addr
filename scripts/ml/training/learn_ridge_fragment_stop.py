"""Train and validate fragment-supported finite stops on separate original aerials."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import ridge_fragment_stop as model
from . import learn_ridge_end_wall as utils

core, d, old, fit = utils.core, utils.d, utils.old, utils.fit


def extract(job):
    (split, row, b, marks), cached = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    frame = core.parent.Frame(im, roof, g)
    rng = np.random.default_rng(old.trials.seed("ordered-stop/" + split + "/" + row["id"]))
    # Independent stream avoids changing the frozen sample sequence.
    pair_rng = np.random.default_rng(old.trials.seed("fragment-stops/" + split + "/" + row["id"]))
    arr = []
    cases = []
    remain = iter(cached["samples"]) if cached is not None else None
    clk = next(remain, None) if remain is not None else None
    for lines, slot, members, truth, end, mode in fit.fit.example_paths(frame, b, marks, rng):
        if remain is None:
            z = core.evidence(frame, lines, slot, end, members)
            if z is None:
                continue
        else:
            if clk is None or (slot, end, mode) != (clk["slot"], clk["end"], clk["mode"]):
                continue
            if (
                np.linalg.norm(core.parent.geom.base.path(lines[slot])[end] * g - clk["points"][0])
                > 1e-4
            ):
                continue
            z, _ = fit.pick.unpack(clk)
            clk = next(remain, None)
        target = None if truth is None else truth[int(np.argmax(truth @ z.outward))]
        opts = model.observations(frame, lines, slot, z)
        cases.append([[j, x.tolist()] for j, x in opts])
        groups = [(opts, 1.0 if mode == "native" else 0.60)]
        if split == "train" and mode != "native" and target is not None:
            # Simulate a second partially overlapping extraction of the same
            # surveyed crest and neighbouring parallel texture at variable offsets.
            u = z.outward
            n = core.parent.geom.normal(u)
            opposite = truth[int(np.argmin(truth @ u))]
            length = (target - opposite) @ u
            sg = np.array(
                [
                    opposite + pair_rng.uniform(0.03, 0.52) * length * u,
                    target - pair_rng.uniform(-0.35, min(2.6, 0.6 * length)) * u,
                ]
            )
            sg += (
                pair_rng.normal(0, 0.16, size=(2, 1)) * n
                + pair_rng.choice([0.0, 0.0, 0.0, 0.55, 1.1]) * n
            )
            more = lines + [dict(kind="ridge", points=(sg / g).tolist(), score=0.72)]
            groups.append((model.observations(frame, more, slot, z), 0.47))
        for choices, weight in groups:
            for j, x in choices:
                y = target is not None and np.linalg.norm(z.points[j] - target) <= 0.5
                arr.append((x, y, weight / max(1, len(choices))))
    if remain is not None and len(cases) != len(cached["samples"]):
        raise ValueError("Different fragment samples")
    return row["id"], cases, arr


def run(split):
    jobs = fit.fit.training_jobs(split)
    meta = (
        {r["id"]: r for r in old.corpus.records(d.WORK / "dev-choices.jsonl")}
        if split == "dev"
        else {}
    )
    with ProcessPoolExecutor(6 if split == "train" else 4) as workers:
        parts = list(workers.map(extract, [(j, meta.get(j[1]["id"])) for j in jobs], chunksize=3))
    if split == "dev":
        old.corpus.jsonl(
            d.WORK / "dev-fragments.jsonl", [dict(id=uid, samples=o) for uid, o, _ in parts]
        )
        print("dev", len(parts), flush=True)
        return
    arr = [a for _, _, rs in parts for a in rs]
    x = np.stack([a[0] for a in arr])
    y = np.array([a[1] for a in arr])
    w = np.array([a[2] for a in arr])
    w *= len(w) / w.sum()
    h = HistGradientBoostingClassifier(
        max_iter=115,
        max_depth=4,
        max_leaf_nodes=12,
        min_samples_leaf=15,
        learning_rate=0.065,
        l2_regularization=2.8,
        random_state=2419,
        early_stopping=False,
    ).fit(x, y, sample_weight=w)
    weights = fit.fit.previous.prior.trees.export(h)
    if not np.allclose(
        core.parent.endpoint_score(weights, x[::4]), h.decision_function(x[::4]), atol=1e-8
    ):
        raise ValueError("Fragment weights failed replay")
    f = model.OUT / "fragments.npz"
    np.savez_compressed(f, **weights)
    old.corpus.save(
        model.OUT / "fragments.json",
        dict(
            geometry=model.signature(),
            weights=fit.sha(f),
            program=fit.sha(Path(__file__)),
            source=fit.sha(d.WORK / "train-baseline.jsonl"),
            roofs=len(parts),
            samples=len(y),
            positive=int(y.sum()),
        ),
    )
    print(len(parts), len(y), int(y.sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "dev"))
    run(p.parse_args().split)
