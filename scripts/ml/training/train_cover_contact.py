"""Train an attachment score and choose the operating point on separate calibration roofs."""

from collections import Counter
from pathlib import Path

import numpy as np
from shapely import from_wkt
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_cover_contact as model
from . import baseline_cover_contact as baseline
from . import collect_cover_contact as profiles
from .reserve_cover_contact import OUT, PIN, bank, data, jobs, parent, read, write
from .train_lower_returns import numeric


def rows(j):
    a = bank.load(j)
    for r, s, m in zip(a, profiles.load(j), parent.images.load(j), strict=True):
        if r["uid"] != s["uid"] or (s["extra"] and j[0] != "fit"):
            raise ValueError("Invalid supervision")
        yield r, list(zip(r["parts"], m, s["x"], strict=True)), s["extra"]


def prior(j):
    d = read(baseline.path(j))
    if d["stamp"] != baseline.stamp(j):
        raise ValueError("Different baseline")
    return d["rows"]


def collect(g):
    if g not in data.DEV:
        raise ValueError("Development only")
    examples = []
    records = []
    info = []
    cases = []
    for j in jobs(g):
        inputs, near, _ = data.inputs(j)
        old = prior(j) if g == "validation" else [None] * len(inputs)
        refs = data.prev.labels(j[1], j[2])
        for (r, opts, extra), a, t, result in zip(rows(j), inputs, refs, old, strict=True):
            uid = a["uid"]
            if uid != t["uid"] or r["uid"] != uid or a["sha"] != r["sha"]:
                raise ValueError("Wrong reference")
            info.append(dict(tile=j[1], uid=uid, sha=a["sha"]))
            start = len(records)
            p = from_wkt(a["p"])
            truth = from_wkt(t["reference"])
            for q, f, x in opts:
                s = parent.last.measure(p, truth, q, data.G, near[uid])
                hit = s["matchedM2"]
                precision = hit / max(0.01, hit + s["excessM2"])
                recall = hit / max(0.01, hit + s["missingM2"])
                examples.append((uid, x, precision, recall, s["neighbour"], False, f["cues"][6]))
                records.append((q, f, x, s))
            if opts:
                cases.append((uid, slice(start, len(records)), result))
            for e in extra:
                examples.append(
                    (uid, e["x"], e["precision"], e["recall"], False, True, e["step"])
                )
    return examples, records, info, cases


def fit(examples, augmented):
    records = [r for r in examples if augmented or not r[5]]
    per = Counter((r[0], r[5]) for r in records)
    x = np.array([r[1] for r in records], "f4")
    precision, recall, neighbour = np.array([r[2:5] for r in records]).T
    attached = (precision >= 0.65) & (recall >= 0.65) & (neighbour == 0)
    target = (0.55 * attached + 0.35 * precision + 0.10 * np.minimum(precision, recall)) * (
        1 - neighbour
    )
    w = np.array([(0.7 if r[5] else 1) / np.sqrt(per[(r[0], r[5])]) for r in records])
    forest = ExtraTreesRegressor(
        n_estimators=256,
        min_samples_leaf=2,
        max_features=0.46,
        max_depth=15,
        n_jobs=3,
        random_state=491,
    )
    forest.fit(x, target, sample_weight=w * (1 + 2 * attached + neighbour))
    weights = numeric(forest)
    np.testing.assert_allclose(forest.predict(x), model.parent.tree_predict(x, weights))
    return weights


def calibrate(values, examples, cases, mode, cut=None):
    selected = []
    for uid, sl, result in cases:
        batch = examples[sl]
        v = values[sl]
        i = model.choice([e[:3] for e in batch], v, result, 0.0 if cut is None else cut, mode)
        if i is not None:
            selected.append((uid, float(v[i]), batch[i][3], batch[i][1]["cues"][6]))
    if cut is None:
        wrong = max([v for _, v, r, _ in selected if r["false"] or r["neighbour"]] + [0.20])
        low = min([v for _, v, r, _ in selected if v > wrong and r["recovered"]] + [1.0])
        cut = (low + wrong) / 2
        # Re-run with the final cutoff because it can affect competing choices.
        return dict(calibrate(values, examples, cases, mode, cut), margin=low - wrong)
    return dict(
        threshold=float(cut),
        drawn=len(selected),
        correct=sum(s["recovered"] for _, _, s, _ in selected),
        false=sum(s["false"] for _, _, s, _ in selected),
        neighbours=sum(s["neighbour"] for _, _, s, _ in selected),
        low=sum(s["recovered"] and d < 3 for _, _, s, d in selected),
        excess=sum(s["excessM2"] for _, _, s, _ in selected),
        matched=sum(s["matchedM2"] for _, _, s, _ in selected),
    )


def train():
    if (OUT / "locked.json").exists():
        raise ValueError("Preserve locked run")
    tr, _, a, _ = collect("fit")
    _, dev, b, cases = collect("validation")
    seen = {k: set() for k in ("ids", "tiles", "photos")}
    for group in (a, b):
        parent.last.base.first.check_split(group, seen)
    base = model.parent.load()
    trials = []
    forests = []
    for augmented in (False, True):
        weights = fit(tr, augmented)
        forests.append(weights)
        v = model.score([r[:3] for r in dev], (base, weights, dict(mix=1.0)))
        for mix in (0.0, 0.35, 0.65, 1.0):
            if not mix and augmented:
                continue
            result = calibrate(mix * v[:, 1] + (1 - mix) * v[:, 0], dev, cases, "contact")
            trials.append(dict(augmented=augmented, mix=mix, **result))
    simple = calibrate(v[:, 0], dev, cases, "relaxed", base[2]["threshold"])
    for r in [simple, *trials]:
        print(r, flush=True)
    options = [
        r
        for r in trials
        if r["augmented"] and r["mix"] and not r["false"] and not r["neighbours"]
    ]
    chosen = max(options, key=lambda v: (v["correct"], v["low"], v["margin"], -v["excess"]))
    print("Candidate", chosen)
    if not chosen["correct"]:
        raise ValueError("No improvement in validation")
    dst = OUT / "contact.npz"
    np.savez_compressed(dst, **forests[1])
    np.savez_compressed(OUT / "unaugmented.npz", **forests[0])
    extra = [r for r in tr if r[5]]
    write(
        OUT / "fit.json",
        dict(
            trials=trials,
            relaxed=simple,
            chosen=chosen,
            parent=PIN,
            weights=bank.digest(dst),
            policy=bank.digest(Path(model.__file__)),
            profiles=bank.digest(Path(model.profiles.__file__)),
            trainer=bank.digest(Path(__file__)),
            fit=len({r["uid"] for r in a}),
            validation=len({r["uid"] for r in b}),
            natural=len(tr) - len(extra),
            positives=sum(min(r[2:4]) >= 0.65 and not r[4] and not r[5] for r in tr),
            neighbourExamples=sum(r[4] for r in tr),
            added=len(extra),
            extraBuildings=len({r[0] for r in extra}),
            lowExamples=sum(r[6] < 3 for r in extra),
            lowBuildings=len({r[0] for r in extra if r[6] < 3}),
            trainingDigest={
                g: [bank.digest(profiles.path(j)) for j in jobs(g)] for g in data.DEV
            },
            **{k: sorted(v) for k, v in seen.items()},
        ),
    )


if __name__ == "__main__":
    train()
