"""Train a separate physical verifier on surveyed lines, endpoint variations and false branches."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import missing_valley_release as release
from ..scene_training import atomic_json
from . import evaluate_missing_valleys as bench
from . import fit_missing_valleys as fit
from .prepare_parallel_folds import compressed, saved

raw = release.raw
roster = fit.roster
OUT = roster.OUT
EVAL = ("confirmation", "human", "fresh")


def paths(a, t):
    stem = roster.WORK / "physical" / (a + "-" + t)
    return stem.with_suffix(".json.gz"), stem.with_suffix(".npz")


def prepared():
    return [
        raw.edge.digest(p)
        for p in (raw.__file__, raw.field.__file__, raw.NETWORK, release.evidence.__file__)
    ]


def teaching_lines(truth, rng):
    """Sample measured geometry and realistic endpoint/offset errors in ground metres."""
    examples = []
    for p in truth:
        center = p.mean(0)
        d = p[1] - p[0]
        ll = np.linalg.norm(d)
        if ll < 0.05:
            continue
        u = d / ll
        n = np.array([-u[1], u[0]])
        examples.append(p)
        # Include short, interior and edge-to-junction branches even if the detector
        # did not propose them. Side-shifted copies supply hard photographic negatives.
        for i in range(10):
            near = i < 5
            angle = np.deg2rad(
                rng.uniform(-6, 6) if near else rng.choice([-1, 1]) * rng.uniform(5, 26)
            )
            unit = np.cos(angle) * u + np.sin(angle) * n
            pos = center + n * (
                rng.uniform(-0.21, 0.21) if near else rng.choice([-1, 1]) * rng.uniform(0.32, 1.45)
            )
            pos += u * rng.uniform(-0.19, 0.19)
            half = unit * ll / 2 * rng.uniform(*((0.83, 1.15) if near else (0.65, 1.35)))
            examples.append(np.stack([pos - half, pos + half]))
    return np.array(examples).reshape(-1, 2, 2)


def build(job):
    area, t = job
    evaluate = area in EVAL
    if evaluate:
        original = saved(bench.options_paths(*job)[0])["roofs"]
        frames = ((uid, im, roof, g, None) for uid, im, roof, g in fit.data.frames(*job))
    else:
        original = saved(fit.paths(*job)[0])["rows"]
        frames = fit.data.references(*job)
    records = {r["id"]: r for r in original}
    parents = fit.data.base(*job)
    opts_by = []
    features = []
    labs = []
    weights = []
    extra_x = []
    extra_y = []
    for uid, im, roof, g, truth in frames:
        before = parents[uid]
        if roster.old.run.batch.fingerprint(im, roof, g) != before["input"]:
            raise ValueError("Image and footprint registration changed")
        original = records[uid]["options"]
        opts = [
            *original,
            *release.evidence.extra(roof, g, before["base"], original, before["candidates"]),
        ]
        p = np.array([q["points"] for q in opts]).reshape(-1, 2, 2)
        context = release.evidence.scratch(im, roof, g)
        x = release.evidence.features(im, roof, g, before["base"], p, context)
        if len(x):
            features.append(x)
        opts_by.append(dict(id=uid, input=before["input"], options=opts, original=len(original)))
        if area in fit.SCORERS:
            rate = fit.geometry.agreement(truth, p * g)
            score = rate.max(0, initial=0)
            w = np.full(len(p), 1 / max(1, len(p) / 80) ** 0.4)
            if len(truth):
                j = rate.argmax(0)
                for i in range(len(truth)):
                    pos = (j == i) & (score > 0)
                    w[pos] /= max(1, pos.sum() / 3) ** 0.6
            labs.append(np.stack([score > 0, score >= 0.9], 1))
            weights.append(w)
            rng = np.random.default_rng(int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16))
            injected = teaching_lines(truth, rng)
            if len(injected):
                teach = release.evidence.features(
                    im, roof, g, before["base"], injected / g, context
                )
                target = fit.geometry.agreement(truth, injected).max(0, initial=0)
                extra_x.append(teach)
                extra_y.append(np.stack([target > 0, target >= 0.9], 1))
    path, nz = paths(*job)
    compressed(path, dict(version=prepared(), roofs=opts_by))
    xx = np.concatenate(features) if features else np.empty((0, 0), np.float32)
    kwargs = {}
    if area in fit.SCORERS:
        kwargs = dict(
            y=np.concatenate(labs),
            w=np.concatenate(weights),
            extra=np.concatenate(extra_x) if extra_x else np.empty((0, xx.shape[1]), np.float32),
            extra_y=np.concatenate(extra_y) if extra_y else np.empty((0, 2), bool),
        )
    np.savez_compressed(nz, x=xx, **kwargs)
    print("Verified samples", job, len(opts_by), len(xx), sum(map(len, extra_x)), flush=True)


def fit_proof():
    x = []
    y = []
    w = []
    injected_count = 0
    for a in fit.SCORERS:
        for j in fit.data.jobs(a):
            p, z = paths(*j)
            if saved(p)["version"] != prepared():
                raise ValueError("Physical feature distribution changed")
            with np.load(z, allow_pickle=False) as f:
                x.extend([f["x"], f["extra"]])
                y.extend([f["y"], f["extra_y"]])
                # Perturbations share a single measured parent. Keep real prospective
                # false positives in their observed frequency distribution.
                w.extend([f["w"], np.full(len(f["extra"]), 0.35)])
                injected_count += len(f["extra"])
    x, y, w = np.concatenate(x), np.concatenate(y), np.concatenate(w)
    weights = {}
    for j, key in enumerate(("valley", "span")):
        pos = y[:, j]
        balance = np.sqrt(w[~pos].sum() / w[pos].sum())
        ww = w * np.where(pos, balance, 1)
        for mine in (False, True):
            clf = HistGradientBoostingClassifier(
                max_iter=120 if mine else 70,
                max_leaf_nodes=19,
                min_samples_leaf=25,
                l2_regularization=8,
                learning_rate=0.07,
                early_stopping=False,
                random_state=3732 + j,
            )
            with threadpool_limits(limits=3):
                clf.fit(x, pos, sample_weight=ww)
                if not mine:
                    prob = clf.predict_proba(x)[:, 1]
                    ww *= np.where(pos, 1, 1 + 2 * prob)
                else:
                    head = fit.export(clf)
                    if not np.allclose(
                        release.edge.probabilities(x[::121], head),
                        clf.predict_proba(x[::121])[:, 1],
                        atol=1e-6,
                    ):
                        raise ValueError("Physical verifier did not export exactly")
        weights.update({key + "_" + k: v for k, v in head.items()})
    fit.save_arrays(release.WEIGHTS, **weights)
    atomic_json(
        OUT / "evidence-fit.json",
        dict(
            injected=injected_count,
            physicalSamples=len(x),
            positiveOptions=y.sum(0).tolist(),
            weights=release.edge.digest(release.WEIGHTS),
            trainingRoofs=roster.old.earlier.read(OUT / "ranker-fit.json")["trainingRoofs"],
        ),
    )
    print("Fitted physical verifier", len(x), injected_count, y.sum(0).tolist(), flush=True)


def predictions(job, evaluate=False):
    p, z = paths(*job)
    doc = saved(p)
    if doc["version"] != prepared():
        raise ValueError("Physical evidence no longer matches model")
    old, nz = bench.options_paths(*job) if evaluate else fit.paths(*job)
    prior = saved(old)["roofs" if evaluate else "rows"]
    with np.load(z) as f, np.load(release.WEIGHTS) as weights:
        proof = release.evidence_scores(f["x"], dict(weights))
    with np.load(nz) as f, np.load(raw.WEIGHTS) as weights:
        detector = raw.confidence(f["x"], dict(weights))
    orig_d = np.split(detector, np.cumsum([len(q["options"]) for q in prior])[:-1])
    physical_p = np.split(proof, np.cumsum([len(q["options"]) for q in doc["roofs"]])[:-1])
    results = {}
    for o, q, d, v in zip(prior, doc["roofs"], orig_d, physical_p, strict=True):
        if o["id"] != q["id"] or q["options"][: len(d)] != o["options"]:
            raise ValueError("Candidate geometry changed")
        results[q["id"]] = (q, np.r_[d, np.full(len(v) - len(d), np.nan)], v)
    return results


def calibrate():
    rows = []
    blocks = []
    for job in fit.data.jobs("calibration"):
        source = saved(fit.paths(*job)[0])["rows"]
        pred = predictions(job)
        for row in source:
            record, d, v = pred[row["id"]]
            rows.append({**row, "options": record["options"]})
            blocks.append((d, v))
    base = [fit.measure(r["truth"], r["base"]) for r in rows]
    trials = []
    cache = {}
    for k in (0, 0.35, 0.65, 0.85, 1.0):
        conf = [release.mix(d, v, k) for d, v in blocks]
        for th in np.arange(0.10, 0.951, 0.015):
            per = {r["tile"]: np.zeros(7) for r in rows}
            for i, (r, s) in enumerate(zip(rows, conf, strict=True)):
                take = tuple(raw.select(r["options"], s, r["g"], th))
                if not take:
                    continue
                if (i, take) not in cache:
                    points = (np.array([r["options"][u]["points"] for u in take]) * r["g"]).tolist()
                    cache[i, take] = fit.geometry.metric.delta(
                        base[i], fit.measure(r["truth"], r["base"] + points)
                    )
                per[r["tile"]] += cache[i, take]
            hit, fp, whole, ends, covered, extra, lost = sum(per.values())
            trials.append(
                dict(
                    power=k,
                    threshold=round(float(th), 5),
                    hits=int(hit),
                    false=int(fp),
                    full=int(whole),
                    bothEnds=int(ends),
                    length=round(covered, 4),
                    unsupported=round(extra, 4),
                    lost=int(lost),
                    byTile={t: v.tolist() for t, v in per.items()},
                )
            )
    usable = [
        q
        for q in trials
        if q["hits"] >= 3 and q["full"] >= 1 and all(v[0] > 0 for v in q["byTile"].values())
    ]
    if not usable:
        usable = [q for q in trials if q["hits"] >= 1]
    peak = max(q["hits"] for q in usable)
    viable = [q for q in usable if q["hits"] >= max(1, np.ceil(peak * 0.22))]
    budget = next(
        k
        for k in (0.5, 1, 1.5, 2, 3, 5, 10, 1000)
        if any(q["false"] <= k * q["hits"] for q in viable)
    )
    best = max(
        (q for q in viable if q["false"] <= budget * q["hits"]),
        key=lambda q: (
            2 * q["hits"]
            + q["full"]
            + 0.10 * q["length"]
            - 1.0 * q["false"]
            - 0.025 * q["unsupported"],
            q["threshold"],
        ),
    )
    card = dict(
        version=release.VERSION,
        code=raw.edge.digest(release.__file__),
        evidenceCode=raw.edge.digest(release.evidence.__file__),
        detectorCard=raw.edge.digest(raw.CARD),
        weights=raw.edge.digest(release.WEIGHTS),
        limit=6,
        threshold=best["threshold"],
        evidencePower=best["power"],
    )
    atomic_json(
        OUT / "evidence-calibration.json",
        dict(
            roofs=len(rows),
            selected=best,
            allTrials=trials,
            model=card,
            rawCalibration=raw.edge.digest(OUT / "calibration.json"),
            evidenceFit=raw.edge.digest(OUT / "evidence-fit.json"),
        ),
    )
    print("CALIBRATED", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit", "calibrate"))
    p.add_argument("--areas", nargs="+", default=[*fit.SCORERS, "calibration", *EVAL])
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("Trial already sealed")
    if a.stage == "prepare":
        with ProcessPoolExecutor(a.workers, initializer=roster.old.run.train.dev.init) as pool:
            list(pool.map(build, [j for v in a.areas for j in fit.data.jobs(v)]))
    else:
        if a.stage == "fit":
            fit_proof()
        calibrate()
