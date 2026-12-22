"""Fit a fold selector from independently surveyed roofs and partial Fieldwork AI traces."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import vicmap_fold_support as support
from .. import vicmap_junction_folds as model
from .. import vicmap_seam_candidates as seam
from . import mooroolbark_vicmap_corpus as corpus
from . import mooroolbark_vicmap_trial as trial
from .fieldwork_vicmap_folds import OUT, WORK
from .fieldwork_vicmap_folds import PARENT_RUN as PARENT
from .fit_mooroolbark_vicmap import agreed, seed


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parent(name):
    path = PARENT / name
    if sha(path) != json.loads((PARENT / "manifest.json").read_bytes())["files"][name]:
        raise ValueError("Changed parent archive: " + name)
    return path


@lru_cache(maxsize=1)
def incumbent():
    return json.loads(parent("weights.json").read_bytes())


def local_sources():
    records = corpus.records(parent("corpus.jsonl"))
    test = [r for r in records if r["split"] == "test"]
    photos = {r["chipSha256"] for r in test}
    tiles = {(x, y) for r in test for x, y, _ in r["tiles"]}
    frames = {r["frame"] for r in test}
    cells = {r["cell"] for r in test}
    train = []
    docs = json.loads((OUT / "fieldwork.json").read_bytes())["items"]
    for item in docs:
        row = next(r for r in records if r["id"] == "pfi-" + item["pfi"])
        if (
            row["split"] != "train"
            or row["frame"] in frames
            or row["cell"] in cells
            or row["chipSha256"] in photos
            or any((x, y) in tiles for x, y, _ in row["tiles"])
            or row["chipSha256"] != item["sourceSha256"]
            or item["author"] != "AI"
            or item["foldsComplete"]
            or item["humanTrainingEligible"]
        ):
            raise ValueError("Unverified weak-label source or spatial leakage")
        allowed = [
            m
            for m in item["lines"]
            if m["kind"] in model.KINDS
            and m["confidence"] == "visible"
            and m["component"] != "shared garage"
        ]
        train.append({**row, "strokes": allowed, "fieldworkItem": item["id"]})
    return train, test


def roster():
    card = incumbent()
    train, _ = local_sources()
    old = set(card["seamData"]["swissFit"])
    checkids = set(card["seamData"]["tuning"] + card["seamData"]["confirmation"])
    validation = [
        r for r in corpus.records(corpus.SURVEY / "calibration.jsonl") if r["id"] in checkids
    ]
    banned = {r["spatialGroup"] for r in validation}
    survey = [
        r
        for r in corpus.records(corpus.SURVEY / "train.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] not in banned
        and r["id"] not in checkids
    ]
    selected = [r for r in survey if r["id"] in old]
    # Replay low-relief and simple controls; enrich genuine valley and wing intersections.
    extra = sorted(
        (
            r
            for r in survey
            if r["id"] not in old and any(m["kind"] == "valley" for m in r["internalLines"])
        ),
        key=lambda r: seed("wings/" + r["id"]),
    )[:84]
    tuning = set(card["seamData"]["tuning"])
    return (
        [("survey", r) for r in selected]
        + [("new-survey", r) for r in extra]
        + [("weak", r) for r in train]
        + [("tune" if r["id"] in tuning else "confirm", r) for r in validation]
    )


def native_lines(lines):
    return np.array([[q["points"][0], q["points"][-1]] for q in lines], float).reshape(-1, 2, 2)


def geometry(role, row):
    card = incumbent()
    if role in ("weak", "test"):
        im = trial.image(row)
        g = row["g"]
        roof = Polygon(row["rings"][0], row["rings"][1:])
        path = corpus.WORK / "baseline" / (row["id"] + ".json")
        base = json.loads(path.read_bytes())
        mask = corpus.digest(json.dumps(row["rings"], separators=(",", ":")).encode())
        if base["chip"] != row["chipSha256"] or base["mask"] != mask:
            raise ValueError("Prior used another photo or eave")
        if (
            role == "test"
            and sha(path)
            != json.loads(parent("freeze.json").read_bytes())["predictionSeals"]["swiss"][row["id"]]
        ):
            raise ValueError("Swiss baseline differs from sealed prediction")
    else:
        im = trial.survey_image(row)
        g = row["metresPerPixel"]
        roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
        if not roof.is_valid or roof.area * g * g < 12:
            return None
        if role == "new-survey":
            base = {"lines": [], "attachments": []}
        else:
            base = trial.survey_baseline(
                row, im, roof, "seam-training-swiss" if role == "survey" else "calibration-swiss"
            )
    if not roof.is_valid:
        raise ValueError("Local eave is invalid")
    geometric = support.predict(im, roof, g, base["lines"], base["attachments"], card)
    oldpaths, x = seam.pool(im, roof, g, geometric, base["attachments"], card)
    prior = (
        geometric
        if x is None
        else seam.select(
            geometric,
            oldpaths,
            support.probability(card["seamHead"], x),
            card["seamHead"]["classes"],
            g,
            card["seamPolicy"],
        )
    )
    if role == "test":
        prev = corpus.WORK / "local" / (row["id"] + ".json")
        if (
            sha(prev)
            != json.loads(parent("freeze.json").read_bytes())["predictionSeals"]["local"][row["id"]]
            or json.loads(prev.read_bytes())["lines"] != prior
        ):
            raise ValueError("Previous local drawing is not reproducible")
    obs = model.Observation(im, roof, g, prior, base["attachments"], card["edge"])
    paths = np.concatenate((native_lines(prior), obs.paths))
    return obs, paths, prior, oldpaths, g, base.get("routing", {}).get("family", "unknown")


def match(paths, truth, g):
    result = np.full(len(paths), -1, int)
    for i, p in enumerate(paths):
        hits = np.flatnonzero(agreed(p, truth, g, 0.45))
        if len(hits):
            diff = np.linalg.norm(truth[hits] - p, axis=2).sum(1)
            rev = np.linalg.norm(truth[hits, ::-1] - p, axis=2).sum(1)
            result[i] = hits[np.minimum(diff, rev).argmin()]
    return result


def collect(job):
    role, row = job
    cv2.setNumThreads(1)
    out = WORK / "observations" / role / (row["id"] + ".npz")
    # Inputs to these disposable proposal caches are recorded along with the split.
    fingerprint = corpus.digest(
        json.dumps(
            [
                role,
                row,
                sha(Path(model.__file__)),
                sha(Path(__file__)),
                sha(parent("weights.json")),
                sha(model.field.CARD),
            ],
            sort_keys=True,
        ).encode()
    )
    if out.exists():
        with np.load(out, allow_pickle=False) as data:
            if str(data["fingerprint"]) == fingerprint:
                return str(out)
    data = geometry(role, row)
    if data is None:
        return None
    obs, paths, prior, oldpaths, g, family = data
    count = len(paths)
    marks = (
        []
        if role == "test"
        else [
            m
            for m in (row["strokes"] if role == "weak" else row["internalLines"])
            if m["kind"] in model.KINDS
        ]
    )
    truth = native_lines(marks)
    # Exact examples and small longitudinal trims teach the local optical profile even
    # where the generator missed it. They never enter a validation or inference pool.
    if len(truth) and role in ("weak", "survey", "new-survey"):
        d = (truth[:, 1] - truth[:, 0])[:, None]
        trims = truth + np.array([0.055, -0.055])[None, :, None] * d
        paths = np.concatenate((paths, truth, trims))
    ids = match(paths, truth, g) if role != "test" else np.full(len(paths), -1, int)
    classes = np.array([model.KINDS.index(m["kind"]) + 1 for m in marks], int)
    labels = np.zeros(len(ids), dtype=int)
    valid = ids >= 0
    labels[valid] = classes[ids[valid]]
    feat = (
        np.vstack(
            [
                obs.describe(batch)
                for batch in np.array_split(paths, max(1, (len(paths) + 149) // 150))
                if len(batch)
            ]
        )
        if len(paths)
        else np.empty((0, 0), np.float32)
    )
    if not np.isfinite(feat).all():
        raise ValueError("Nonfinite optical feature")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        x=feat,
        paths=paths,
        oldpaths=oldpaths,
        y=labels,
        mark=ids,
        truth=truth,
        kinds=classes,
        count=count,
        prior=json.dumps(prior),
        family=family,
        g=g,
        fingerprint=fingerprint,
    )
    return str(out)


def materialize(jobs, workers):
    with ProcessPoolExecutor(workers) as pool:
        paths = []
        for i, p in enumerate(pool.map(collect, jobs, chunksize=2), 1):
            if p:
                paths.append(Path(p))
            if i % 60 == 0:
                print(f"Prepared {i}/{len(jobs)} roofs", flush=True)
        return paths


def examples(paths, include_local):
    xs, ys, ws = [], [], []
    counts = Counter()
    for path in paths:
        role = path.parent.name
        if role not in ("weak", "survey", "new-survey") or (role == "weak" and not include_local):
            continue
        with np.load(path, allow_pickle=False) as data:
            x, y, m = data["x"], data["y"], data["mark"]
            truth = data["truth"]
        if not len(x):
            continue
        rng = np.random.default_rng(seed(path.stem))
        selected = []
        mass = []
        # Unmarked areas on a partial local annotation have no negative label.
        if role != "weak":
            candidates = np.flatnonzero(y == 0)
            sample = rng.choice(candidates, min(130, len(candidates)), replace=False)
            selected.extend(sample)
            mass.extend([min(0.7, 22 / max(1, len(sample)))] * len(sample))
        for j in range(len(truth)):
            candidates = np.flatnonzero(m == j)
            if not len(candidates):
                continue
            sample = rng.choice(candidates, min(22, len(candidates)), replace=False)
            selected.extend(sample)
            mass.extend([(4.0 if role == "weak" else 1.4) / len(sample)] * len(sample))
        if selected:
            xs.append(x[selected])
            ys.append(y[selected])
            ws.append(mass)
            counts.update(
                {role + "Roofs": 1, role + "Examples": len(selected), role + "Marks": len(truth)}
            )
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws), dict(counts)


def fit(paths, weak):
    x, y, w, counts = examples(paths, weak)
    learner = HistGradientBoostingClassifier(
        learning_rate=0.085,
        max_iter=80,
        max_leaf_nodes=15,
        max_depth=5,
        l2_regularization=1.2,
        min_samples_leaf=16,
        early_stopping=False,
        random_state=34672,
    ).fit(x, y, sample_weight=w)
    trees = [p.nodes for stage in learner._predictors for p in stage]
    width = max(len(t) for t in trees)
    result = {"bias": learner._baseline_prediction.astype("float64").ravel(), "depth": np.array(6)}
    for name, key, dtype in [
        ("feature", "feature_idx", "int16"),
        ("left", "left", "int16"),
        ("right", "right", "int16"),
        ("threshold", "num_threshold", "float64"),
        ("value", "value", "float64"),
    ]:
        table = np.zeros((len(trees), width), dtype=dtype)
        for i, t in enumerate(trees):
            v = t[key].astype(dtype)
            if name == "feature":
                v[t["is_leaf"] > 0] = -1
            table[i, : len(t)] = v
        result[name] = table
    # Verify exported inference, not just the trainer's in-memory classifier.
    xx = x[:: max(1, len(x) // 195)]
    np.testing.assert_allclose(
        model.probabilities(result, xx), learner.predict_proba(xx), atol=2e-10
    )
    name = "fieldwork" if weak else "replay-only"
    np.savez_compressed(OUT / (name + "-weights.npz"), **result)
    return counts


def prepare(workers):
    jobs = roster()
    paths = materialize(jobs, workers)
    counts = {
        name: fit(paths, weak) for name, weak in [("replay-only", False), ("fieldwork", True)]
    }
    rosters = {
        k: [p.stem for p in paths if p.parent.name == k]
        for k in ("survey", "new-survey", "weak", "tune", "confirm")
    }
    corpus.save(
        OUT / "training.json",
        dict(
            roles=rosters,
            examples=counts,
            features=sha(Path(model.__file__)),
            fieldworkSnapshot=sha(OUT / "fieldwork.json"),
            parent=sha(parent("weights.json")),
            denseField=sha(model.field.CARD.with_suffix(".onnx")),
            weights={n: sha(OUT / (n + "-weights.npz")) for n in counts},
            localSupervision="Only visible in-scope Fieldwork strokes are positive. Unmarked, uncertain and shared-garage folds have no local loss.",
        ),
    )
    print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    prepare(args.workers)
