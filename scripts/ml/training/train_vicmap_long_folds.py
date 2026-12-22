"""Learn native fold type and endpoint agreement from geographically separated Vicmap roofs."""

import argparse
import itertools
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import vicmap_junction_folds as previous
from .. import vicmap_long_folds as model
from . import mooroolbark_vicmap_corpus as corpus
from . import mooroolbark_vicmap_trial as trial
from . import train_vicmap_junction_folds as old
from .audit_vicmap_long_folds import OUT, WORK, prior_file
from .fit_mooroolbark_vicmap import seed


def enrollment():
    rr = {r["id"]: r for r in corpus.records(old.parent("corpus.jsonl"))}
    seen = set()
    roles = {}
    for role in ("fit", "tune", "check"):
        rows = []
        # Source documents are separate; test folds are opened only by the judge.
        for item in (
            a for a in json.loads((OUT / "local-split.json").read_bytes()) if a["role"] == role
        ):
            row = rr[item["id"]]
            if (
                row["id"] in seen
                or item["chipSha256"] != row["chipSha256"]
                or row["split"] != ("train" if role == "fit" else "validation")
                or item["role"] != role
                or item["complete"]
            ):
                raise ValueError("Incorrect local learning split or photo")
            rows.append((role, row))
            seen.add(row["id"])
        roles[role] = rows
    roots, test = old.local_sources()
    roles["earlier"] = [("earlier", rr[r["id"]]) for r in roots]
    roles["human"] = [("human", r) for r in test]
    for left, right in itertools.combinations(roles.values(), 2):

        def identifiers(rows):
            return {
                str(key)
                for _, r in rows
                for key in (
                    r["id"],
                    r["chipSha256"],
                    r["frame"],
                    r["cell"],
                    *[(x, y) for x, y, _ in r["tiles"]],
                )
            }

        if identifiers(left) & identifiers(right):
            raise ValueError("Roles share a roof, image, map cell or native tile")
    return roles


@lru_cache(maxsize=4)
def marks(role):
    if role == "earlier":
        return {r["id"]: r["strokes"] for r in old.local_sources()[0]}
    docs = json.loads((OUT / ("vicmap-" + role + "-traces.json")).read_bytes())["roofs"]
    return {r["id"]: r["lines"] for r in docs}


def local_marks(role, row):
    roof = Polygon(row["rings"][0], row["rings"][1:])
    out = []
    for m in marks(role)[row["id"]]:
        line = LineString(m["points"])
        inside = line.intersection(roof).length / max(1e-10, line.length)
        if line.length * row["g"] >= 0.60 and inside >= 0.72:
            out.append(m)
    return out


def swiss_roster():
    jobs = old.roster()
    out = []
    for role in ("survey", "new-survey", "tune", "confirm"):
        group = [
            r
            for typ, r in jobs
            if typ == role and "source" in r and r["source"] == "Swiss roof survey"
        ]
        ordered = sorted(group, key=lambda r: seed("long-crease/" + r["id"]))
        if role == "survey":
            for family in ("mixed", "pitched", "low"):
                out.extend([("ch-train", r) for r in ordered if r["roofFamily"] == family][:33])
        elif role == "new-survey":
            out.extend([("ch-extra", r) for r in ordered[:66]])
        elif role == "tune":
            out.extend([("ch-tune", r) for r in ordered])
        else:
            out.extend([("ch-check", r) for r in ordered])
    if {r["spatialGroup"] for k, r in out if k in ("ch-extra", "ch-train")} & {
        r["spatialGroup"] for k, r in out if k in ("ch-tune", "ch-check")
    }:
        raise ValueError("Swiss development regions overlap")
    return out


@lru_cache(maxsize=1)
def base_head():
    return dict(np.load(prior_file("replay-only-weights.npz"), allow_pickle=False))


def observation(role, row):
    local = not role.startswith("ch-")
    stage = {
        "ch-train": "survey",
        "ch-extra": "new-survey",
        "ch-tune": "tune",
        "ch-check": "confirm",
    }.get(role, "test" if role == "human" else "weak")
    data = old.geometry(stage, row)
    if data is None:
        return None
    obs, legacy, prior, _, g, family = data
    if local:
        photo = trial.image(row)
        roof = Polygon(row["rings"][0], row["rings"][1:])
        raw = json.loads((corpus.WORK / "baseline" / (row["id"] + ".json")).read_bytes())
        route = raw["routing"].get("branch", family)
    else:
        photo = trial.survey_image(row)
        roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
        route = family
        raw = (
            {"attachments": []}
            if role == "ch-extra"
            else trial.survey_baseline(
                row,
                photo,
                roof,
                "seam-training-swiss" if role == "ch-train" else "calibration-swiss",
            )
        )
    optics = model.NativeCreases(photo, roof, g, obs, prior, raw["attachments"])
    extra = model.pack_paths(np.concatenate((legacy[len(prior) :], optics.new)), g)
    paths = np.concatenate((old.native_lines(prior), extra))
    n = len(paths)
    labels = []
    if role in ("earlier", "fit", "tune"):
        labels = local_marks(role, row)
    if not local and role != "ch-check":
        labels = [m for m in row["internalLines"] if m["kind"] in model.KINDS]
    ref = old.native_lines(labels)
    kinds = np.array(
        [0 if m["kind"] == "none" else model.KINDS.index(m["kind"]) + 1 for m in labels], int
    )
    if len(ref) and role in ("fit", "earlier", "ch-train", "ch-extra"):
        # Changes in extent supervise only the endpoint target on a known physical crease.
        d = (ref[:, 1] - ref[:, 0])[:, None]
        pieces = [ref]
        for a, b in ((0.10, -0.10), (0.0, -0.48), (0.48, 0), (-0.19, 0.16)):
            pieces.append(ref + d * np.array([a, b])[None, :, None])
        paths = np.concatenate([paths, *pieces])
    feats = []
    for start in range(0, len(paths), 128):
        batch = paths[start : start + 128]
        prev = obs.describe(batch)
        po = previous.probabilities(base_head(), prev)
        feats.append(np.column_stack((prev, optics.describe(batch), po)))
    x = np.vstack(feats).astype("float32") if feats else np.empty((0, 0), "float32")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite fold feature")
    return dict(
        x=x, paths=paths, count=n, prior=json.dumps(prior), g=g, route=route, truth=ref, kinds=kinds
    )


def agreement(paths, truth, g):
    """Assign nearby photographic proposals to a marked crease, keeping extent as a separate target."""
    n = len(paths)
    best = np.full(n, -1, int)
    quality = np.zeros(n)
    typescore = np.zeros(n)
    if not n or not len(truth):
        return best, quality, typescore
    vec = paths[:, 1] - paths[:, 0]
    dist = np.linalg.norm(vec, axis=1)
    u = vec / np.maximum(dist[:, None], 1e-8)
    normal = u[:, ::-1] * [-1, 1]
    for j, p in enumerate(truth):
        v = p[1] - p[0]
        length = np.linalg.norm(v)
        cos = abs(u @ v) / max(length, 1e-8)
        delta = p[None] - paths[:, :1]
        perp = np.abs(np.einsum("nid,nd->ni", delta, normal))
        extent = np.einsum("nid,nd->ni", delta, u)
        overlap = np.maximum(0, np.minimum(dist, extent.max(1)) - np.maximum(0, extent.min(1)))
        frac = overlap / np.maximum(dist, length)
        small = overlap / np.maximum(np.minimum(dist, length), 1e-8)
        # The mean offset along the shared span avoids punishing short true fragments twice.
        mid = abs(np.sum((paths.mean(1) - p.mean(0)) * normal, axis=1)) * g
        orientation = np.exp(-0.5 * (np.degrees(np.arccos(np.clip(cos, 0, 1))) / 9.0) ** 2)
        ok = (cos > 0.95) & (mid < 0.70) & (small > 0.56) & (frac > 0.25)
        qual = frac * np.exp(-0.5 * (mid / 0.44) ** 2) * orientation
        replace = ok & (qual > quality)
        best[replace] = j
        quality[replace] = qual[replace]
        typescore[replace] = np.where(
            (cos[replace] >= 0.982) & (perp[replace].mean(1) * g < 0.46) & (frac[replace] >= 0.53),
            1.0,
            0.0,
        )
    return best, quality, typescore


def collect(job):
    role, row = job
    cv2.setNumThreads(1)
    path = WORK / "native" / role / (row["id"] + ".npz")
    fitrole = role in ("fit", "earlier", "tune")
    value = (
        row
        if role.startswith("ch-") and role != "ch-check"
        else {k: v for k, v in row.items() if k != "internalLines"}
    )
    sig = corpus.digest(
        json.dumps(
            [
                role,
                value,
                old.sha(Path(__file__)),
                old.sha(Path(model.__file__)),
                old.sha(prior_file("replay-only-weights.npz")),
                local_marks(role, row) if fitrole else [],
            ],
            sort_keys=True,
        ).encode()
    )
    if path.is_file():
        with np.load(path, allow_pickle=False) as a:
            if str(a["signature"]) == sig:
                return str(path)
    data = observation(role, row)
    if data is None:
        return None
    best, q, y = agreement(data["paths"], data["truth"], data["g"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data, mark=best, quality=q, typed=y, signature=sig)
    return str(path)


def materialize(jobs, workers):
    with ProcessPoolExecutor(workers) as pool:
        files = []
        for i, f in enumerate(pool.map(collect, jobs, chunksize=1), 1):
            if f:
                files.append(Path(f))
            if i % 35 == 0:
                print("Prepared", i, "of", len(jobs), flush=True)
    return files


def samples(files, with_new):
    typed = []
    ends = []
    counts = Counter()
    for f in files:
        role = f.parent.name
        if role not in ("ch-extra", "ch-train", "earlier", "fit") or (
            role == "fit" and not with_new
        ):
            continue
        local = role in ("earlier", "fit")
        rng = np.random.default_rng(seed("agreement/" + f.stem))
        with np.load(f, allow_pickle=False) as a:
            x, match, q, hits, kinds = (a[k] for k in ("x", "mark", "quality", "typed", "kinds"))
        if not len(x):
            continue
        counts[role + "Roofs"] += 1
        counts[role + "Folds"] += np.count_nonzero(kinds)
        counts[role + "ExplicitNonfolds"] += np.count_nonzero(kinds == 0)
        if not local:
            pool = np.flatnonzero(hits == 0)
            i = rng.choice(pool, min(150, len(pool)), replace=False)
            typed.extend((x[j], 0, 20 / max(1, len(i))) for j in i)
        for m, kind in enumerate(kinds):
            ids = np.flatnonzero((match == m) & (hits > 0))
            i = rng.choice(ids, min(28, len(ids)), replace=False)
            mass = (7.5 if local else 1.6) * (1.30 if kind == 3 else 1)
            typed.extend((x[j], int(kind), mass / max(len(i), 1)) for j in i)
            if kind:
                ids = np.flatnonzero(match == m)
                i = rng.choice(ids, min(35, len(ids)), replace=False)
                ends.extend((x[j], q[j], mass / max(1, len(i))) for j in i)

    def arrays(values):
        return tuple(np.asarray(z) for z in zip(*values, strict=True))

    return arrays(typed), arrays(ends), {key: int(value) for key, value in counts.items()}


def export(learner):
    trees = [p.nodes for stage in learner._predictors for p in stage]
    n = max(map(len, trees))
    out = dict(bias=learner._baseline_prediction.reshape(-1), depth=np.array(6))
    for name, key, dt in [
        ("feature", "feature_idx", "int16"),
        ("left", "left", "int16"),
        ("right", "right", "int16"),
        ("threshold", "num_threshold", "float64"),
        ("value", "value", "float64"),
    ]:
        out[name] = np.zeros((len(trees), n), dt)
        for i, t in enumerate(trees):
            a = t[key].astype(dt)
            if name == "feature":
                a[t["is_leaf"] > 0] = -1
            out[name][i, : len(t)] = a
    return out


def endpoint_score(weights, x):
    result = np.full(len(x), weights["bias"][0], float)
    idx = np.arange(len(x))
    for f, t, left, right, value in zip(
        *(weights[n] for n in ("feature", "threshold", "left", "right", "value")), strict=True
    ):
        node = np.zeros(len(x), int)
        for _ in range(int(weights["depth"])):
            col = f[node]
            active = idx[col >= 0]
            if not len(active):
                break
            cur = node[active]
            node[active] = np.where(x[active, col[active]] <= t[cur], left[cur], right[cur])
        result += value[node]
    return result


def fit(files, with_new, target=None):
    type_data, extent_data, stats = samples(files, with_new)
    options = dict(
        learning_rate=0.075,
        max_iter=85,
        max_depth=4,
        max_leaf_nodes=14,
        min_samples_leaf=15,
        l2_regularization=1.8,
        early_stopping=False,
        random_state=5901,
    )
    T = HistGradientBoostingClassifier(**options)
    E = HistGradientBoostingRegressor(**options)
    T.fit(type_data[0], type_data[1], sample_weight=type_data[2])
    E.fit(extent_data[0], extent_data[1], sample_weight=extent_data[2])
    tw, ew = export(T), export(E)
    x = type_data[0][:: max(1, len(type_data[0]) // 150)]
    np.testing.assert_allclose(previous.probabilities(tw, x), T.predict_proba(x), atol=1e-10)
    np.testing.assert_allclose(endpoint_score(ew, x), E.predict(x), atol=1e-10)
    if target is None:
        target = OUT / ("vicmap-weights.npz" if with_new else "control-weights.npz")
    np.savez_compressed(
        target, **{"type_" + k: v for k, v in tw.items()}, **{"end_" + k: v for k, v in ew.items()}
    )
    return dict(
        roles=stats,
        typedExamples=len(type_data[0]),
        endpointExamples=len(extent_data[0]),
        sha256=old.sha(target),
    )


def train(workers):
    local = enrollment()
    jobs = (
        [j for j in swiss_roster() if j[0] != "ch-check"]
        + local["fit"]
        + local["earlier"]
        + local["tune"]
    )
    files = materialize(jobs, workers)
    out = {s: fit(files, s == "vicmap") for s in ("control", "vicmap")}
    roster = {
        k: [f.stem for f in files if f.parent.name == k]
        for k in sorted({f.parent.name for f in files})
    }
    corpus.save(
        OUT / "training.json",
        dict(
            checkpoints=out,
            roofs=roster,
            engine=old.sha(Path(model.__file__)),
            trainer=old.sha(Path(__file__)),
            upstream=old.sha(prior_file("replay-only-weights.npz")),
            fitTraces=old.sha(OUT / "vicmap-fit-traces.json"),
            tuneTraces=old.sha(OUT / "vicmap-tune-traces.json"),
            heldOutLabelsRead=False,
        ),
    )
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    train(p.parse_args().workers)
