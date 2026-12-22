"""Measure candidate support on independent tiles before opening any local labels."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from scipy.special import expit
from shapely.geometry import Polygon, shape

from ..roof_interior_valleys import logits
from ..roof_missing_wings import Patch, proposals
from ..roof_patch_support import RoofEvidence, choose, features, maps
from .predict_shadow_eaves import digest, image, read, write
from .train_missing_wings import development, losses, replication
from .train_patch_support import OUT, SEED, WORK, roof_data


def load_net():
    net = RoofEvidence()
    if digest(OUT / "roof.pt") != read(OUT / "pixels.json")["sha256"]:
        raise ValueError("Unexpected pixel checkpoint")
    net.load_state_dict(torch.load(OUT / "roof.pt", map_location="cpu", weights_only=True))
    return net.eval().to(memory_format=torch.channels_last)


def start_worker():
    global extractor, old_model
    from .train_patch_support import PRIOR

    old_model = dict(np.load(PRIOR / "completion.npz"))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    extractor = load_net()


def sample(task):
    group, idx, s = task
    r = s["input"]
    g = r["metresPerPixel"]
    target = shape(s["reference"]["levels"][0]["outline"])
    if not target.is_valid or target.interiors or target.area * g * g < 30:
        return None
    base = target.simplify(0.12 / g)
    rgb = np.asarray(image(r))
    seed = int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16)
    rnd = np.random.default_rng(seed)
    cases = [("complete", base), *losses(base, g, seed)]
    if group == "selection":
        cases.extend(losses(base, g, seed + 1))
    patches = []
    meta = []
    tasks = []
    for trial, (name, p) in enumerate(cases):
        kind = {"complete": 0, "corner": 1, "wing": 2}[name]
        job = idx * 10 + trial
        tasks.append((job, kind))
        missing = base.difference(p)
        for q in proposals(rgb, p, g):
            typ = 1 if q.kind == "corner" else 2
            if group == "selection" and kind and kind != typ:
                continue
            patch = Polygon(q.points)
            covered = patch.intersection(missing).area if kind else 0.0
            union = missing.area + patch.area - covered
            meta.append([job, kind, typ, covered / patch.area, covered / union, patch.area * g * g])
            patches.append(q)
    if not patches:
        return tasks, [], meta
    field = maps(extractor, rgb, g)
    x = features(rgb, g, patches, field)
    if group == "selection":
        # Train with moderate photo registration errors, never alter a test picture.
        shift = rnd.uniform(-1.35, 1.35, size=(1, 2)) / g
        jittered = [Patch(q.kind, q.points + shift, q.ring + shift) for q in patches]
        x = np.vstack([x, features(rgb, g, jittered, field)])
        meta = meta + meta
    else:
        # Score the very same candidates with both checkpoints. A geometric
        # union of nearly coincident edges is not a reliable identifier.
        from ..roof_missing_wings import design

        prev = expit(logits(design(rgb, g, patches), old_model))
        for row, score in zip(meta, prev, strict=True):
            row.append(score)
    return tasks, x, meta


def confirmation():
    from .eave_choice_samples import stream
    from .eave_step_samples import OUT as base
    from .eave_step_samples import SEAL
    from .train_patch_support import split

    roster = split()
    seen = {v: {r[v] for s in roster.values() for r in s} for v in ("tile", "id", "photo")}
    if digest(base / "sources.json") != SEAL:
        raise ValueError("Unexpected test source")
    proof = read(base / "sources.json")
    for key in ("inputs", "labels"):
        if digest(base / (key + ".jsonl.gz")) != proof[key]:
            raise ValueError("Test data drift")
    cases = []
    for r, q in zip(
        stream(base / "inputs.jsonl.gz"), stream(base / "labels.jsonl.gz"), strict=True
    ):
        if (
            q["usage"] != "evaluation-only"
            or r["id"] != q["id"]
            or q["photo"] != r["image"]["sha256"]
        ):
            raise ValueError("Mismatched test photo")
        if any(q[key] in v for key, v in seen.items()):
            raise ValueError("Overlapping test")
        if q["policy"] in ("intact", "separate"):
            cases.append(dict(input=r, reference=q))
    write(OUT / "confirmation-roofs.json", [r["input"]["id"] for r in cases])
    return cases


def extract(groups):
    sources = {}
    with ProcessPoolExecutor(max_workers=6, initializer=start_worker) as pool:
        for group in groups:
            name = {
                "selection": "train",
                "calibration": "validation",
                "survey": "validation",
                "repeat": "repeat",
                "confirmation": "confirmation",
            }[group]
            if name not in sources:
                sources[name] = (
                    confirmation()
                    if name == "confirmation"
                    else replication()
                    if name == "repeat"
                    else development(name)
                )
            data = (
                enumerate(sources[name])
                if name == "confirmation"
                else roof_data(group, sources[name])
            )
            jobs = [(group, i, s) for i, s in data]
            print("starting", group, len(jobs), flush=True)
            xx = []
            meta = []
            tasks = []
            for j, row in enumerate(pool.map(sample, jobs, chunksize=10)):
                if row is None:
                    continue
                tasks.extend(row[0])
                if row[2]:
                    xx.append(row[1])
                    meta.extend(row[2])
                if j % 400 == 399:
                    print(group, j + 1, flush=True)
            x = np.vstack(xx)
            print(group, x.shape, len(tasks), flush=True)
            np.savez(
                WORK / (group + ".npz"),
                x=x,
                t=np.asarray(meta),
                tasks=np.array(tasks),
                pixel=digest(OUT / "roof.pt"),
                manifest=digest(OUT / "split.json"),
            )


def table(group):
    z = np.load(WORK / (group + ".npz"))
    if str(z["pixel"]) != digest(OUT / "roof.pt") or str(z["manifest"]) != digest(
        OUT / "split.json"
    ):
        raise ValueError("Stale evidence")
    return z["x"], z["t"], z["tasks"]


def infer(x, weights):
    return expit(
        np.concatenate([logits(b, weights) for b in np.array_split(x, 1 + len(x) // 3000)])
    )


def judge(group, weights, save=False, policy=None, previous=False):
    x, t, tasks = table(group)
    score = infer(x, weights)
    if policy is not None and not previous:
        score = verified(x, t, weights, score, policy)
    if previous:
        from .train_patch_support import PRIOR

        prior = np.load(PRIOR / "completion.npz")
        floors = prior["floors"][t[:, 2].astype(int) - 1]
        score = np.where(t[:, 6] > floors, (t[:, 6] - floors) / (1 - floors), -1.0)
    by = {}
    for i, k in enumerate(t[:, 0]):
        by.setdefault(int(k), []).append(i)
    results = []
    for job, kind in tasks:
        ids = by.get(job, [])
        winner = choose(
            score[ids],
            t[ids, 2],
            weights["floors"] if policy is None and not previous else [0.0, 0.0],
        )
        chosen = winner is not None
        hit = bool(chosen and t[ids[winner], 4] >= 0.65)
        results.append(
            dict(
                index=int(job) // 10,
                trial=int(kind),
                changed=chosen,
                hit=hit,
                partial=bool(chosen and t[ids[winner], 3] >= 0.65),
                available=bool((t[ids, 4] >= 0.65).any()),
            )
        )
    if save:
        write(OUT / (group + ("-verified.json" if policy else "-test.json")), results)
    return {
        name: dict(
            n=len(rows),
            changed=sum(r["changed"] for r in rows),
            hit=sum(r["hit"] for r in rows),
            partial=sum(r["partial"] for r in rows),
            available=sum(r["available"] for r in rows),
        )
        for k, name in enumerate(("complete", "corner", "wing"))
        for rows in [[r for r in results if r["trial"] == k]]
    }


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .train_interior_valleys import export

    x, t, _ = table("selection")
    y = t[:, 3] >= 0.65
    # Penalise a large wrong patch more than a sub-metre residual.
    w = np.clip(t[:, 5] ** 0.5, 1, 5)
    clf = HistGradientBoostingClassifier(
        max_iter=110,
        learning_rate=0.08,
        max_leaf_nodes=12,
        min_samples_leaf=24,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=SEED,
    )
    clf.fit(x, y, sample_weight=w)
    weights = export(clf)
    vx, v, vt = table("calibration")
    score = infer(vx, weights)
    np.testing.assert_allclose(score, clf.predict_proba(vx)[:, 1], atol=1e-6)
    floors = []
    # Limit the expected number of changed intact roofs to one per 250 for
    # each patch type. Calibration is done by roof, including empty queues.
    for kind in (1, 2):
        peak = {k: 0.0 for k, c in vt if c == 0}
        for (k, c, z, *_), value in zip(v, score, strict=True):
            if c == 0 and z == kind:
                peak[k] = max(peak[k], value)
        floors.append(max(0.50, float(np.quantile(list(peak.values()), 0.996, method="higher"))))
    weights["floors"] = np.asarray(floors)
    np.savez_compressed(OUT / "choice.npz", **weights)
    info = dict(
        selector=digest(OUT / "choice.npz"),
        pixel=digest(OUT / "roof.pt"),
        records=len(x),
        positives=int(y.sum()),
        floors=floors,
        calibration=judge("calibration", weights),
    )
    write(OUT / "selector.json", info)
    print(info, flush=True)


def verified(x, t, weights, score, policy):
    from ..roof_patch_support import verified_scores
    from .train_patch_support import PRIOR

    old = dict(np.load(PRIOR / "completion.npz"))
    baseline = t[:, 6]
    return verified_scores(x, score, baseline, old["floors"], weights["floors"], policy)[0]


def calibrate():
    from ..roof_patch_support import supported_hip
    from .train_patch_support import PRIOR

    w = dict(np.load(OUT / "choice.npz"))
    x, t, tasks = table("calibration")
    peak = {k: 0.0 for k, c in tasks if c == 0}
    hip_scores = np.where(supported_hip(x), infer(x, w), 0.0)
    for k, v in zip(t[:, 0], hip_scores, strict=True):
        if k in peak:
            peak[k] = max(peak[k], v)
    # Additional recovery route gets at most two false changes / 1000 intact
    # calibration cases. Strict comparison excludes a tie at the cut.
    floor = max(0.5, float(np.quantile(list(peak.values()), 0.998, method="higher")))
    # A second chance at a lower score needs stronger geometric support than
    # any intact calibration counterexample. Round upwards to a 0.05 grid.
    intact = (t[:, 1] == 0) & (hip_scores > floor)
    joint = float(np.ceil(20.0 * float(x[intact, -39].max(initial=0))) / 20)
    policy = dict(
        hipFloor=floor,
        jointFloor=joint,
        old=digest(PRIOR / "completion.npz"),
        selector=digest(OUT / "choice.npz"),
    )
    write(OUT / "policy.json", policy)
    print(policy)
    result = {
        group: dict(
            new=judge(group, w, True, policy), previous=judge(group, w, False, policy, True)
        )
        for group in ("calibration", "survey", "repeat", "confirmation")
    }
    write(OUT / "verified.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "evaluate", "all", "calibrate"])
    args = parser.parse_args()
    if args.stage in ("fit", "all"):
        extract(["selection", "calibration"])
        fit()
    if args.stage in ("evaluate", "all"):
        if args.stage == "evaluate":
            extract(["calibration"])
        extract(["survey", "repeat", "confirmation"])
        weights = dict(np.load(OUT / "choice.npz"))
        write(OUT / "test.json", {k: judge(k, weights, True) for k in ("survey", "repeat")})
    if args.stage in ("calibrate", "all", "evaluate"):
        calibrate()
