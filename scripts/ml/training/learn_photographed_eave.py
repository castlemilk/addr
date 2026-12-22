"""Fit the competing ridge-stop hypotheses on separate roofs and pick a rule on development roofs."""

import argparse
import json
import pickle
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import vicmap_photographed_eave as model
from . import canopy_eave_cases as cases
from . import photographed_eave_patches as patches

old, OUT, WORK = cases.old, cases.OUT, cases.WORK
sha = old.fit.old.sha


def observe(frame, lines, slot, end, target, group, key, compare):
    tip = old.model.path(lines[slot])[end]
    before = float(np.linalg.norm(tip - target) * frame.g)
    ops = frame.proposals(lines, slot, end)
    for q in ops:
        q["error"] = float(np.linalg.norm(np.asarray(q["tip"]) - target) * frame.g)
    prev = cases.old_choice(frame.old_frame, lines, slot, end) if compare else None
    for q in ops:
        q["previousSupport"] = bool(prev and abs(prev["distanceM"] - q["projectedM"]) < 0.5)
    return dict(
        key=key,
        group=group,
        end=end,
        start=tip.tolist(),
        target=target.tolist(),
        oldTip=prev["tip"] if prev else tip.tolist(),
        beforeError=before,
        previousError=float(np.linalg.norm(np.asarray(prev["tip"]) - target) * frame.g)
        if prev
        else before,
        previousShift=prev["distanceM"] if prev else 0.0,
        candidates=ops,
    )


def frame(im, roof, g, compare):
    f = model.Frame(im, roof, g)
    if compare:
        # The archived enumerator uses the same image layers; no second image or labels enter the predictor.
        f.old_frame = old.model.Frame(im, roof, g)
    return f


def extract(job):
    cv2.setNumThreads(1)
    role, r, split = job
    im, roof, g = old.fit.field.photo_roof(role, r)
    uid = r["id"]
    with_labels = split in ("train", "dev")
    marks = old.fit.field.labels(role, r) if with_labels else r["internalLines"]
    phase = {
        "train": "fit-photographed-edge",
        "dev": "dev-photographed-edge",
        "original": "independent-confirmation",
        "fresh": "new-photographed-eave",
    }[split]
    out = []
    compare = split != "train"
    is_survey = role.startswith("ch-")
    if with_labels and role != "ch-eave-fit":
        base = json.loads(str(old.fit.pack(role, r)["base"]))
        f = frame(im, roof, g, compare)
        for i, line in enumerate(base):
            if line["kind"] != "ridge":
                continue
            p = old.model.path(line)
            for end in (0, 1):
                if f.ray(base, i, end) is None:
                    continue
                target = old.trials.target_error(p * g, end, marks, g)
                if target is not None or is_survey:
                    key = f"{uid}/natural/{i}/{end}"
                    a = observe(
                        f,
                        base,
                        i,
                        end,
                        target / g if target is not None else p[end],
                        "natural",
                        key,
                        compare,
                    )
                    if a["candidates"] or a["previousShift"]:
                        out.append(a)
    for key, kind, pic, cut, ls, j, truth in cases.stimuli(
        im, roof, g, marks, uid, is_survey, phase
    ):
        f = frame(pic, cut, g, compare)
        a = observe(f, ls, 0, j, truth, kind, key, compare)
        out.append(a)
        # Teach edge registration with the same kind of small map-to-photo
        # discrepancy seen in native imagery. The target follows the photograph.
        if kind in ("covered", "beside") and split != "original":
            seed = old.trials.seed("registration/" + phase + "/" + key)
            if seed % 2 == 0:
                # Keep the original photographed roof and real eave. Perturb only
                # the terminal part of the *mapped outline* and put a tree there.
                # This creates a plausible farther eave beside a genuine stop
                # without translating the source image or the rest of the roof.
                short = old.model.path(ls[0])
                shift = truth - short[j]
                direction = shift / np.linalg.norm(shift)

                long_rim = cases.stepped_outline(cut, short[j], direction, shift, g)
                if long_rim.is_valid and long_rim.geom_type == "Polygon":
                    blocked = old.trials.canopy(
                        im, truth, direction, g, np.random.default_rng(seed + 1), kind == "covered"
                    )
                    physical = short.copy()
                    physical[j] = truth
                    complete_ridge = [dict(kind="ridge", points=physical.tolist())]
                    out.append(
                        observe(
                            frame(blocked, long_rim, g, compare),
                            complete_ridge,
                            0,
                            j,
                            truth,
                            "unshifted-stop",
                            key,
                            compare,
                        )
                    )
            if seed % 3 != 0:
                rng = np.random.default_rng(seed)
                p = old.model.path(ls[0])
                direction = p[j] - p[1 - j]
                shift = (
                    direction
                    / np.linalg.norm(direction)
                    * rng.choice([-1, 1])
                    * rng.uniform(0.28, 0.78)
                    / g
                )
                arr = np.asarray(pic)
                moved = cv2.warpAffine(
                    arr,
                    np.array([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]]),
                    arr.shape[1::-1],
                    borderMode=cv2.BORDER_REFLECT,
                )
                altered = frame(Image.fromarray(moved), cut, g, compare)
                out.append(observe(altered, ls, 0, j, truth + shift, "offset-eave", key, compare))
    return dict(id=uid, role=role, g=g, data=out)


def inputs():
    return {
        k: sha(p)
        for k, p in dict(
            geometry=Path(model.__file__),
            optical=Path(patches.__file__),
            training=Path(__file__),
            cases=Path(cases.__file__),
            parent=cases.PARENT / "manifest.json",
            enrollment=OUT / "enrollment.json",
        ).items()
    }


def dataset(split):
    signature = old.corpus.digest(json.dumps(inputs(), sort_keys=True).encode())[:14]
    directory = WORK / "features" / signature
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / (split + ".pickle")
    if dest.exists():
        with dest.open("rb") as f:
            return pickle.load(f)
    group = cases.groups()[split]
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(extract, [(k, r, split) for k, r in group], chunksize=3))
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(rows, f, protocol=5)
    tmp.replace(dest)
    return rows


def train():
    cases.enroll()
    rows = dataset("train")
    x, y, w = [], [], []
    images, types = [], []
    used, groups = [], Counter()
    for row in rows:
        n = sum(len(z["candidates"]) for z in row["data"])
        if n:
            used.append(row["id"])
        for z in row["data"]:
            opts = z["candidates"]
            for q in opts:
                before, after = z["beforeError"], q["error"]
                genuine = z["group"] not in ("true-stop", "false-crease", "intact-junction")
                ok = int(genuine and before - after > 0.18 and after <= max(0.62, 0.38 * before))
                scale = {
                    "natural": 3.5,
                    "true-stop": 1.7,
                    "unshifted-stop": 1.7,
                    "false-crease": 2.2,
                    "offset-eave": 1.1,
                }.get(z["group"], 1.0)
                x.append(q["x"])
                y.append(ok)
                images.append(q["patch"])
                types.append(z["group"])
                w.append(scale / (max(1, n / 32) * max(1, len(opts) / 3)))
                groups[z["group"] + "/" + str(ok)] += 1
    x, y, w = np.asarray(x), np.asarray(y), np.asarray(w)
    head = HistGradientBoostingClassifier(
        max_iter=155,
        max_leaf_nodes=13,
        max_depth=4,
        min_samples_leaf=20,
        l2_regularization=3.0,
        learning_rate=0.07,
        early_stopping=False,
        random_state=6028,
    )
    head.fit(x, y, sample_weight=w)
    weights = old.fit.trees.export(head)
    pred = 1 / (1 + np.exp(-old.fit.trees.endpoint_score(weights, x[::53])))
    np.testing.assert_allclose(pred, head.predict_proba(x[::53])[:, 1], atol=1e-9)
    np.savez_compressed(OUT / "weights.npz", **weights)
    optical = patches.fit(images, y, types, w, OUT / "optical-weights.npz")
    old.corpus.save(
        OUT / "training.json",
        dict(
            sources=inputs(),
            weights=sha(OUT / "weights.npz"),
            opticalWeights=sha(OUT / "optical-weights.npz"),
            optical=optical,
            roofs=used,
            eligibleRoofs=len(rows),
            candidates=len(y),
            positive=int(y.sum()),
            counts=dict(groups),
        ),
    )
    print("Fit", len(y), "candidates on", len(used), "roofs", dict(groups), flush=True)


@lru_cache(maxsize=1)
def weights():
    card = old.read(OUT / "training.json")
    if card["sources"] != inputs() or sha(OUT / "weights.npz") != card["weights"]:
        raise ValueError("Eave model or training data changed")
    with np.load(OUT / "weights.npz", allow_pickle=False) as f:
        return dict(f)


@lru_cache(maxsize=1)
def optical_hash():
    return old.read(OUT / "training.json")["opticalWeights"]


def score_candidates(ops):
    if not ops:
        return
    scores = old.fit.trees.endpoint_score(weights(), np.array([q["x"] for q in ops]))
    geometric = 1 / (1 + np.exp(-np.clip(scores, -30, 30)))
    optical = patches.scores([q["patch"] for q in ops], OUT / "optical-weights.npz", optical_hash())
    for q, geo, (edge, ridge) in zip(ops, geometric, optical, strict=True):
        q["geometryProbability"] = float(geo)
        q["photoProbability"] = float(edge)
        q["ridgeProbability"] = float(ridge)


def decision_score(op, rule):
    g = op.get("geometryProbability", op.get("probability", 0.0))
    w = rule.get("photoWeight", 0.0)
    s = (1.0 - w) * g + w * op.get("photoProbability", g)
    if (
        rule.get("keepWitness", False)
        and op.get("previousSupport")
        and op["mode"] == "photographed"
        and op["alignedFraction"] >= 0.70
        and op["newFlankContrast"] >= 0.105
        and op["newFlankContrast"] - op["oldFlankContrast"] >= 0.085
    ):
        s = max(s, 0.985)
    return s


def choose(ops, rule):
    if not ops:
        return None
    q = max(ops, key=lambda t: decision_score(t, rule))
    confidence = decision_score(q, rule)
    if confidence < rule["minimum"]:
        return None
    # Score presence of the actual edge independently of the mapped landing.
    # Compare both candidate modes on the same exposed flank.
    same = [v for v in ops if v["edge"] == q["edge"]]
    raw = next((v for v in same if v["mode"] == "mapped"), None)
    photo = next((v for v in same if v["mode"] == "photographed"), None)
    if raw and photo:
        delta = photo["newFlankContrast"] - raw["newFlankContrast"]
        if (
            photo["alignedFraction"] >= 0.60
            and photo["edgeStrength"] >= 0.045
            and delta >= rule["edgeGain"]
        ):
            q = photo
        else:
            q = raw
    if q["oldFlankContrast"] - q["newFlankContrast"] > rule["stopMargin"]:
        return None
    return dict(q, probability=confidence)


def score_all(rows):
    ops = [q for row in rows for case in row["data"] for q in case["candidates"]]
    score_candidates(ops)


def metrics(rows, rule, details=False):
    summary = defaultdict(Counter)
    records = []
    for r in rows:
        for z in r["data"]:
            q = choose(z["candidates"], rule)
            now = q["error"] if q else z["beforeError"]
            olderr = z["previousError"]
            d = summary[z["group"]]
            d["ends"] += 1
            d["beforeMisses"] += olderr > 0.5
            d["afterMisses"] += now > 0.5
            d["previousMoves"] += int(z["previousShift"] > 0)
            d["moves"] += int(bool(q))
            d["candidateEnds"] += int(bool(z["candidates"]))
            d["oracleWithinHalf"] += int(any(p["error"] <= 0.5 for p in z["candidates"]))
            d["beforeErrorM"] += olderr
            d["afterErrorM"] += now
            d["restored"] += int(olderr > 0.5 and now <= 0.5)
            d["lost"] += int(olderr <= 0.5 and now > 0.5)
            if z["group"] in ("beside", "covered", "offset-eave"):
                d["missingLengthM"] += z["beforeError"]
                d["previousRecoveredM"] += min(z["beforeError"], z["previousShift"])
                d["recoveredM"] += min(z["beforeError"], q["distanceM"]) if q else 0
            if details:
                records.append(
                    dict(
                        id=r["id"],
                        case=z["key"],
                        group=z["group"],
                        start=z["start"],
                        target=z["target"],
                        previous=z["oldTip"],
                        after=q["tip"] if q else z["start"],
                        previousShift=z["previousShift"],
                        afterShift=q["distanceM"] if q else 0,
                        beforeError=olderr,
                        afterError=now,
                        available=len(z["candidates"]),
                        evidence={k: v for k, v in q.items() if k not in ("x", "error", "patch")}
                        if q
                        else None,
                        bestCandidate=max(
                            (
                                {"probability": decision_score(p, rule)}
                                | {
                                    k: v
                                    for k, v in p.items()
                                    if k
                                    in (
                                        "probability",
                                        "oldFlankContrast",
                                        "newFlankContrast",
                                        "distanceM",
                                        "mode",
                                    )
                                }
                                for p in z["candidates"]
                            ),
                            key=lambda p: p["probability"],
                            default=None,
                        ),
                    )
                )
    return {
        k: {
            n: round(float(v), 4) if isinstance(v, (np.floating, float)) else int(v)
            for n, v in m.items()
        }
        for k, m in summary.items()
    }, records


def calibrate():
    rows = dataset("dev")
    score_all(rows)
    options = []
    for threshold, edge, stop, w, witness in product(
        (0.52, 0.60, 0.68, 0.74, 0.80, 0.86, 0.92, 0.96),
        (0.03, 0.08, 0.14),
        (0.025, 0.075, 0.15),
        (0.0, 0.33, 0.67, 1.0),
        (False, True),
    ):
        rule = dict(
            minimum=threshold, edgeGain=edge, stopMargin=stop, photoWeight=w, keepWitness=witness
        )
        scores, _ = metrics(rows, rule)
        pos = [scores[k] for k in ("beside", "covered", "offset-eave")]
        neg = [scores[k] for k in ("true-stop", "false-crease", "unshifted-stop")]
        physical, flat, unshifted = neg
        n = scores["natural"]
        safe = (
            physical["afterErrorM"] <= 0.65 * physical["beforeErrorM"]
            and unshifted["moves"] <= unshifted["previousMoves"] + 1
            and flat["moves"] <= max(1, 0.025 * flat["ends"])
            and n["afterErrorM"] <= n["beforeErrorM"] + 0.15
        )
        utility = sum(z["beforeErrorM"] - z["afterErrorM"] for z in pos) - 3 * sum(
            z["afterErrorM"] for z in neg
        )
        options.append(dict(rule=rule, utility=utility, safe=safe, groups=scores))
    best = max(options, key=lambda q: (q["safe"], q["utility"], q["rule"]["minimum"]))
    old.corpus.save(
        OUT / "policy.json",
        dict(
            selected=best,
            developmentRoofs=len(rows),
            alternatives=[
                dict(rule=q["rule"], utility=q["utility"], safe=q["safe"]) for q in options
            ],
            training=sha(OUT / "training.json"),
        ),
    )
    print("Selected", best["rule"], best["groups"], flush=True)


@lru_cache(maxsize=1)
def policy():
    doc = old.read(OUT / "policy.json")
    if doc["training"] != sha(OUT / "training.json"):
        raise ValueError("Stale edge policy")
    return doc["selected"]["rule"]


def draw(im, roof, g, base):
    f = model.Frame(im, roof, g)
    earlier = old.model.Frame(im, roof, g)
    lines = list(base)
    changes = []
    for i, q in enumerate(base):
        if q["kind"] != "ridge":
            continue
        for j in (0, 1):
            ops = f.proposals(lines, i, j)
            prior = (
                cases.old_choice(earlier, lines, i, j) if ops and policy()["keepWitness"] else None
            )
            for op in ops:
                op["previousSupport"] = bool(
                    prior and abs(prior["distanceM"] - op["projectedM"]) < 0.5
                )
            score_candidates(ops)
            move = choose(ops, policy())
            if move is None or len(changes) >= 2:
                continue
            new = {k: v for k, v in move.items() if k not in ("x", "patch")}
            p = old.model.path(lines[i]).copy()
            p[j] = move["tip"]
            history = [
                *lines[i].get("inferredEnds", []),
                dict(
                    end=j,
                    previousTip=move["oldTip"],
                    status="inferred",
                    eave=move["eavePixels"],
                    basis=move["mode"] + " eave and straight ridge",
                ),
            ]
            lines[i] = dict(lines[i], points=p.round(6).tolist(), inferredEnds=history)
            changes.append(dict(slot=i, **new))
    return lines, changes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "calibrate"])
    a = p.parse_args()
    {"train": train, "calibrate": calibrate}[a.mode]()
