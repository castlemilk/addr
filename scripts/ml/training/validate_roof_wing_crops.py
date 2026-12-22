"""Fit wing-crop confidence on separate surveyed roofs and measure novel fold geometry."""

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..scene_training import atomic_json
from . import audit_roof_face_candidates as audit
from . import roof_wing_crops as wing
from . import train_roof_face_release as original
from .prepare_parallel_folds import compressed, saved

r = audit.release
OUT = r.OUT
ROOT = r.panel.WORK / "wing-crops"


def predicted(points, gt, g, is_point=False):
    if is_point:
        return audit.peaks.find(gt, points, g)
    return r.old.human.line_match_pairs(
        (np.asarray(gt) * g).tolist(), (np.asarray(points) * g).tolist()
    )


def development(arg):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    split, job, partition = arg
    source = r.old.digest(wing.__file__)[:10] + r.old.digest(__file__)[:10]
    key = ROOT / (source + split + job[0] + str(partition) + ".json.gz")
    if key.exists():
        return saved(key)
    rows = []
    weights, policy = r.first.versions()
    for index, (uid, im, roof, g, truth, _, _) in enumerate(
        original.observed(job, split, partition)
    ):
        if index >= (18 if split == "train" else 19):
            break
        base = r.old.model.compute(im, roof, g, r.old.data.parent_graph(uid, "Bern", im, roof, g))
        raw = r.model.trial.compute(im, roof, g, base, weights, policy)
        parent = r.model.compute(im, roof, g, base, raw, r.model.config())
        bank = wing.candidates(im, roof, g, parent)
        result = {}
        for kind in wing.KINDS:
            opts = bank[kind]
            point = kind == "apex"
            baseline = (
                [a["point"] for a in parent["apexes"]]
                if point
                else [a["points"] for a in parent["lines"] if a["kind"] == kind]
            )
            occupied = {i for i, _ in predicted(baseline, truth[kind], g, point)}
            gt = [p for i, p in enumerate(truth[kind]) if i not in occupied]
            result[kind] = dict(gt=gt, opts=opts)
        rows.append(dict(id=uid, g=g, data=result))
    compressed(key, rows)
    return rows


def probabilities(opts, w):
    x = np.array([q["x"] for q in opts])
    if not len(x) or not w["coef"]:
        return np.zeros(len(x))
    y = ((x - w["mean"]) / w["scale"]) @ w["coef"] + w["bias"]
    return 1 / (1 + np.exp(-np.clip(y, -25, 25)))


def learn(rows, val, kind):
    x = []
    y = []
    for r0 in rows:
        t = r0["data"][kind]
        if not t["opts"]:
            continue
        for o in t["opts"]:
            good = predicted([o["geometry"]], t["gt"], r0["g"], kind == "apex")
            x.append(o["x"])
            y.append(bool(good))
    null = dict(threshold=1.01, coef=[], train=len(y), positive=sum(y))
    if len(set(y)) != 2 or sum(y) < 3:
        return null
    norm = StandardScaler().fit(x)
    model = LogisticRegression(C=0.45, max_iter=500, class_weight="balanced", random_state=142).fit(
        norm.transform(x), y
    )
    w = {
        **null,
        "coef": model.coef_[0].tolist(),
        "bias": float(model.intercept_[0]),
        "mean": norm.mean_.tolist(),
        "scale": norm.scale_.tolist(),
    }
    observed = []
    for item in val:
        group = item["data"][kind]
        scores = probabilities(group["opts"], w)
        observed.append((group["gt"], group["opts"], scores, item["g"]))
    best = (0, 0, 0, 0)
    for thresh in np.linspace(0.10, 0.99, 52):
        good = extra = roofs = 0
        for truth, opts, scores, g in observed:
            chosen = [o["geometry"] for o, s in zip(opts, scores, strict=True) if s >= thresh]
            n = len(predicted(chosen, truth, g, kind == "apex"))
            good += n
            extra += len(chosen) - n
            roofs += int(n > 0)
        score = good - extra
        if roofs >= 3 and score > 0 and (score, -extra, roofs, thresh) > best:
            best = (score, -extra, roofs, float(thresh))
    if best[0] > 0:
        w.update(
            threshold=best[-1], validationMatched=best[0] - best[1], validationUnmatched=-best[1]
        )
    return w


def fit():
    jobs = [
        (s, j, p)
        for s in ("train", "validation")
        for j in original.data.labels.crests.jobs(s)
        if j[1] == "bern"
        for p in range(3)
    ]
    split = {"train": [], "validation": []}
    with ProcessPoolExecutor(8) as pool:
        for (s, _, _), rows in zip(jobs, pool.map(development, jobs), strict=True):
            split[s].extend(rows)
    ids = {s: [r0["id"] for r0 in rows] for s, rows in split.items()}
    seen = set(ids["train"] + ids["validation"])
    if len(seen) != sum(map(len, ids.values())) or any(key[2] in seen for key in r.draws()):
        raise ValueError("Wing crop fitting and evaluation roofs overlap")
    config = {k: learn(split["train"], split["validation"], k) for k in wing.KINDS}
    card = dict(
        parent=r.old.digest(r.model.CARD),
        generator=r.old.digest(wing.__file__),
        method=r.old.digest(__file__),
        roofs=ids,
        weights=config,
    )
    atomic_json(OUT / "wing-crop-fit.json", card)
    print(
        "fitted",
        {k: (p["train"], p["positive"], p["threshold"]) for k, p in config.items()},
        flush=True,
    )


def evaluate(job):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    card = r.old.read(OUT / "wing-crop-fit.json")
    if (card["parent"], card["generator"], card["method"]) != (
        r.old.digest(r.model.CARD),
        r.old.digest(wing.__file__),
        r.old.digest(__file__),
    ):
        raise ValueError("Crop model or geometry code changed")
    tag, city, _ = job
    results = []
    for uid, im, roof, g, truth in audit.references(job):
        row = r.draws()[tag, city, uid]
        if r.old.data.cases.data.input_hash(im, roof, g) != row["input"]:
            raise ValueError("Wing windows and truth have different coordinates")
        baseline = row["v32_1"]
        bank = wing.candidates(im, roof, g, baseline)
        for k, opts in bank.items():
            if truth.get(k) is None:
                continue
            point = k == "apex"
            old = (
                [q["point"] for q in baseline["apexes"]]
                if point
                else [q["points"] for q in baseline["lines"] if q["kind"] == k]
            )
            occupied = {i for i, _ in predicted(old, truth[k], g, point)}
            gt = [p for i, p in enumerate(truth[k]) if i not in occupied]
            w = card["weights"][k]
            scores = probabilities(opts, w)
            added = [
                o["geometry"] for o, s in zip(opts, scores, strict=True) if s >= w["threshold"]
            ]
            possible = [o["geometry"] for o in opts]
            if point:
                long = gt
            else:
                long = [p for p in gt if np.linalg.norm(np.subtract(*p)) * g >= 0.5]
            results.append(
                dict(
                    panel=tag,
                    region=city,
                    roof=uid,
                    feature=k,
                    marked=len(truth[k]),
                    found=len(occupied),
                    missed=len(gt),
                    additional=len(predicted(added, gt, g, point)),
                    selected=len(added),
                    candidate=len(predicted(possible, gt, g, point)),
                    candidateCount=len(possible),
                    resolvableMisses=len(long),
                    resolvableWithCandidate=len(predicted(possible, long, g, point)),
                )
            )
    return results


def report():
    jobs = [j for j in r.jobs() if j[0] in ("human", "confirmation")]
    with ProcessPoolExecutor(8) as pool:
        rows = [q for group in pool.map(evaluate, jobs) for q in group]
    with (OUT / "wing-crop-measurements.csv").open("w") as st:
        writer = csv.DictWriter(st, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for s, city, k in sorted({(q["panel"], q["region"], q["feature"]) for q in rows}):
        group = [q for q in rows if (q["panel"], q["region"], q["feature"]) == (s, city, k)]
        summary.setdefault(s + " " + city, {})[k] = {
            key: sum(q[key] for q in group)
            for key in rows[0]
            if key not in ("panel", "region", "roof", "feature")
        }
    atomic_json(
        OUT / "wing-crop-results.json",
        dict(registration=r.old.digest(OUT / "wing-crop-fit.json"), groups=summary),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    fit()
    report()
