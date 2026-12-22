"""Train a corner and wing completion classifier on isolated surveyed roofs."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon, shape

from ..roof_missing_wings import design, proposals, unit
from .predict_shadow_eaves import digest, image, read, write
from .redraw_uncertain_roofs import REPORT, RUN
from .train_eave_choice import development


def losses(roof, g, seed):
    # Hide geometry only. The photograph remains the original capture.
    p = np.array(roof.exterior.coords[:-1])
    if not roof.exterior.is_ccw:
        p = p[::-1]
    rng = np.random.default_rng(seed)
    found = set()
    for i in rng.permutation(len(p)):
        q = np.roll(p, -i, axis=0)
        a, b = q[0], q[1]
        left, right = unit(q[-1] - a), unit(b - a)
        if left @ [-right[1], right[0]] < 0.985:
            continue
        span = np.linalg.norm([q[-1] - a, b - a], axis=1) * g
        if "corner" not in found and span.min() > 2.5:
            w, h = np.minimum(span - 1.2, rng.uniform(0.9, 5.5, size=2)) / g
            notch = [a + left * w, a + right * h]
            if rng.random() < 0.71:
                notch.insert(1, a + left * w + right * h)
            damaged = Polygon([*notch, *q[1:]])
            if (
                damaged.is_valid
                and not damaged.difference(roof).area > 1e-5
                and 0.76 < damaged.area / roof.area < 0.998
            ):
                yield "corner", damaged
                found.add("corner")
        if "wing" in found or len(q) < 6 or not 1.8 < span[1] < 14:
            continue
        v = unit(q[2] - b)
        if left @ v < 0.99:
            continue
        # Retreat to a surveyed shoulder. Both steps may sit on the same baseline.
        dl, dr = span[0], np.linalg.norm(q[2] - b) * g
        at_left = unit(q[-1] - q[-2]) @ right > 0.99
        at_right = unit(q[3] - q[2]) @ right > 0.99
        if not ((dl <= dr + 0.18 and at_left) or (dr <= dl + 0.18 and at_right)):
            continue
        depth = min(dl, dr)
        if not 0.8 <= depth <= 5.9:
            continue
        u = a + left * depth / g
        z = b + v * depth / g
        damaged = Polygon([u, z, *q[2:]]).simplify(0.22 / g)
        if (
            damaged.is_valid
            and not damaged.is_empty
            and damaged.geom_type == "Polygon"
            and 0.69 < damaged.area / roof.area < 0.99
            and damaged.difference(roof).area * g * g < 0.7
        ):
            yield "wing", damaged
            found.add("wing")
        if len(found) == 2:
            break


def samples(job):
    idx, s = job
    cv2.setNumThreads(1)
    r = s["input"]
    ref = s["reference"]
    g = r["metresPerPixel"]
    target = shape(ref["levels"][0]["outline"])
    if not target.is_valid or target.interiors or target.area * g * g < 30:
        return None
    roof = target.simplify(0.12 / g)
    im = np.asarray(image(r))
    seed = int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16)
    options = []
    meta = []
    available = []
    for kind, base in [("unchanged", roof), *losses(roof, g, seed)]:
        t = {"unchanged": 0, "corner": 1, "wing": 2}[kind]
        available.append((idx, t))
        additions = proposals(im, base, g)
        missing = roof.difference(base)
        for patch in additions:
            poly = Polygon(patch.points)
            overlap = poly.intersection(missing).area / poly.union(missing).area if t else 0.0
            meta.append([idx, t, 1 if patch.kind == "corner" else 2, overlap])
        options.extend(additions)
    return available, design(im, g, options) if options else None, meta


def replication():
    from .eave_choice_samples import OUT, stream

    items = []
    for r, q in zip(
        stream(OUT / "fresh-inputs.jsonl.gz"), stream(OUT / "fresh-labels.jsonl.gz"), strict=True
    ):
        if (
            r["id"] != q["id"]
            or r["image"]["sha256"] != q["photo"]
            or q["usage"] != "evaluation-only"
        ):
            raise ValueError("Mismatched repeat")
        items.append(dict(input=r, reference=q))
    return items


def prepare(only_repeat=False):
    RUN.mkdir(parents=True, exist_ok=True)
    used = set()
    photos = set()
    tiles = set()
    for name in ("train", "validation", "repeat"):
        data = replication() if name == "repeat" else development(name)
        roster = [
            dict(
                id=r["input"]["id"], tile=r["input"]["tile"], photo=r["reference"]["photo"], index=j
            )
            for j, r in enumerate(data)
        ]
        if any(r["id"] in used or r["photo"] in photos or r["tile"] in tiles for r in roster):
            raise ValueError("Overlapping survey splits")
        used.update(r["id"] for r in roster)
        photos.update(r["photo"] for r in roster)
        tiles.update(r["tile"] for r in roster)
        if only_repeat and name != "repeat":
            continue
        write(REPORT / (name + "-roofs.json"), roster)
        xs = []
        meta = []
        cases = []
        with ProcessPoolExecutor(4) as pool:
            for idx, z in enumerate(pool.map(samples, enumerate(data), chunksize=12)):
                if z:
                    cases.extend(z[0])
                    if z[1] is not None:
                        xs.append(z[1])
                        meta.extend(z[2])
                if idx % 500 == 0:
                    print(name, idx, len(meta), len(cases), flush=True)
        x = np.vstack(xs)
        m = np.array(meta)
        print(
            name,
            len(data),
            len(cases),
            x.shape,
            np.bincount(m[m[:, 3] >= 0.65, 2].astype(int)),
            flush=True,
        )
        np.savez(RUN / (name + ".npz"), x=x, t=m, cases=np.array(cases))


def validate_split(roster):
    chosen = set(sorted({r["tile"] for r in roster})[::2])
    mask = np.array([r["tile"] in chosen for r in roster])
    for key in ("id", "photo"):
        if {r[key] for r, c in zip(roster, mask, strict=True) if c} & {
            r[key] for r, c in zip(roster, mask, strict=True) if not c
        }:
            raise ValueError("Shared validation roof")
    return mask


def fit(joint=False):
    folder = REPORT / "joint" if joint else REPORT
    folder.mkdir(exist_ok=True, parents=True)
    from scipy.special import expit
    from sklearn.ensemble import HistGradientBoostingClassifier

    from ..roof_interior_valleys import logits
    from .train_interior_valleys import export

    val = read(REPORT / "validation-roofs.json")
    cal = validate_split(val)
    train = np.load(RUN / "train.npz")
    m = train["t"]
    # Never ask the wing scorer to replace a clipped corner. Otherwise a
    # rectangle covering a corner is labelled as a genuine roof projection.
    mask = (m[:, 1] == 0) | (m[:, 1] == m[:, 2])
    if joint:
        mask[:] = True
    x = train["x"][mask]
    y = m[mask, 3] >= 0.65
    if joint:
        x = x[:, :382]
    print("Training", x.shape, len(y), flush=True)
    clf = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        max_depth=6,
        min_samples_leaf=24,
        learning_rate=0.09,
        l2_regularization=1.2,
        random_state=41,
        early_stopping=False,
    )
    clf.fit(x, y)
    weights = export(clf)
    valid = np.load(RUN / "validation.npz")
    t = valid["t"]
    vx = valid["x"]
    if joint:
        vx = vx[:, :382]
    scores = np.concatenate([logits(batch, weights) for batch in np.array_split(vx, 20)])
    np.testing.assert_allclose(scores, clf.decision_function(vx), atol=1e-6)
    score = expit(scores)
    # Set separate floors from the strongest false addition on each unaltered
    # calibration roof. The other tiles remain untouched until scoring.
    floors = []
    for typ in [1, 2]:
        peaks = np.zeros(len(cal))
        ix = (t[:, 1] == 0) & (t[:, 2] == typ)
        np.maximum.at(peaks, t[ix, 0].astype(int), score[ix])
        floors.append(float(max(0.5, np.quantile(peaks[cal], 0.997))))
    if not joint:
        weights["extended"] = np.array(True)
    np.savez_compressed(folder / "completion.npz", **weights, floors=floors)
    info = dict(
        joint=joint,
        features=x.shape[1],
        sha256=digest(folder / "completion.npz"),
        thresholds=floors,
        trainingRoofs=int((train["cases"][:, 1] == 0).sum()),
        candidates=len(y),
        positives=int(y.sum()),
        calibrationTiles=sorted({r["tile"] for r, c in zip(val, cal, strict=True) if c}),
    )
    write(folder / "model.json", info)
    print(info, flush=True)


def survey_test(weights, name="validation", folder=REPORT):
    from scipy.special import expit

    from ..roof_interior_valleys import logits
    from ..roof_missing_wings import select

    val = read(REPORT / (name + "-roofs.json"))
    test = ~validate_split(val) if name == "validation" else np.ones(len(val), dtype=bool)
    data = np.load(RUN / (name + ".npz"))
    t = data["t"]
    proba = expit(
        np.concatenate(
            [
                logits(b, weights)
                for b in np.array_split(
                    data["x"] if "extended" in weights else data["x"][:, :382], 20
                )
            ]
        )
    )
    grouped = {}
    for i, (roof, kind, _, _) in enumerate(t):
        grouped.setdefault((int(roof), int(kind)), []).append(i)
    records = []
    for roof, kind in data["cases"]:
        if not test[roof]:
            continue
        ix = grouped.get((roof, kind), [])
        top = select(proba[ix], t[ix, 2], weights["floors"])
        records.append(
            dict(
                id=val[roof]["id"],
                case=["complete", "corner", "wing"][kind],
                possible=bool(np.any(t[ix, 3] >= 0.65)),
                changed=top is not None,
                overlap=float(t[ix[top], 3]) if top is not None else 0.0,
            )
        )
    write(folder / ("survey-test.json" if name == "validation" else "repeat-test.json"), records)
    return summarise(records)


def confirmed(folder):
    # Exclude cases with ambiguous survey levels for a like-for-like repeat.
    allowed = {
        s["input"]["id"]
        for s in replication()
        if s["reference"]["policy"] in ("intact", "separate")
    }
    return summarise([r for r in read(folder / "repeat-test.json") if r["id"] in allowed])


def summarise(records):
    result = {}
    for task in ("complete", "corner", "wing"):
        part = [r for r in records if r["case"] == task]
        result[task] = dict(
            n=len(part),
            possible=sum(r["possible"] for r in part),
            hit=sum(r["overlap"] >= 0.65 for r in part),
            changed=sum(r["changed"] for r in part),
        )
    return result


def freeze(weights, folder, lock):
    from ..roof_missing_wings import predict
    from .train_redrawn_eaves import DRAWINGS, LOCAL, source

    raw = read(DRAWINGS)
    views = read(LOCAL / "local-inputs.json")
    predictions = {}
    for v in views:
        key = v["id"]
        image_sha = v["image"]["sha256"]
        im = source(dict(id=key, store="local", sha256=image_sha))[0]
        base = raw[key]["after"]
        g = v["metresPerPixel"]
        p = Polygon(base["ring"], base.get("holes", []))
        patches, scores, idx = predict(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), p, g, weights)
        predictions[key] = dict(
            photo=image_sha,
            g=g,
            proposals=[
                dict(kind=a.kind, points=a.points.tolist(), score=s)
                for a, s in zip(patches, scores, strict=True)
            ],
            selected=idx,
            ring=patches[idx].ring.tolist() if idx is not None else base["ring"],
        )
    write(
        lock,
        dict(
            model=digest(folder / "completion.npz"),
            baseline=digest(DRAWINGS),
            predictions=predictions,
        ),
    )


def score(folder, lock):
    from .roof_review_checks import agreement
    from .train_redrawn_eaves import DRAWINGS, LOCAL, OUT, include_controls

    frozen = read(lock)
    if digest(DRAWINGS) != frozen["baseline"] or frozen["model"] != digest(
        folder / "completion.npz"
    ):
        raise ValueError("Mismatched weights or baseline")
    raw = read(DRAWINGS)
    rows = {r["id"]: r for r in include_controls(read(OUT / "current.json")["cases"])}
    labels = read(LOCAL / "local-labels.json")
    old = {r["id"]: r["model"] for r in read(OUT / "detail/per-roof.json")}
    if set(frozen["predictions"]) != {q["id"] for q in labels} or len(labels) != 190:
        raise ValueError("Incomplete benchmark")
    bench = []
    for q in labels:
        key = q["id"]
        a = frozen["predictions"][key]
        r = rows[key]
        if a["photo"] != q["photo"] or q["revision"] != r["revision"]:
            raise ValueError("Stale edit")
        start = raw[key]["after"]
        holes = start.get("holes", [])
        before = Polygon(start["ring"], holes)
        final = Polygon(a["ring"], holes)
        truth = Polygon(q["ring"], q.get("holes", []))
        metrics = agreement(before, truth, a["g"])
        if abs(metrics["iou"] - old[key]) > 1e-6:
            raise ValueError("Baseline mismatch")
        patch = a["proposals"][a["selected"]] if a["selected"] is not None else None
        missing = truth.difference(before)
        can_add = [Polygon(z["points"]) for z in a["proposals"]]
        best = max((z.intersection(missing).area / z.area for z in can_add), default=0)
        item = dict(
            id=key,
            n=r["n"],
            scope=q["group"],
            before=metrics,
            after=agreement(final, truth, a["g"]),
            selected=patch,
            candidates=len(can_add),
            bestAreaPrecision=best,
            ring=a["ring"],
            changed=not before.equals(final),
        )
        bench.append(item)
    write(folder / "local.json", bench)
    summary = {}
    for group, n in [("edited", 56), ("accepted", 134)]:
        part = [r for r in bench if r["scope"] == group]
        if len(part) != n:
            raise ValueError("Changed cohort")
        delta = np.array([r["after"]["iou"] - r["before"]["iou"] for r in part])
        counts = dict(
            n=n,
            changed=sum(r["changed"] for r in part),
            better=int(sum(delta > 1e-8)),
            worse=int(sum(delta < -1e-8)),
            anyCandidate=sum(r["candidates"] > 0 for r in part),
            usefulCandidate=sum(r["bestAreaPrecision"] >= 0.65 for r in part),
        )
        for stage in ("before", "after"):
            counts[stage] = {
                metric: sum(r[stage][metric] for r in part) / (n if metric == "iou" else 1)
                for metric in part[0][stage]
            }
        summary[group] = counts
    return summary


def evaluate(joint=False):
    folder = REPORT / "joint" if joint else REPORT
    lock = RUN / ("joint-frozen.json" if joint else "local-frozen.json")
    if digest(folder / "completion.npz") != read(folder / "model.json")["sha256"]:
        raise ValueError("Unexpected weights")
    weights = dict(np.load(folder / "completion.npz"))
    freeze(weights, folder, lock)
    result = dict(
        survey=survey_test(weights, folder=folder),
        repeat=survey_test(weights, "repeat", folder),
        confirmed=confirmed(folder),
        local=score(folder, lock),
        frozen=digest(lock),
    )
    print(result)
    write(folder / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "fit", "evaluate", "all"])
    stage = parser.parse_args().step
    for fn in (prepare, fit, evaluate):
        if stage in (fn.__name__, "all"):
            if fn != prepare:
                fn(True)
            fn()
