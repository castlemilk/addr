"""Train on photographed folds and their competitors, then set gates on separate roof areas."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .. import valley_colour_spans as model
from ..intersecting_pitch_evidence import units
from .fit_roof_shapes import arrays
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed, reference_pairs
from .train_intersecting_pitches import splits
from .train_wing_valley_spans import survey_lines

WORK = Path(".run/valley-colour-spans")
OUT = Path("docs/mooroolbark-residential/valley-colour-spans")


def labels(p, truth):
    if not len(truth):
        return np.zeros((len(p), 6), dtype="f4")
    vec = truth[:, 1] - truth[:, 0]
    size = np.linalg.norm(vec, axis=1)
    u = units(vec)
    v = units(p[:, 1] - p[:, 0])
    deg = np.degrees(np.arccos(abs(v @ u.T).clip(0, 1)))
    q = np.where(((v @ u.T) >= 0)[:, :, None, None], truth[None], truth[None, :, ::-1])
    errors = np.linalg.norm(p[:, None] - q, axis=3)
    delta = p[:, None] - truth[None, :, :1]
    along = (delta * u[None, :, None]).sum(3)
    off = abs((delta * (u[:, ::-1] * [-1, 1])[None, :, None]).sum(3))
    reach = (np.minimum(size, along.max(2)) - np.maximum(0, along.min(2))).clip(0)
    length = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)[:, None]
    centre = np.exp(-0.5 * (off.mean(2) / 0.37) ** 2 - 0.5 * (deg / 12) ** 2)
    covered = centre * reach
    support = np.minimum(1, covered / length.clip(0.01))
    matched = reference_pairs(p, truth)
    best = (matched * 1.5 + covered / size + support + 0.3 * np.exp(-errors.max(2))).argmax(1)
    i = np.arange(len(p))
    precise = np.exp(-0.5 * (errors[i, best].max(1) / 0.64) ** 2)
    angle = np.exp(-0.5 * (deg[i, best] / 5.5) ** 2) * support[i, best]
    return np.column_stack(
        [
            matched[i, best],
            (covered / size)[i, best],
            precise,
            angle,
            support[i, best],
            (covered[i, best] >= 1.2) & (support[i, best] >= 0.50),
        ]
    ).astype("f4")


def sample_seeds(row, strip, truth, others, rng):
    seeds = []
    for line in truth[rng.permutation(len(truth))[:3]]:
        v = line[1] - line[0]
        size = np.linalg.norm(v)
        if not 1.2 < size < 20:
            continue
        axis = v / size
        perp = axis[::-1] * [-1, 1]
        for _ in range(3):
            angle = np.deg2rad(rng.uniform(-12, 12))
            direction = axis * np.cos(angle) + perp * np.sin(angle)
            centre = line.mean(0) + rng.uniform(-0.68, 0.68) * perp
            tips = np.array([-0.5, 0.5]) * size + rng.uniform(
                -min(1.1, size * 0.24), min(1.1, size * 0.24), 2
            )
            seeds.append(centre + tips[:, None] * direction)
        near_indices = (
            np.flatnonzero(labels(strip.spans, line[None])[:, 4] > 0.45) if len(strip.spans) else []
        )
        if len(near_indices):
            seeds.extend(
                strip.spans[rng.choice(near_indices, min(len(near_indices), 2), replace=False)]
            )
    if len(others):
        for q in others[rng.permutation(len(others))[:2]]:
            seeds.append(q + rng.uniform(-0.35, 0.35, q.shape))
    if len(strip.spans):
        seeds.extend(
            strip.spans[rng.choice(len(strip.spans), min(len(strip.spans), 2), replace=False)]
        )
    return seeds


def process(job):
    stage, row = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(("valley-span/" + row["id"]).encode()).digest()[:8], "little")
    )
    shape, g, _, _, views = photographed(row)
    strip = model.Strip(shape, g, views)
    truth = survey_lines(row, "valley")
    others = np.concatenate([survey_lines(row, k) for k in ("ridge", "hip", "terrace-step")])
    xs, ys, spans, ends = [], [], [], []
    for p in sample_seeds(row, strip, truth, others, rng):
        if not 1.2 < np.linalg.norm(p[1] - p[0]) < 21:
            continue
        result = strip.options(p)
        if result is None or len(result[0]) < 3:
            continue
        q, x = result
        if not np.allclose(q[0], model.canonical(p)):
            continue
        xs.append(x)
        ys.append(labels(q, truth))
        ends.append(len(q))
        spans.append(q)
    if not xs:
        return None
    file = WORK / stage / (row["id"] + ".npz")
    np.savez_compressed(
        file,
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        paths=np.concatenate(spans),
        ends=np.cumsum(ends),
    )
    return dict(
        id=row["id"],
        region=row["spatialGroup"],
        image=row["image"]["sha256"],
        pairs=len(ends),
        paths=sum(ends),
        marked=len(truth),
        sha256=digest(file),
    )


def select_rows(rows, negatives_per_area):
    out = []
    for area in sorted(set(r["spatialGroup"] for r in rows)):
        chunk = [r for r in rows if r["spatialGroup"] == area]
        selected = [r for r in chunk if any(q["kind"] == "valley" for q in r["internalLines"])]
        zero = [r for r in chunk if not any(q["kind"] == "valley" for q in r["internalLines"])]
        zero.sort(key=lambda r: hashlib.sha256(("span-control/" + r["id"]).encode()).digest())
        out.extend([*selected, *zero[:negatives_per_area]])
    return out


def prepare():
    sets = splits()
    for stage in ("train", "calibration"):
        (WORK / stage).mkdir(parents=True, exist_ok=True)
    rows = {k: select_rows(sets[k], 12 if k == "train" else 18) for k in ("train", "calibration")}
    held = sets["test"] + sets["human-evaluation"]
    for key in ("id", "spatialGroup"):
        a, b, c = ({r[key] for r in z} for z in (rows["train"], rows["calibration"], held))
        if a & b or a & c or b & c:
            raise ValueError("Overlapping " + key)

    def photos(rows):
        return {im["sha256"] for r in rows for im in (r["image"], r.get("registeredPhoto")) if im}

    if photos(rows["train"]) & (photos(rows["calibration"]) | photos(held)) or photos(
        rows["calibration"]
    ) & photos(held):
        raise ValueError("Overlapping photograph")
    jobs = [(k, r) for k, group in rows.items() for r in group]
    result = {k: [] for k in rows}
    with ProcessPoolExecutor(7) as pool:
        for i, (entry, (k, _)) in enumerate(
            zip(pool.map(process, jobs, chunksize=2), jobs, strict=True)
        ):
            if entry:
                result[k].append(entry)
            if (i + 1) % 100 == 0:
                print("Photographs", i + 1, "/", len(jobs), flush=True)
    write(WORK / "roster.json", result)


def groups(stage, roster):
    for row in roster[stage]:
        path = WORK / stage / (row["id"] + ".npz")
        if digest(path) != row["sha256"]:
            raise ValueError("Training or calibration cache changed")
        with np.load(path) as packet:
            x, y, ends = packet["x"], packet["y"], packet["ends"]
        for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True):
            yield row, x[a:b], y[a:b]


def fit_head(x, y, w, depth, leaf):
    reg = ExtraTreesRegressor(
        n_estimators=64,
        max_depth=depth,
        min_samples_leaf=leaf,
        n_jobs=7,
        max_features=0.7,
        random_state=617458,
    )
    reg.fit(x, y, sample_weight=w)
    packed = arrays(reg)
    np.testing.assert_allclose(
        model.estimates(x[:75], packed),
        np.asarray(reg.predict(x[:75])).reshape(len(x[:75]), -1),
        atol=2e-6,
    )
    return packed


def fit():
    roster = read(WORK / "roster.json")
    bx, by, bw, px, py, pw = [], [], [], [], [], []
    for row, x, y in groups("train", roster):
        physical = bool((y[:, 0] > 0).any() or (y[:, 5] > 0).any())
        bx.append(model.branch_features(x))
        by.append(float(physical))
        bw.append(1 / np.sqrt(row["pairs"]))
        if physical:
            xx = model.paired_features(x)
            px.append(xx)
            py.append(y - y[0])
            pw.extend([1 / np.sqrt(len(x) * row["pairs"])] * len(x))
    heads = dict(
        fit=fit_head(np.concatenate(px), np.concatenate(py), np.asarray(pw), 13, 12),
        branch=fit_head(np.stack(bx), np.array(by), np.array(bw), 11, 5),
    )
    path = model.MODEL.with_suffix(".npz")
    np.savez_compressed(
        path, **{name + "/" + k: v for name, pack in heads.items() for k, v in pack.items()}
    )
    cases = []
    for row, x, y in groups("calibration", roster):
        _, rank, confidence = model.two_stop_scores(None, x, heads)
        j = int(rank.argmax())
        cases.append(
            dict(
                id=row["id"],
                region=row["region"],
                capture=int(x[0, 17]),
                chosen=y[j],
                base=y[0],
                possible=any(y[:, 0]),
                gain=float(rank[j]),
                confidence=confidence,
                length=float(x[0, 8]),
            )
        )
    opt = np.stack([r["chosen"] for r in cases])
    base = np.stack([r["base"] for r in cases])
    confidence = np.array([r["confidence"] for r in cases])
    scores = np.array([r["gain"] for r in cases])
    length = np.array([r["length"] for r in cases])
    region = np.array([r["region"] for r in cases])
    delta = opt - base

    def figures(sel):
        return dict(cases=int(sel.sum()), delta=delta[sel].sum(0).round(3).tolist())

    gains = []
    for cut in [0.0, 0.008, 0.016, 0.025, 0.04, 0.07, 0.11, 0.17, 2.0]:
        # Include partially right incumbent branches, as in the inference population.
        sel = (scores >= cut) & ((base[:, 4] >= 0.20) | (base[:, 0] > 0))
        by_area = {k: figures(sel & (region == k)) for k in sorted(set(region))}
        d = figures(sel)["delta"]
        if all(
            q["delta"][0] >= -1 and q["delta"][1] >= -1 and q["delta"][3] >= -1
            for q in by_area.values()
        ):
            gains.append((2 * d[0] + d[1] + d[2] + 2 * d[3], cut, figures(sel), by_area))
    _, gain, metric, areas = max(gains, key=lambda z: z[0])
    restore = []
    for gate in np.arange(0.20, 1.01, 0.025):
        sel = confidence >= gate
        hit = opt[:, 0].astype(bool)
        part = opt[:, 5].astype(bool)
        retained = float((length * opt[:, 4])[sel].sum())
        extra = float((length * (1 - opt[:, 4]))[sel].sum())
        tp = int((sel & hit).sum())
        fp = int((sel & ~hit).sum())
        supported = int((sel & (hit | part)).sum())
        if supported and supported / max(1, sel.sum()) >= 0.82 and tp >= fp and retained >= extra:
            restore.append(
                (
                    3 * tp - 4 * fp + retained - 0.8 * extra,
                    float(gate),
                    tp,
                    fp,
                    supported,
                    retained,
                    extra,
                )
            )
    if not restore:
        restore = [(0, 2.0, 0, 0, 0, 0, 0)]
    _, threshold, tp, fp, supported, retained, extra = max(restore, key=lambda z: z[0])
    card = dict(
        version=model.MODEL.name,
        weights=digest(path),
        roster=digest(WORK / "roster.json"),
        refitGain=gain,
        restore=threshold,
        confirmedCalibration=metric,
        regionalRefits=areas,
        restoreCalibration=dict(
            cases=len(cases),
            acceptedTrue=tp,
            acceptedFalse=fp,
            supported=supported,
            estimatedSupportedM=round(retained, 2),
            estimatedUnsupportedM=round(extra, 2),
        ),
        sets={
            k: dict(
                roofs=len(rr),
                valleys=sum(r["marked"] for r in rr),
                seeds=sum(r["pairs"] for r in rr),
                alternatives=sum(r["paths"] for r in rr),
            )
            for k, rr in roster.items()
        },
    )
    write(model.MODEL.with_suffix(".json"), card)
    print(json.dumps(card, indent=1), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["both", "prepare", "fit"], nargs="?", default="both")
    stage = parser.parse_args().stage
    if stage in ("prepare", "both"):
        prepare()
    if stage in ("fit", "both"):
        fit()
