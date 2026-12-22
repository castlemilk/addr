"""Compare the two-end photographic actions on separate real and displaced roof creases."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import valley_colour_spans as model
from .. import wing_valley_spans as wings
from . import calibrate_colour_edge_junctions as archive
from . import train_valley_colour_spans as training
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import splits
from .train_wing_valley_spans import survey_lines

WORK = training.WORK


def build(job):
    stage, meta, row = job
    cv2.setNumThreads(1)
    roof, g, _, _, views = photographed(row)
    strip = model.Strip(roof, g, views)
    forest = model.registered()[1]
    refs = survey_lines(row, "valley")
    xs = []
    ys = []
    valid = []
    with np.load(WORK / stage / (row["id"] + ".npz")) as f:
        paths, x, ends = f["paths"], f["x"], f["ends"]
    for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True):
        seed = paths[a]
        _, r, prob = model.two_stop_scores(None, x[a:b], forest)
        pp, xx, v = model.photographed_options(strip, seed, [prob, r.max()])
        # The ninth path represents the shared section, trained under a separate recovery loss.
        xs.append(xx[:8])
        ys.append(training.labels(pp[:8], refs))
        valid.append(v[:8])
    file = WORK / ("photo-" + stage) / (row["id"] + ".npz")
    np.savez_compressed(file, x=xs, y=ys, valid=valid)
    return dict(**meta, photoSample=digest(file))


def actual(job):
    item, meta, row = job
    cv2.setNumThreads(1)
    g = meta["g"]
    outline = Polygon(meta["ring"], meta["holes"])
    _, _, _, _, views = photographed(row)
    capture = item["capture"]
    graph = meta["graph"]
    earlier = item["old"]
    setting = wings.registered()[0]
    legacy = wings.draw(
        graph,
        outline,
        g,
        meta["entries"],
        meta["prior"],
        setting["policy"][capture],
        setting["weights"],
    )
    card, weights = model.previous.registered()
    drawing = model.previous.finish(
        graph, earlier, legacy, outline, g, views, item["plan"], card, weights
    )
    kept = model.previous.branches(drawing)
    old = model.previous.branches(earlier)
    seeds = [
        ("recover", old[e["line"]])
        for e in drawing.get("colourEdgeJunctions", {}).get("changes", [])
        if e["action"] == "withdraw" and e["line"] in old and e["line"] not in kept
    ]
    seeds.extend(
        [
            ("refit", kept[e["line"]])
            for e in earlier.get("confirmedWingCreases", {}).get("changes", [])
            if e["line"] in kept
        ]
    )
    # An entire branch is withheld before the photo model is called. Include regular automatic
    # valley calls from the same development roofs to measure recovery with true and false seeds.
    used = {q["id"] for _, q in seeds}
    available = [q for key, q in kept.items() if key not in used and not wings.protected(q)]
    seeds.extend(("masked", q) for q in available)
    if not seeds:
        return []
    strip = model.Strip(outline, g, views)
    forest = model.registered()[1]
    records = []
    for action, q in seeds:
        seed = model.canonical(np.array(q["points"]) * g)
        batch = model.compact_options(strip, seed, forest)
        if batch is None:
            continue
        pp, x, valid, prob = batch
        cp, cx, cv = model.retention_options(strip, seed, batch)
        records.append(
            dict(
                id=row["id"],
                region=row["spatialGroup"],
                action=action,
                capture=capture,
                x=x.tolist(),
                core=cp.tolist(),
                coreX=cx.tolist(),
                coreValid=cv.tolist(),
                valid=valid.tolist(),
                p=pp.tolist(),
                y=training.labels(pp, survey_lines(row, "valley")).tolist(),
                g=g,
                ref=meta["valley"],
                other=[
                    (np.array(x["points"]) * g).tolist()
                    for x in kept.values()
                    if x["id"] != q["id"]
                ],
            )
        )
    return records


def prepare():

    sets = splits()
    roster = read(WORK / "roster.json")
    data = {k: [] for k in roster}
    for k, rows in roster.items():
        (WORK / ("photo-" + k)).mkdir(exist_ok=True)
        source = {r["id"]: r for r in sets[k]}
        jobs = [(k, r, source[r["id"]]) for r in rows]
        with ProcessPoolExecutor(7) as pool:
            data[k] = list(pool.map(build, jobs, chunksize=2))
        print("Prepared", k, len(data[k]), flush=True)
    write(WORK / "photo-roster.json", data)
    prepare_drawn()


def prepare_drawn():
    import gzip

    source = {r["id"]: r for r in splits()["calibration"]}
    meta = {r["id"]: r for r in archive.cal.rows()}
    with gzip.open(archive.WORK / "development.jsonl.gz", "rt") as f:
        jobs = [(it, meta[it["id"]], source[it["id"]]) for it in map(json.loads, f)]
    with ProcessPoolExecutor(7) as pool:
        actions = [q for items in pool.map(actual, jobs, chunksize=3) for q in items]
    write(WORK / "drawn-development.json", actions)
    print("Natural development decisions", len(actions), flush=True)


def fit():
    roster = read(WORK / "photo-roster.json")
    trainx = []
    trainy = []
    weights = []
    for row in roster["train"]:
        path = WORK / "photo-train" / (row["id"] + ".npz")
        if digest(path) != row["photoSample"]:
            raise ValueError("Training photograph changed")
        with np.load(path) as f:
            x, y, ok = f["x"], f["y"], f["valid"]
        for xx, yy, v in zip(x, y, ok, strict=True):
            if yy[:, 4].max() < 0.20:
                continue
            trainx.extend(xx[v])
            trainy.extend((yy - yy[0])[v])
            weights.extend([1 / np.sqrt(len(x))] * sum(v))
    head = training.fit_head(np.array(trainx), np.array(trainy), np.array(weights), 11, 10)
    w = model.MODEL.with_name(model.MODEL.name + "-photo.npz")
    np.savez_compressed(w, **head)
    rows = []
    for row in roster["calibration"]:
        path = WORK / "photo-calibration" / (row["id"] + ".npz")
        if digest(path) != row["photoSample"]:
            raise ValueError("Validation photograph changed")
        with np.load(path) as f:
            x, y, valid = f["x"], f["y"], f["valid"]
        for xx, yy, v in zip(x, y, valid, strict=True):
            rows.append((model.choice_scores(xx, head), yy, v, row["region"], xx[0, -9]))
    delta = []
    gain = []
    region = []
    base = []
    for score, y, valid, r, _ in rows:
        j = np.where(valid, score, -np.inf).argmax()
        delta.append(y[j] - y[0])
        gain.append(score[j])
        region.append(r)
        base.append(y[0])
    delta = np.array(delta)
    gain = np.array(gain)
    region = np.array(region)
    base = np.array(base)
    candidates = []
    for cut in (0.0, 0.002, 0.006, 0.012, 0.025, 0.04, 0.06, 0.10, 0.18, 2.0):
        use = (gain > cut) & ((base[:, 0] > 0) | (base[:, 4] > 0.20))
        by = {r: delta[use & (region == r)].sum(0) for r in np.unique(region)}
        d = delta[use].sum(0)
        if all(v[0] >= -1 and v[1] >= -1 and v[3] >= -1 for v in by.values()):
            candidates.append(
                (2 * d[0] + d[1] + d[2] + 2 * d[3], cut, d.round(3).tolist(), int(use.sum()))
            )
    _, cut, gain_, modified = max(candidates)
    # Select the retention policy on real withheld and confirmed automatic creases. Evaluate
    # marginal roof coverage with other drawn valleys present, including partial matches.
    from .valley_span_metrics import measure

    natural = read(WORK / "drawn-development.json")
    options = []
    diags = []
    for row in natural:
        xx, pp, valid = np.asarray(row["x"]), np.asarray(row["p"]), np.asarray(row["valid"])
        s = model.choice_scores(xx, head)
        j = int(np.where(valid, s, -np.inf).argmax())
        ref, others = row["ref"], row["other"]
        m = measure(ref, others)
        metrics = []
        for path in pp:
            r = measure(ref, [*others, path])
            metrics.append(
                [
                    len(r["matches"]) - len(m["matches"]),
                    r["coveredM"] - m["coveredM"],
                    r["unsupportedM"] - m["unsupportedM"],
                ]
            )
        # The support model was trained once per branch; probability is included in every option.
        prob = float(xx[0, -11])
        diags.append(
            dict(
                id=row["id"],
                region=row["region"],
                action=row["action"],
                confidence=prob,
                gain=float(s[j]),
                choice=j,
                base=metrics[0],
                model=metrics[j],
                native=metrics[1],
                capture=row["capture"],
            )
        )
    for threshold in np.r_[np.arange(0.10, 0.96, 0.025), 2.0]:
        stats = np.zeros(4)
        for q in diags:
            if q["action"] not in ("recover", "masked") or q["confidence"] < threshold:
                continue
            hit, covered, unsupported = q["model"]
            stats += [hit, 1 - hit, covered, unsupported]
        hits, false, covered, unsupported = stats
        if false <= max(1, hits) and covered >= unsupported:
            options.append(
                (
                    3 * hits - 2.5 * false + covered - 0.8 * unsupported,
                    float(threshold),
                    stats.round(3).tolist(),
                )
            )
    _, restore, natural_metrics = max(options, key=lambda o: (o[0], o[1]))
    card = dict(
        version="visible-span-actions-v1",
        weights=digest(w),
        parent=digest(model.MODEL.with_suffix(".json")),
        threshold=cut,
        restore=restore,
        rows=len(trainx),
        displacedCalibrationCases=len(rows),
        calibrationChanges=modified,
        calibrationGains=gain_,
        drawnDevelopment=dict(count=len(diags), recovered=natural_metrics),
        photoRoster=digest(WORK / "photo-roster.json"),
    )
    write(WORK / "drawn-decisions.json", diags)
    write(model.MODEL.with_name(model.MODEL.name + "-photo.json"), card)
    print(json.dumps(card), flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["both", "prepare", "drawn", "fit"], nargs="?", default="both")
    stage = p.parse_args().stage
    if stage in ("both", "prepare"):
        prepare()
    if stage == "drawn":
        prepare_drawn()
    if stage in ("both", "drawn", "fit"):
        fit()
