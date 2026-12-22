"""Train family selection on separate roofs and select its operating points on calibration alone."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_shape_model as model
from ..scene_training import atomic_json
from . import calibrate_roof_fold_refinement as dev
from . import roof_shape_roster as roster
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays

OUT, WORK = roster.OUT, roster.WORK
fit = dev.fit
METRICS = ("matches", "false", "coveredM", "full")
MODES = fit.MODES


def source(job):
    a, t, i, _ = job
    return fit.WORK / "development" / f"{a}-{t}-{i}.json.gz"


def packet_path(job):
    a, t, i, _ = job
    return WORK / "development" / f"{a}-{t}-{i}.json.gz"


def packet(job):
    a, t, i, _ = job
    src = source(job)
    original = {r["id"]: r for r in saved(fit.prev.fit.dev.path(job))["rows"]}
    stamp = [
        model.DIGEST(model.shapes.__file__),
        model.DIGEST(model.previous.CARD),
        model.DIGEST(src),
        model.DIGEST(model.shapes.observed.__file__),
    ]
    dst = packet_path(job)
    if dst.exists() and saved(dst)["stamp"] == stamp:
        return
    tile = fit.prev.fit.roster.tile_surface(t)
    rows = []
    for r in saved(src):
        row = dict(id=r["id"], split=r["split"])
        rows.append(row)
        if "aerial" not in r:
            continue
        roof, g, _, surface, ref = fit.context(original[r["id"]], tile)
        path = fit.prev.fit.dev.WORK / "training-photos" / (r["id"] + ".png")
        if model.DIGEST(path) != original[r["id"]]["image"]:
            raise ValueError("Changed training pixels")
        with Image.open(path) as im:
            for mode, h in zip(MODES, (None, surface), strict=True):
                if mode not in r:
                    continue
                base = model.previous.revise(im, roof, g, r[mode], h)
                actual, opts = model.inputs(im, roof, g, base, h)
                if actual != mode:
                    raise ValueError("Input modality differs")
                old = dev.metrics(base, ref, g)
                row[mode] = dict(before=old.tolist(), options=[])
                for family, graph, x in opts:
                    new = dev.metrics(graph, ref, g)
                    row[mode]["options"].append([family, x.tolist(), (new - old).tolist()])
    compressed(dst, dict(stamp=stamp, rows=rows))
    print(a, t, i, len(rows), flush=True)


def arrays(forest):
    roots = []
    counts = []
    fs = []
    ts = []
    left = []
    right = []
    vs = []
    start = 0
    for est in forest.estimators_:
        tree = est.tree_
        roots.append(start)
        counts.append(tree.max_depth)
        fs.extend(tree.feature)
        ts.extend(tree.threshold)
        left.extend(tree.children_left + start)
        right.extend(tree.children_right + start)
        vs.extend(tree.value[:, :, 0])
        start += tree.node_count
    return dict(
        roots=np.asarray(roots, "i4"),
        depth=np.asarray(max(counts)),
        features=np.asarray(fs, "i2"),
        threshold=np.asarray(ts),
        left=np.asarray(left, "i4"),
        right=np.asarray(right, "i4"),
        values=np.asarray(vs),
    )


def validation(rows, mode, head, families=None):
    opts = []
    for r in rows:
        inp = r.get(mode, {}).get("options", [])
        if not inp:
            continue
        pred = model.estimates([x for _, x, _ in inp], head)
        opts.append((inp, pred))
    policy = {}
    cal = {}
    cuts = np.r_[0.0, np.arange(0.25, 8.01, 0.25), 9, 11, 13, 16, 20, 25, 30]
    if families is not None:
        cuts = np.r_[np.arange(-3.0, 0.0, 0.25), cuts]
    for name in model.shapes.FAMILIES if families is None else families:
        ranked = []
        for inp, pred in opts:
            scores = model.merit(pred)
            ids = [i for i, q in enumerate(inp) if q[0] == name]
            if ids:
                i = max(ids, key=lambda j: scores[j])
                ranked.append((scores[i], inp[i][2]))
        best = None
        for cut in cuts:
            use = [d for s, d in ranked if s >= cut]
            if len(use) < 4:
                continue
            delta = np.sum(use, axis=0)
            hits, fp, length, full = delta
            if name.startswith("single-plane"):
                safe = hits >= 0 and length >= -0.25 and fp <= -2 and full >= 0
            else:
                safe = hits >= 1 and fp <= max(0, hits * 0.34) and length >= 0 and full >= 0
            if not safe:
                continue
            # Select broad repeatable gains, with a tie in favor of the stricter operating point.
            key = (float(model.merit(delta)), float(cut))
            if best is None or key > best[0]:
                best = key, len(use), delta.tolist()
        policy[name] = None if best is None else best[0][1]
        cal[name] = dict(used=best[1], delta=best[2]) if best else dict(used=0)
    selected = []
    for inp, pred in opts:
        i = model.choose(inp, pred, policy)
        if i is not None:
            selected.append(inp[i][2])
    return policy, dict(
        byFamily=cal,
        selected=len(selected),
        delta=np.sum(selected, axis=0).tolist() if selected else [0] * 4,
    )


def train():
    packets = [saved(packet_path(j)) for j in fit.prev.fit.dev.batches()]
    geometry = model.DIGEST(model.shapes.__file__)
    if any(p["stamp"][0] != geometry for p in packets):
        raise ValueError("Mixed feature versions")
    rows = [r for p in packets for r in p["rows"]]
    tr = [r for r in rows if r["split"] == "train"]
    cal = [r for r in rows if r["split"] == "calibration"]

    def ids(group):
        return {r["id"] for r in group}

    known = {r["id"] for r in saved(roster.prior.OUT / "drawings.json.gz")}
    for cfg in roster.SHEETS.values():
        known.update(
            r["id"] for group in saved(cfg.out / "footprints.json.gz").values() for r in group
        )
    if len(rows) != len(ids(rows)) or ids(rows) & known:
        raise ValueError("Physical building reused")
    policies = {}
    summary = {}
    weights = {}
    for mode in MODES:
        cases = [(r["id"], oo) for r in tr if (oo := r.get(mode, {}).get("options", []))]
        x = np.asarray([v for _, oo in cases for _, v, _ in oo])
        y = np.asarray([d for _, oo in cases for _, _, d in oo])
        sw = np.asarray([1 / np.sqrt(len(oo)) for _, oo in cases for _ in oo])
        forest = ExtraTreesRegressor(
            n_estimators=96,
            max_depth=11,
            min_samples_leaf=5,
            max_features=0.82,
            random_state=4707,
            n_jobs=2,
        )
        # Keep metre-valued targets commensurate with line counts when placing tree splits.
        scale = np.array([1.0, 1.0, 0.18, 0.75])
        forest.fit(x, y * scale, sample_weight=sw)
        head = arrays(forest)
        head["values"] /= scale
        if not np.allclose(
            model.estimates(x[::23], head), forest.predict(x[::23]) / scale, atol=1e-8
        ):
            raise ValueError("Saved inference differs from fitted forest")
        weights.update({mode + "_" + k: v for k, v in head.items()})
        policies[mode], score = validation(cal, mode, head)
        summary[mode] = dict(trainingRoofs=len(cases), trainingProposals=len(x), calibration=score)
        print(mode, policies[mode], score, flush=True)
    save_arrays(model.WEIGHTS, **weights)
    packet = dict(
        trainingIds=sorted(ids(tr)),
        calibrationIds=sorted(ids(cal)),
        metrics=METRICS,
        results=summary,
        policy=policies,
        featureHash=geometry,
    )
    atomic_json(OUT / "training.json", packet)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "fit"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5, initializer=fit.prev.fit.roster.init) as pool:
            list(pool.map(packet, fit.prev.fit.dev.batches()))
    else:
        train()
