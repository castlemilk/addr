"""Learn which shared boundaries are physical folds and which junctions are summits."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .. import roof_segment_model as model
from ..scene_training import atomic_json
from . import roof_face_inputs as data
from .prepare_parallel_folds import compressed, saved

panel, old = data.panel, data.old
WORK = panel.WORK / "calibration"


def training_rows(job):
    split, tile, shard = job
    identity = (
        old.digest(model.layouts.__file__)[:8]
        + old.digest(model.__file__)[:10]
        + old.digest(model.network.__file__)[:10]
        + old.digest(model.field_model.__file__)[:10]
    )
    dest = WORK / (f"{identity}-{split}-{tile}-{shard}.json.gz")
    if dest.is_file():
        return saved(dest)
    rows = []
    folder, spec = data.labels.crests.bern_sets()[tile]
    with np.load(data.labels.FOLDER / split / (tile + "-bern.npz")) as npz:
        ids = sorted(
            (str(uid) for uid in npz["ids"]),
            key=lambda s: hashlib.sha256(("roof-segments/" + s).encode()).digest(),
        )
    selected = set(ids[: (96 if split == "train" else 45)][shard::3])
    for uid, im, roof, g, shift, tri in data.labels.crests.registered_roofs(folder, tile, spec):
        if uid not in selected:
            continue
        layers = old.data.parent_graph(uid, "Bern", im, roof, g)
        base = old.model.compute(im, roof, g, layers)
        field = model.field_model.infer(im, roof, g)
        from .evaluate_roof_faces import face_score, reference_grid

        ref = data.labels.swiss_lines(tri, g, shift)
        grid = reference_grid(im, roof, g, shift, tri)
        options = []
        for name, faces, features, attrs in model.candidates(
            field, roof, g, base["lines"], model.DEFAULT, model.layouts.ImageEdges(im, roof, g)
        ):
            xs, ys = [], []
            strokes = []
            for _, _, q, x in features:
                if x[9] < model.DEFAULT["minFoldM"]:
                    continue
                values = []
                for kind in model.KINDS:
                    arr = np.asarray(ref[kind])
                    if not len(arr):
                        values.append(0)
                        continue
                    ang, sep, share = model.distances(q, arr, g)
                    # A survey line can span multiple graph edges at actual junctions.
                    # Require significant overlap measured along the predicted edge as well.
                    length = np.linalg.norm(q[1] - q[0])
                    plen = np.linalg.norm(arr[:, 1] - arr[:, 0], axis=1)
                    cover = share * np.minimum(plen, length) / length
                    quality = (
                        ang**32 * np.exp(-0.5 * (sep / 0.47) ** 2) * np.minimum(1, cover / 0.75)
                    )
                    values.append(float(quality.max()))
                y = np.argmax(values) if max(values) > 0.40 else 3
                xs.append(x.tolist())
                ys.append(int(y))
                fkind = int(np.argmax(model.classify(x, None)[:3]))
                strokes.append(dict(points=q.round(6).tolist(), kind=model.KINDS[fkind]))
            ps, py = [], []
            peaks = np.asarray(ref["apex"]).reshape(-1, 2)
            for point, x in model.peak_candidates(field, roof, g, strokes, base["apexes"]):
                ps.append(x.tolist())
                py.append(
                    int(len(peaks) > 0 and np.linalg.norm(peaks - point, axis=1).min() * g <= 0.8)
                )
            measures = face_score(grid, faces, g)
            den = max(1, measures["drawn"] + measures["marked"])
            quality = (1.2 * measures["matched"] + 0.8 * measures["at75"]) / den
            options.append(
                dict(x=xs, y=ys, px=ps, py=py, attrs=attrs.tolist(), quality=quality, name=name)
            )
        rows.append(dict(id=uid, options=options))
        if len(rows) == len(selected):
            break
    compressed(dest, rows)
    print(split, tile, shard, len(rows), flush=True)
    return rows


def fit(train, val, key):
    prefix = "" if key == "line" else "p"

    def arrays(rows):
        source = [r for r in rows if r[prefix + "y"]]
        return (np.concatenate([np.asarray(r[prefix + k]) for r in source]) for k in ("x", "y"))

    x, y = arrays(train)
    vx, vy = arrays(val)
    scaler = StandardScaler().fit(x)
    # Rare valleys need equal opportunity to be detected. Class weighting is
    # tuned on the development blocks before applying the same rule worldwide.
    weights = {0: 1.4, 1: 1.7, 2: 3.6, 3: 1} if key == "line" else {0: 1, 1: 2.0}
    learner = LogisticRegression(class_weight=weights, max_iter=800).fit(scaler.transform(x), y)
    prob = learner.predict_proba(scaler.transform(vx))
    subs = []
    for t in np.arange(0.20, 0.71, 0.025):
        est = prob[:, :3].argmax(1) if key == "line" else (prob[:, 1] >= t).astype(int)
        if key == "line":
            v = prob[np.arange(len(est)), est]
            est[v < np.maximum(t, prob[:, 3])] = 3
        fs = []
        for i in [0, 1, 2] if key == "line" else [1]:
            tp = ((vy == i) & (est == i)).sum()
            fs.append(2 * tp / max(1, (vy == i).sum() + (est == i).sum()))
        subs.append((float(np.mean(fs)), float(t)))
    best = max(subs, key=lambda v: (v[0], -abs(v[1] - 0.42)))
    return (
        dict(
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coef=(learner.coef_ if key == "line" else learner.coef_[0]).tolist(),
            intercept=learner.intercept_.tolist()
            if key == "line"
            else float(learner.intercept_[0]),
        ),
        dict(
            train=len(y),
            validation=len(vy),
            classCounts=np.bincount(y).tolist(),
            f1=best[0],
            threshold=best[1],
        ),
    )


def run():
    jobs = [
        (s, t, j)
        for s in ("train", "validation")
        for t, k in data.labels.crests.jobs(s)
        if k == "bern"
        for j in range(3)
    ]
    by = {"train": [], "validation": []}
    import cv2
    import onnxruntime as ort

    ort.disable_telemetry_events()
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(9) as ex:
        for job, rows in zip(jobs, ex.map(training_rows, jobs), strict=True):
            by[job[0]].extend(rows)
    allopt = {k: [o for r in rows for o in r["options"]] for k, rows in by.items()}
    design = np.asarray([o["attrs"] for o in allopt["train"]])
    scaler = StandardScaler().fit(design)
    fit_x = []
    fit_y = []
    for row in by["train"]:
        opts = row["options"]
        x = scaler.transform([o["attrs"] for o in opts])
        y = np.array([o["quality"] for o in opts])
        for i in range(len(x)):
            for j in range(i):
                fit_x.extend([x[i] - x[j], x[j] - x[i]])
                fit_y.extend([y[i] - y[j], y[j] - y[i]])
    est = Ridge(alpha=45.0, fit_intercept=False).fit(fit_x, fit_y)
    w = dict(
        layout=dict(
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coef=est.coef_.tolist(),
            intercept=0,
        )
    )
    stats = {}
    gate = model.unpack(w)["layout"]
    val_choices = [
        max(r["options"], key=lambda o: model.layouts.rank(np.array(o["attrs"]), gate))
        for r in by["validation"]
    ]
    stats["layout"] = {
        "developmentRoofs": len(val_choices),
        "fieldOnly": np.mean([r["options"][0]["quality"] for r in by["validation"]]),
        "selected": np.mean([o["quality"] for o in val_choices]),
    }
    for k in ("line", "peak"):
        w[k], stats[k] = fit(allopt["train"], val_choices, k)
    policy = {
        **model.DEFAULT,
        "typeMinimum": stats["line"]["threshold"],
        "peakMinimum": stats["peak"]["threshold"],
    }
    card = dict(
        version=model.VERSION,
        decoder=old.digest(model.__file__),
        field=old.digest(model.field_model.__file__),
        network=old.digest(model.network.__file__),
        layouts=old.digest(model.layouts.__file__),
        weights=old.digest(model.field_model.WEIGHTS),
        parent=old.digest(old.model.REGISTRATION),
        training=old.digest(panel.OUT / "training.json"),
        classifiers=w,
        policy=policy,
    )
    atomic_json(model.CARD, card)
    atomic_json(
        panel.OUT / "calibration.json",
        dict(
            stats=stats,
            registration=old.digest(model.CARD),
            roofs={k: [r["id"] for r in v] for k, v in by.items()},
        ),
    )
    print(stats, flush=True)


if __name__ == "__main__":
    run()
