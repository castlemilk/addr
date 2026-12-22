"""Learn interior valley arms and joint meetings from separate aerial survey tiles."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import roof_branch_candidates as core
from .. import roof_form_router as router
from .. import roof_shadow_planes as parent
from . import train_pitch_meetings as prior
from .branch_plane_sources import OUT, WORK
from .validate_valley_geographies import digest, write

MODEL = parent.MODEL.with_name("branch-planes-v1")


def family_of(photo, roof, g):
    """Use the same image routing as prediction. No family input from survey labels."""
    reader = router.RoofImage(photo, roof, g)
    form = reader.features()
    if form is None:
        return
    card, weights = router.model.registered()
    low, mixed, pitch = router.model.probabilities("family", form[None], weights)[0]
    if low >= card["relief"]["familyCut"]:
        relief = router.model.probabilities("relief", reader.relief_features()[None], weights)[0, 1]
        if relief >= card["relief"]["reliefCut"]:
            return
    if pitch >= max(mixed, low):
        return "pitched"
    if mixed > low:
        return "mixed"


def targets(p, s, r):
    valleys = prior.survey_lines(r, "valley")
    wrong = np.vstack([prior.survey_lines(r, k) for k in ("hip", "ridge", "terrace-step", "step")])
    arms = p[:, [[0, 1], [0, 2]]].reshape(-1, 2, 2)
    valid = prior.reference_pairs(arms, valleys).reshape(len(p), 2, len(valleys))
    bad = prior.reference_pairs(arms, wrong).reshape(len(p), 2, len(wrong))
    pair = np.zeros(len(p), bool)
    if len(valleys) > 1:
        close = (
            np.linalg.norm(valleys[:, None, :, None] - valleys[None, :, None, :], axis=-1).min(
                (2, 3)
            )
            <= 0.55
        )
        np.fill_diagonal(close, False)
        pair = ((valid[:, 0] @ close) & valid[:, 1]).any(1)
    yp = np.column_stack([pair, valid.any((1, 2)), bad.any((1, 2))])
    ys = np.column_stack(
        [prior.reference_pairs(s, valleys).any(1), prior.reference_pairs(s, wrong).any(1)]
    )
    return yp, ys


def example(r, stamp):
    path = WORK / "bank" / (r["id"] + ".npz")
    if path.exists():
        with np.load(path) as data:
            if data["stamp"].item() == stamp:
                return json.loads(data["summary"].item())
    photo = prior.image(r)
    g = r["metresPerPixel"]
    roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    if not roof.is_valid:
        return
    family = family_of(photo, roof, g)
    if not family:
        return
    fit = core.edge.planes.registration.locate(photo, roof, g)
    off = np.array(fit["offset"] if fit else [0.0, 0.0])
    ctx = core.context(photo, roof, g, off, family == "mixed")
    if not ctx:
        return
    p, s = core.candidates(ctx)
    if not len(s):
        return
    xs = core.branch_features(ctx, s)
    if xs is None:
        return
    xp = core.pair_features(ctx, p) if len(p) else np.empty((0, 0), dtype="f4")
    yp, ys = targets(p, s, r)
    info = dict(
        uid=r["id"],
        family=family,
        pairs=len(xp),
        both=int(yp[:, 0].sum()),
        lines=len(s),
        hits=int(ys[:, 0].sum()),
    )
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, xp=xp, xs=xs, yp=yp, ys=ys, summary=json.dumps(info), stamp=stamp)
    path.with_suffix(".tmp").replace(path)
    return info


def collect():
    train, _ = prior.groups()
    folder = WORK / "bank"
    folder.mkdir(parents=True, exist_ok=True)
    source = digest(prior.src.OUT / "train-annotations.jsonl.gz")
    code = digest(Path(core.__file__))
    stamp = source + code
    records = []
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        for i, b in enumerate(pool.map(partial(example, stamp=stamp), train, chunksize=5), 1):
            if b:
                records.append(b)
            if i % 100 == 0:
                print(
                    i,
                    len(records),
                    sum(q["both"] for q in records),
                    sum(q["hits"] for q in records),
                    flush=True,
                )
    if digest(Path(core.__file__)) != code:
        raise ValueError("Candidate generation changed")
    write(
        folder / "index.json",
        dict(stamp=stamp, files={r["uid"]: digest(folder / (r["uid"] + ".npz")) for r in records}),
    )
    families = {}
    for k in ("pitched", "mixed"):
        batch = [r for r in records if r["family"] == k]
        families[k] = dict(
            roofs=len(batch),
            **{j: sum(x[j] for x in batch) for j in ["pairs", "both", "lines", "hits"]},
        )
    print(families, flush=True)
    write(
        OUT / "training.json",
        dict(
            tiles=sorted({r["spatialGroup"] for r in train}),
            source=source,
            code=code,
            roster=len(train),
            families=families,
            index=digest(folder / "index.json"),
        ),
    )


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .validate_valley_geographies import read

    folder = WORK / "bank"
    info = read(OUT / "training.json")
    seal = read(folder / "index.json")
    if info["index"] != digest(folder / "index.json") or info["code"] != digest(
        Path(core.__file__)
    ):
        raise ValueError("Stale evidence")
    tables = {"p": [], "s": []}
    rng = np.random.default_rng(934)
    for uid, sha in seal["files"].items():
        file = folder / (uid + ".npz")
        if digest(file) != sha:
            raise ValueError("Changed training rows")
        with np.load(file) as b:
            for k, limit in [("p", 64), ("s", 94)]:
                x, y = b["x" + k], b["y" + k]
                if not len(x):
                    continue
                # Include near misses, hips, crests and terrace steps as hard negatives.
                hard = y.any(1)
                soft = np.flatnonzero(~hard)
                idx = np.r_[
                    np.flatnonzero(hard), rng.choice(soft, min(len(soft), limit), replace=False)
                ]
                tables[k].append((x[idx], y[idx]))
    weights = {}
    heads = {}
    for k, samples in tables.items():
        x = np.vstack([p[0] for p in samples])
        y = np.vstack([p[1] for p in samples])
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite evidence")
        print(k, x.shape, int(y[:, 0].sum()), flush=True)
        w = np.where(y[:, 0], 14 if k == "p" else 6, 1 + y[:, -1])
        classifier = HistGradientBoostingClassifier(
            max_iter=152 if k == "p" else 185,
            max_depth=7,
            max_leaf_nodes=19 if k == "p" else 26,
            learning_rate=0.094,
            l2_regularization=1.5,
            min_samples_leaf=14,
            random_state=431,
            early_stopping=False,
        )
        replicated = np.repeat(np.arange(len(x)), w)
        classifier.fit(x[replicated], y[replicated, 0])
        tree = prior.export(classifier)
        np.testing.assert_allclose(
            prior.model.parent.probability(x[::53], tree),
            classifier.predict_proba(x[::53])[:, 1],
            atol=1e-6,
        )
        weights.update({k + "_" + name: value for name, value in tree.items()})
        heads[k] = dict(rows=len(x), features=x.shape[1], positive=int(y[:, 0].sum()))
    dest = MODEL.with_suffix(".npz")
    prior.write_atomic_npz(dest, weights)
    write(
        OUT / "trained.json",
        dict(
            version=MODEL.name,
            sha256=digest(dest),
            parent=parent.weights()[0]["sha256"],
            train=info,
            heads=heads,
        ),
    )
    print(digest(dest), flush=True)


def validate(job):
    from .. import roof_branch_planes as model
    from .plane_intersection_sources import WORK as prev
    from .validate_valley_geographies import read

    r, sha = job
    path = prev / "dev" / (r["id"] + ".json")
    if digest(path) != sha:
        raise ValueError("Stale development drawing")
    z = read(path)
    photo = prior.image(r)
    g = z["g"]
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    graph = z["graph"]
    for stage in [model.planes, parent.parent, parent]:
        graph = stage.revise(graph, photo, shape, g)
    q = model.propose(graph, photo, shape, g, model.load_trees())
    dest = WORK / "dev" / path.name
    write(dest, dict(graph=graph, shape=z["shape"], g=g, q=q))
    return r["id"], digest(dest)


def prepare():
    from .plane_intersection_sources import WORK as prev
    from .validate_valley_geographies import read

    _, dev = prior.groups()
    info = read(OUT / "trained.json")
    seal = read(prev / "dev/seal.json")
    if (
        digest(MODEL.with_suffix(".npz")) != info["sha256"]
        or seal["weights"] != parent.planes.weights()[0]["sha256"]
    ):
        raise ValueError("Changed weights")
    jobs = [(r, seal["files"][r["id"]]) for r in dev if r["id"] in seal["files"]]
    (WORK / "dev").mkdir(exist_ok=True)
    files = {}
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(validate, jobs, chunksize=4), 1):
            files[uid] = sha
            if i % 100 == 0:
                print(i, flush=True)
    write(WORK / "dev/seal.json", dict(weights=info["sha256"], files=files))
    print(len(files), flush=True)


def finish_example(job):
    from .. import roof_branch_planes as model
    from .validate_valley_geographies import read
    from .valley_span_metrics import measure

    row, sha = job
    path = WORK / "dev" / (row["id"] + ".json")
    if digest(path) != sha:
        raise ValueError("Changed calibration graph")
    z = read(path)
    g = z["g"]
    b, q = z["graph"], z["q"]
    if not q:
        return
    shape = Polygon(z["shape"]["ring"], z["shape"]["holes"])
    choices = model.choices(b, shape, g, q)
    if not choices:
        return
    ctx = model.observe(b, prior.image(row), shape, g)
    x = model.describe(b, shape, g, choices, ctx, q)
    if x is None:
        return
    refs = prior.survey_lines(row, "valley")

    def metric(h):
        s = measure(refs.tolist(), prior.cal.judge.metric_lines(parent.planes.base.previous(h), g))
        return np.array([len(s["matches"]), s["coveredM"], s["unsupportedM"]])

    initial = metric(b)
    deltas = []
    for kind, _, line, h in choices:
        if kind == "existing":
            others = {**b, "lines": [u for u in b["lines"] if u is not line]}
            diff = initial - metric(others)
        else:
            diff = metric(h) - initial
        deltas.append(diff)
    return dict(
        id=row["id"],
        tile=row["spatialGroup"],
        x=x.tolist(),
        delta=np.asarray(deltas).tolist(),
        options=[(kind, score, segment_line["id"]) for kind, score, segment_line, _ in choices],
    )


def finish_table():
    from .validate_valley_geographies import read

    seal = read(WORK / "dev/seal.json")
    if seal["weights"] != digest(MODEL.with_suffix(".npz")):
        raise ValueError("Stale input")
    jobs = [(r, seal["files"][r["id"]]) for r in prior.groups()[1] if r["id"] in seal["files"]]
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        rows = [r for r in pool.map(finish_example, jobs, chunksize=6) if r]
    write(WORK / "decision.json", rows)
    print("choice roofs", len(rows), "options", sum(len(r["x"]) for r in rows))


def train_decisions():
    """Estimate final fit and partial support with spatially held-out predictions."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .validate_valley_geographies import read

    rows = read(WORK / "decision.json")
    x = np.vstack([r["x"] for r in rows]).astype("f4")
    d = np.vstack([r["delta"] for r in rows])
    tile = np.repeat([r["tile"] for r in rows], [len(r["x"]) for r in rows])
    uid = np.repeat([r["id"] for r in rows], [len(r["x"]) for r in rows])
    scores = {}
    weights = {}
    labels = {"match": d[:, 0] > 0, "keep": (d[:, 0] > 0) | (d[:, 1] > 0.4)}

    def learner(x, y):
        return HistGradientBoostingClassifier(
            max_iter=74,
            max_depth=3,
            max_leaf_nodes=5,
            min_samples_leaf=15,
            learning_rate=0.08,
            l2_regularization=2.4,
            random_state=928,
            early_stopping=False,
        ).fit(x, y)

    for name, y in labels.items():
        pred = np.zeros(len(x))
        for key in sorted(set(tile)):
            fit = tile != key
            pred[~fit] = learner(x[fit], y[fit]).predict_proba(x[~fit])[:, 1]
        clf = learner(x, y)
        w = prior.export(clf)
        np.testing.assert_allclose(
            prior.model.parent.probability(x, w), clf.predict_proba(x)[:, 1], atol=1e-6
        )
        scores[name] = pred
        weights.update({name + "_" + k: v for k, v in w.items()})
    prior.write_atomic_npz(MODEL.with_name("branch-decisions-v1.npz"), weights)
    np.savez(WORK / "oof.npz", uid=uid, tile=tile, x=x, d=d, **scores)
    print(
        len(x),
        len(set(uid)),
        len(set(tile)),
        labels["match"].sum(),
        labels["keep"].sum(),
        flush=True,
    )


def calibrate():
    from itertools import product

    from .. import roof_branch_planes as model
    from .validate_valley_geographies import read

    with np.load(WORK / "oof.npz") as z:
        uid, x, d, match, keep = [z[k] for k in ("uid", "x", "d", "match", "keep")]
    groups = [np.flatnonzero(uid == a) for a in np.unique(uid)]
    results = []
    baseline = dict(corner=0.9, sibling=1.1, attached=1.1, weakKeep=0.0, weakMatch=0.0)

    def assess(knobs):
        policy = {**baseline, **knobs}
        new = []
        review = []
        for ids in groups:
            a, w = model.select(x[ids], match[ids], keep[ids], policy)
            if a is not None:
                new.append(ids[a])
            review.extend(ids[w].tolist())
        hits, covered, unsupported = d[new].sum(0)
        loss, short, extra = d[review].sum(0)
        return dict(
            policy=policy,
            new=len(new),
            review=len(review),
            hits=int(hits),
            lost=int(loss),
            false=int(len(new) - hits),
            withdrawn=int(len(review) - loss),
            covered=round(float(covered - short), 4),
            unsupported=round(float(unsupported - extra), 4),
            short=round(float(short), 4),
        )

    for a, b, c in product(
        [0.5, 0.55, 0.60, 1.1], [0.28, 0.32, 0.36, 0.4, 1.1], [0.86, 0.90, 0.94]
    ):
        results.append(assess(dict(sibling=a, attached=b, corner=c)))
    best = max(
        results,
        key=lambda r: (
            r["hits"] - 1.5 * r["false"],
            r["covered"] - r["unsupported"],
            -abs(r["policy"]["corner"] - 0.90),
        ),
    )
    curves = [
        assess({**best["policy"], "weakKeep": k, "weakMatch": m})
        for k, m in product([0.0, 0.14, 0.20, 0.26, 0.30, 0.34], [0.06, 0.10, 0.14, 0.18])
    ]
    safe = [r for r in curves if r["lost"] == 0 and r["short"] < 0.55]
    final = max(safe, key=lambda r: (r["withdrawn"], r["covered"], -r["unsupported"]))
    table = OUT / "calibration.json"
    write(table, dict(decisions=results, review=curves, selected=final))
    _, dev = prior.groups()
    info = read(OUT / "trained.json")
    info["calibration"] = dict(
        tiles=sorted({r["spatialGroup"] for r in dev}),
        roster=len(dev),
        available=len(read(WORK / "dev/seal.json")["files"]),
        choiceRoofs=len(groups),
        options=len(x),
        source=digest(prior.src.OUT / "calibration-annotations.jsonl.gz"),
        table=digest(table),
        outOfTile=final,
    )
    info["policy"] = final["policy"]
    info["decisions"] = digest(model.DECISIONS)
    if info["sha256"] != digest(MODEL.with_suffix(".npz")):
        raise ValueError("Weights changed")
    write(MODEL.with_suffix(".json"), info)
    print(final, flush=True)


if __name__ == "__main__":
    import argparse

    tasks = (collect, fit, prepare, finish_table, train_decisions, calibrate)
    stages = {task.__name__: task for task in tasks}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
