"""Fit aerial-only valley candidates and simple roofs, then choose thresholds on separate buildings."""

import argparse
import hashlib
import inspect
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import aerial_valley_model as model
from ..scene_training import atomic_json
from . import aerial_valley_roster as roster
from . import fit_roof_wing_channels as old
from . import valley_span_metrics as spans
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import matching

WORK, OUT = roster.WORK, roster.ROOT
PHOTO = old.prep.fit.prev.fit.dev.WORK / "training-photos"
PARTS = old.prep.fit.prev.fit.dev.batches


def training_examples(refs, uid, g):
    """Sample both roles with identical offsets and source tags to learn image evidence at a fold."""
    groups = [*refs["valley"], *refs["ridge"], *refs["hip"]]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "big"))
    rows = []
    tags = (
        "mapped seam",
        "endpoint",
        "photo",
        "face",
        "ridge-end",
        "opposing slopes",
        "hip reassessment",
        "ridge reassessment",
    )
    for path in groups:
        p = np.array(path, dtype=float)
        v = p[1] - p[0]
        length = np.linalg.norm(v)
        if not 0.9 < length * g < 33:
            continue
        u = v / length
        n = u[::-1] * [-1, 1]
        for error in (0.12, 0.40):
            q = (
                p
                + rng.normal(0, error, (2, 1)) * n / g
                + rng.normal(0, min(0.55, length * g * 0.12), (2, 1)) * u / g
            )
            rows.append(
                dict(points=q.tolist(), sources=[str(rng.choice(tags))], uid=None, head=[], tail=[])
            )
    return rows


def path(job):
    return WORK / "development" / f"{job[0]}-{job[1]}-{job[2]}.json.gz"


def feature_stamp():
    source = inspect.getsource(training_examples) + inspect.getsource(packet)
    return hashlib.sha256(source.encode()).hexdigest()


def packet(job):
    stamp = [
        model.DIGEST(f)
        for f in (
            model.__file__,
            model.geometry.__file__,
            old.path(job),
            old.prep.source(job),
            model.maps.IMAGE,
            model.optical.IMAGE,
            model.detector.IMAGE,
            model.detector.__file__,
            model.drainage.IMAGE,
            model.drainage.__file__,
        )
    ]
    stamp.append(feature_stamp())
    dst = path(job)
    if dst.exists() and saved(dst)["sources"] == stamp:
        return
    raw = {r["id"]: r for r in saved(old.prep.source(job))}
    original = {r["id"]: r["image"] for r in saved(old.prep.fit.prev.fit.dev.path(job))["rows"]}
    out = []
    for r in saved(old.path(job))["rows"]:
        uid, g = r["id"], r["g"]
        source = raw[uid]
        roof = Polygon(source["ring"], source["holes"])
        graph = r["aerial"]["graph"]
        # The registered v48.1 aerial policy retains this v47 drawing for every development roof.
        policy = model.previous.registered()["policy"]["aerial"]
        if (
            any(c is not None for c in policy.values())
            or model.DIGEST(PHOTO / (uid + ".png")) != original[uid]
        ):
            raise ValueError("Unregistered development photo or baseline")
        extras = training_examples(r["ref"], uid, g) if job[0] != "calibration" else []
        with Image.open(PHOTO / (uid + ".png")) as im:
            opts, rx, x = model.observations(im, roof, g, graph, extras)
        ref = {k: np.array(v).reshape(-1, 2, 2) * g for k, v in r["ref"].items()}
        pts = np.array([q["points"] for q in opts]).reshape(-1, 2, 2) * g
        hit = matching(ref["valley"], pts)
        other = matching(np.concatenate([ref["ridge"], ref["hip"]]), pts)
        whole = np.zeros(len(opts))
        ri, ci = np.nonzero(hit)
        for a, b in zip(ri, ci, strict=True):
            t, p = ref["valley"][a], pts[b]
            err = min(np.linalg.norm(t - o, axis=1).max() for o in (p, p[::-1]))
            whole[b] = max(whole[b], float(np.exp(-0.5 * (err / 0.85) ** 2)))
        simple = not len(ref["valley"]) and not len(ref["hip"]) and len(ref["ridge"]) <= 1
        out.append(
            dict(
                id=uid,
                split=job[0],
                tile=job[1],
                g=g,
                ring=source["ring"],
                holes=source["holes"],
                graph=graph,
                ref=r["ref"]["valley"],
                crests=dict(ridge=r["ref"]["ridge"], hip=r["ref"]["hip"]),
                simple=simple,
                root=rx.tolist(),
                candidates=opts[: len(opts) - len(extras)],
                x=np.round(x, 6).tolist(),
                y=np.column_stack([hit.any(0), other.any(0), whole]).tolist(),
                reach=int(hit[:, : len(opts) - len(extras)].any(1).sum()),
            )
        )
    dst.parent.mkdir(exist_ok=True, parents=True)
    compressed(dst, dict(sources=stamp, rows=out))
    print(job[:3], len(out), sum(len(r["x"]) for r in out), flush=True)


def load():
    files = [(path(j), old.path(j), old.prep.source(j)) for j in PARTS()]
    packets = [saved(p) for p, _, _ in files]
    for (_, baseline, source), pack in zip(files, packets, strict=True):
        if pack["sources"] != [
            model.DIGEST(f)
            for f in (
                model.__file__,
                model.geometry.__file__,
                baseline,
                source,
                model.maps.IMAGE,
                model.optical.IMAGE,
                model.detector.IMAGE,
                model.detector.__file__,
                model.drainage.IMAGE,
                model.drainage.__file__,
            )
        ] + [feature_stamp()]:
            raise ValueError("Changed proposal generation")
    rows = [r for b in packets for r in b["rows"]]
    tr = [r for r in rows if r["split"] != "calibration"]
    ca = [r for r in rows if r["split"] == "calibration"]
    split = json.loads((old.OUT / "training.json").read_bytes())
    if (
        {r["id"] for r in tr} != set(split["trainingIds"])
        or {r["id"] for r in ca} != set(split["calibrationIds"])
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Development split differs")
    return tr, ca


def train():
    tr, ca = load()
    xr = np.array([r["root"] for r in tr])
    yr = np.array([[bool(r["ref"]), r["simple"]] for r in tr], float)
    x = np.array([q for r in tr for q in r["x"]])
    y = np.array([q for r in tr for q in r["y"]])
    w = np.array(
        [
            (1 if i < len(r["candidates"]) else 0.56)
            / np.sqrt(max(8, len(r["candidates"])) / 24)
            * (1.45 if r["simple"] else 1)
            for r in tr
            for i in range(len(r["x"]))
        ]
    )
    w *= np.where(y[:, 0] > 0, 7, np.where(y[:, 1] > 0, 1.6, 1.0))
    models = {}
    for name, a, b, weight, leaf in (("roof", xr, yr, np.ones(len(yr)), 4), ("line", x, y, w, 4)):
        tree = ExtraTreesRegressor(
            n_estimators=112,
            min_samples_leaf=leaf,
            max_features=0.78,
            max_depth=18,
            random_state=4903,
            n_jobs=4,
        )
        tree.fit(a, b, sample_weight=weight)
        saved_tree = old.prep.arrays(tree)
        np.testing.assert_allclose(
            model.estimate(a[::17], saved_tree), tree.predict(a[::17]), atol=1e-8
        )
        models.update({name + "_" + k: v for k, v in saved_tree.items()})
    save_arrays(model.WEIGHTS, **models)

    def stats(rows):
        return dict(
            roofs=len(rows),
            valleyRoofs=sum(bool(r["ref"]) for r in rows),
            simpleRoofs=sum(r["simple"] for r in rows),
            proposals=sum(len(r["candidates"]) for r in rows),
            augmentedTrainingLines=sum(len(r["x"]) - len(r["candidates"]) for r in rows),
            positiveOptions=sum(sum(p[0] for p in r["y"]) for r in rows),
            reachable=sum(r["reach"] for r in rows),
            marked=sum(len(r["ref"]) for r in rows),
        )

    atomic_json(
        OUT / "training.json",
        dict(
            trainingIds=sorted(r["id"] for r in tr),
            calibrationIds=sorted(r["id"] for r in ca),
            training=stats(tr),
            calibration=stats(ca),
            sources=model.signature(),
        ),
    )
    print("Training", stats(tr), "Calibration", stats(ca), flush=True)


def metrics(r, graph):
    g = r["g"]
    true = np.array(r["ref"]).reshape(-1, 2, 2) * g
    out = (
        np.array([q["points"] for q in graph["lines"] if q["kind"] == "valley"]).reshape(-1, 2, 2)
        * g
    )
    m = spans.measure(true.tolist(), out.tolist())
    return np.array(
        [
            len(m["matches"]),
            len(out) - len(m["matches"]),
            m["coveredM"],
            len(m["whole"]),
            (len(out) if r["simple"] else 0),
            len(true) - len(m["matches"]),
        ]
    )


def annotations(rows):
    weights = model.heads(model.DIGEST(model.WEIGHTS))
    return [model.probabilities(r["root"], r["x"], weights) for r in rows]


def pruning(rows, pred):
    baseline = [metrics(r, r["graph"]) for r in rows]
    cases = [
        (i, r, form, model.rank(form, pr), {})
        for i, (r, (form, pr)) in enumerate(zip(rows, pred, strict=True))
        if any(q["uid"] for q in r["candidates"])
    ]

    def check(policy):
        delta = np.zeros(6)
        for i, r, form, score, cache in cases:
            hide = tuple(model.removals(r["candidates"], form, score, policy))
            if not hide:
                continue
            if hide not in cache:
                new = {
                    **r["graph"],
                    "lines": [q for q in r["graph"]["lines"] if q["id"] not in hide],
                }
                cache[hide] = metrics(r, new) - baseline[i]
            delta += cache[hide]
        return delta

    def key(delta):
        if delta[0] < 0 or delta[3] < 0:
            return -np.inf
        return -2.5 * delta[1] - 2.0 * delta[4] + 0.15 * delta[2]

    best = None
    for simple, anymax, remove in product(
        (0.03, 0.15, 0.30, 0.48, 0.68, 0.86, 1.01),
        (0.12, 0.30, 0.50, 0.75, 0.88),
        (0.06, 0.14, 0.27, 0.50, 0.9),
    ):
        policy = dict(
            simple=simple,
            anyMax=anymax,
            remove=remove,
            contrary=2,
            contraryCut=0,
            add=2,
            anyMin=0,
            maxAdds=2,
        )
        delta = check(policy)
        rank = (key(delta), simple, -anymax, -remove)
        if best is None or rank > best[0]:
            best = rank, policy, delta
    _, base, _ = best
    best = None
    for contrary, cut in product(
        (-0.035, 0.0, 0.035, 0.09, 0.16, 0.30, 2.0), (0.012, 0.027, 0.052, 0.08, 0.13, 0.22, 0.36)
    ):
        policy = {**base, "contrary": contrary, "contraryCut": cut}
        delta = check(policy)
        rank = (key(delta), contrary, -cut)
        if best is None or rank > best[0]:
            best = rank, policy, delta
    return best[1], best[2]


def calibration_row(job):
    r, form, pr, policy = job
    roof = Polygon(r["ring"], r["holes"])
    opts = r["candidates"]
    g = r["g"]
    graph, _ = model.revise_graph(r["graph"], roof, g, opts, form, pr, policy)
    first = metrics(r, r["graph"])
    current = metrics(r, graph) - first
    line_scores = model.drawing_scores(opts, form, pr)
    protected = set()
    for kind, lines in r["crests"].items():
        prev = [q for q in r["graph"]["lines"] if q["kind"] == kind]
        truth = np.asarray(lines).reshape(-1, 2, 2) * g
        drawn = np.asarray([q["points"] for q in prev]).reshape(-1, 2, 2) * g
        protected.update(
            prev[j]["id"] for _, j in spans.line_match_pairs(truth.tolist(), drawn.tolist())
        )
    accepted = {}
    for i in np.argsort(-line_scores, kind="stable"):
        if line_scores[i] < 0.025:
            break
        q = opts[i]
        group = model.family(q)
        if q["uid"] or group in accepted:
            continue
        trial = model.geometry.attach(graph, q, roof, g, line_scores[i])
        if trial is None or not model.previous.previous.valid(trial, roof, g):
            continue
        accepted[group] = dict(
            score=float(line_scores[i]),
            delta=(metrics(r, trial) - metrics(r, graph)).tolist(),
            lostCrest=int(q.get("change") in protected),
        )
        if len(accepted) == 4:
            break
    return dict(id=r["id"], form=form.tolist(), initial=current.tolist(), accepted=accepted)


def calibration():
    _, ca = load()
    pred = annotations(ca)
    policy, prune = pruning(ca, pred)
    print("Calibrated removal", policy, prune.tolist(), flush=True)
    jobs = [(r, *p, policy) for r, p in zip(ca, pred, strict=True)]
    with ProcessPoolExecutor(5, initializer=roster.base.data.init) as pool:
        outcomes = list(pool.map(calibration_row, jobs, chunksize=6))
    families = ("eave", "plane", "image", "relabel")
    levels = (0.03, 0.065, 0.10, 0.15, 0.21, 0.29, 0.40, 0.55, 2.0)
    n = len(outcomes)
    scores = np.full((n, 4), -1.0)
    delta = np.zeros((n, 4, 7))
    for i, r in enumerate(outcomes):
        for j, k in enumerate(families):
            if k in r["accepted"]:
                branch = r["accepted"][k]
                scores[i, j] = branch["score"]
                delta[i, j] = [*branch["delta"], branch["lostCrest"]]
    index = np.arange(n)
    forms = np.array([r["form"][0] for r in outcomes])
    best = None
    for prior in (0.0, 0.20, 0.42, 0.62, 0.72, 0.78, 0.84, 0.90, 0.95):
        active = np.where(forms[:, None] >= prior, scores, -1.0)
        for cuts in product(levels, repeat=len(families)):
            eligible = np.where(active >= cuts, active, -1)
            chosen = eligible.argmax(1)
            ok = eligible[index, chosen] >= 0
            totals = np.r_[prune, 0.0] + delta[index[ok], chosen[ok]].sum(0)
            if totals[1] > 0 or totals[4] > 0 or totals[0] < 0 or totals[3] < 0 or totals[6] > 0:
                continue
            # Optimise the user's two objectives on development buildings only:
            # recover missed lines while reducing false valleys on simple roofs.
            key = (
                totals[0],
                totals[3],
                round(totals[2], 1),
                -totals[4],
                -totals[1],
                sum(c == 2 for c in cuts),
                min(cuts),
                prior,
            )
            if best is None or key > best[0]:
                best = (
                    key,
                    {
                        **policy,
                        "add": 2.0,
                        "byFamily": dict(zip(families, cuts, strict=True)),
                        "anyMin": prior,
                        "maxAdds": 1,
                    },
                    totals[:6].tolist(),
                )
    if best is None:
        raise ValueError("No feasible calibration policy")
    _, op, delta = best
    observed = np.zeros(6)
    for r, (form, probabilities) in zip(ca, pred, strict=True):
        roof = Polygon(r["ring"], r["holes"])
        graph, actions = model.revise_graph(
            r["graph"], roof, r["g"], r["candidates"], form, probabilities, op
        )
        if actions:
            observed += metrics(r, graph) - metrics(r, r["graph"])
    np.testing.assert_allclose(observed, delta, atol=1e-6)
    print("Final policy", op, "delta", delta, flush=True)
    atomic_json(
        OUT / "calibration.json",
        dict(
            policy=op,
            delta=delta,
            pruningDelta=prune.tolist(),
            metrics=["matched", "false", "coveredM", "full", "falseOnSimple", "missed"],
            calibrationRoofCount=len(ca),
            outcomes=outcomes,
        ),
    )
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.signature(),
            policy=op,
            training=model.DIGEST(OUT / "training.json"),
            calibration=model.DIGEST(OUT / "calibration.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "weights", "calibrate"))
    arg = p.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    if arg == "data":
        with ProcessPoolExecutor(5, initializer=roster.base.data.init) as pool:
            list(pool.map(packet, PARTS()))
    elif arg == "weights":
        train()
    else:
        calibration()
