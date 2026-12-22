"""Fit a full valley boundary and endpoint scorer, then select its operating point on separate roofs."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Point, Polygon
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import roof_valley_face_cuts as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import valley_face_cut_data as data
from .fit_valley_edge_routes import agreement
from .prepare_parallel_folds import compressed, saved
from .train_fold_retrace import save_arrays
from .train_valley_branches import export
from .valley_span_metrics import measure

OUT, WORK = data.OUT, data.WORK


def batch_file(job):
    area, t, i, _ = job
    return WORK / f"options-{area}-{t}-{i}.json.gz"


def signature(job):
    return [
        model.DIGEST(p)
        for p in (model.__file__, model.junction.__file__, __file__, data.cache_path(job))
    ]


def supervision(truth, points):
    quality = agreement(truth, points)
    good = quality >= 0.5
    err = np.minimum(
        np.linalg.norm(truth[:, None] - points[None, :], axis=3).max(2),
        np.linalg.norm(truth[:, None] - points[None, :, ::-1], axis=3).max(2),
    )
    return good.any(0), (good & ((err <= 0.68) | (quality >= 0.9))).any(0), good, quality


def teaching_spans(truth, g, graph, opts):
    """Sample the marked line and plausible nearby mistakes on fitting roofs only."""
    shapes = [(f["id"], Polygon(f["ring"], f["holes"])) for f in graph["roofFaces"]]
    spans = [q for q in opts if q["seam"] is None]
    native = np.asarray([q["points"] for q in spans]).reshape(-1, 2, 2)
    examples = []
    for a, b in truth / g:
        delta = b - a
        length = np.linalg.norm(delta)
        if length * g < 0.35 or not shapes:
            continue
        normal = np.array([-delta[1], delta[0]]) / length
        for offset, start, end, deflect in (
            (0, 0, 1, 0),
            (0.15, 0.02, 1, -0.12),
            (0, 0, 0.62, 0),
            (0, 0.32, 1, 0),
            (-0.78, 0, 1, 0),
            (0.80, 0, 1, 0),
            (0, 0, 1, 1.10),
            (0, 0.12, 1, -1.25),
        ):
            p = np.stack((a + start * delta, a + end * delta)) + normal * offset / g
            p[1] += normal * deflect / g
            mid = Point(p.mean(axis=0))
            owner = min(shapes, key=lambda f: f[1].distance(mid))[0]
            nearest = {}
            if spans:
                distance = np.minimum(
                    np.linalg.norm(native - p, axis=2).sum(1),
                    np.linalg.norm(native - p[::-1], axis=2).sum(1),
                )
                nearest = spans[distance.argmin()]
            q = dict(points=p.tolist(), owner=owner, seam=None, source=nearest.get("source", [0]))
            for key in ("proof", "crossbar", "cornerAnchored", "cornerArms"):
                if key in nearest:
                    q[key] = nearest[key]
            examples.append(q)
    return examples


def generate(job):
    area, t, _, ids = job
    record = saved(data.cache_path(job))
    if record["signature"] != data.source_key():
        raise ValueError("Frozen parent changed")
    by_id = {p["id"]: p for p in record["rows"]}
    if set(by_id) != set(ids):
        raise ValueError("Wrong roof roster")
    path = batch_file(job)
    sig = signature(job)
    if path.exists() and saved(path)["source"] == sig:
        return
    rows = []
    for uid, im, roof, g, *_ in data.fit.layout.development_roofs(area, t, set(ids)):
        r = by_id[uid]
        if data.fit.layout.first.old.run.batch.fingerprint(im, roof, g) != r["input"]:
            raise ValueError("Parent photograph changed")
        graph = r["graph"]
        opts, corners = model.proposals(im, roof, g, graph, r["previous"])
        field = model.parent.joined.plane.field_model.infer(im, roof, g)
        truth = np.asarray(r["truth"]).reshape(-1, 2, 2) * g
        aux = teaching_spans(truth, g, graph, opts) if area in data.fit.roster.TRAIN else []
        x = model.attributes(im, roof, g, field, graph, r["previous"], opts + aux, corners)
        base = [
            (np.asarray(v["points"]) * g).tolist() for v in graph["lines"] if v["kind"] == "valley"
        ]
        covered = {i for i, _ in line_match_pairs(truth.tolist(), base)}
        missing = [i for i in range(len(truth)) if i not in covered]
        pp = np.asarray([v["points"] for v in opts]).reshape(-1, 2, 2) * g
        match, ends, good, quality = supervision(truth[missing], pp)
        if aux:
            more, tips, _, _ = supervision(truth, np.asarray([q["points"] for q in aux]) * g)
            match, ends = np.r_[match, more], np.r_[ends, tips]
        rows.append(
            dict(
                id=uid,
                g=g,
                options=opts,
                x=np.round(x, 6).tolist(),
                matches=match.tolist(),
                ends=ends.tolist(),
                truth=truth.tolist(),
                base=base,
                accepted=sorted(covered),
                availableMisses=int(good.any(1).sum()),
                availableFull=int(np.any(good & (quality >= 0.9), axis=1).sum()),
            )
        )
    if len(rows) != len(ids):
        raise ValueError("Incomplete supervision")
    compressed(path, dict(source=sig, rows=rows))
    print(
        "Prepared",
        area,
        t,
        len(rows),
        sum(len(r["x"]) for r in rows),
        sum(sum(r["matches"]) for r in rows),
        flush=True,
    )


def score_change(row, graph, probs, rule, cache):
    chosen = tuple(model.select(row["options"], probs, rule, graph, row["g"]))
    if chosen not in cache:
        edited = model.apply(graph, row["options"], probs, chosen, row["g"])
        additions = [
            (np.asarray(row["options"][i]["points"]) * row["g"]).tolist()
            for i in edited["valleyFaceDecisions"]
        ]
        before = cache[None]
        after = measure(row["truth"], row["base"] + additions) if additions else before
        change = len(after["matches"]) - len(before["matches"])
        cache[chosen] = np.array(
            [
                change,
                len(additions) - change,
                len(after["whole"]) - len(before["whole"]),
                after["coveredM"] - before["coveredM"],
                len(set(before["matches"]) - set(after["matches"])),
            ]
        )
    return cache[chosen]


def train():
    train_rows = []
    cal = []
    seen = [set(), set()]
    for job in data.fit.batches():
        is_valid = job[0] == "calibration"
        bundle = saved(batch_file(job))
        if bundle["source"] != signature(job):
            raise ValueError("Stale candidate supervision")
        if set(job[3]) != {r["id"] for r in bundle["rows"]} or seen[is_valid].intersection(job[3]):
            raise ValueError("Duplicate or missing building")
        seen[is_valid].update(job[3])
        if is_valid:
            graphs = {q["id"]: q["graph"] for q in saved(data.cache_path(job))["rows"]}
            cal.extend((r, graphs[r["id"]]) for r in bundle["rows"])
        else:
            train_rows.extend(bundle["rows"])
    if tuple(seen) != data.fit.sources() or seen[0] & seen[1]:
        raise ValueError("Wrong independent fitting split")
    with_options = [r for r in train_rows if r["x"]]
    x = np.concatenate([r["x"] for r in with_options])
    weights = np.concatenate(
        [
            np.where(np.arange(len(r["x"])) < len(r["options"]), 1.0, 0.30)
            / max(1, len(r["options"])) ** 0.30
            for r in with_options
        ]
    )
    packed = {}
    heads = []
    for key, label in (("match", "matches"), ("endpoint", "ends")):
        y = np.concatenate([r[label] for r in with_options])
        if not 0 < y.sum() < len(y):
            raise ValueError(f"No usable supervision for {key}")
        w = weights * np.where(y, 2.4, 1.0)
        clf = HistGradientBoostingClassifier(
            max_iter=120,
            max_leaf_nodes=12,
            max_depth=5,
            min_samples_leaf=18,
            learning_rate=0.065,
            l2_regularization=7,
            early_stopping=False,
            random_state=3911,
        )
        with threadpool_limits(limits=3):
            clf.fit(x, y, sample_weight=w / w.mean())
            head = export(clf)
            check = clf.predict_proba(x[::79])[:, 1]
        if not np.allclose(
            model.parent.joined.plane.rank.probabilities(x[::79], head), check, atol=1e-6
        ):
            raise ValueError("Portable weights changed probabilities")
        heads.append(head)
        packed.update({key + "_" + k: v for k, v in head.items()})
    valid = [
        (
            r,
            g,
            model.probabilities(np.asarray(r["x"]), heads),
            {None: measure(r["truth"], r["base"])},
        )
        for r, g in cal
    ]
    choices = []
    thresholds = (
        0.015,
        0.035,
        0.06,
        0.10,
        0.15,
        0.21,
        0.29,
        0.38,
        0.48,
        0.60,
        0.72,
        0.85,
        0.94,
        1.01,
    )

    def trial(rule):
        change = sum(
            (score_change(r, g, p, rule, cache) for r, g, p, cache in valid), start=np.zeros(5)
        )
        choices.append(dict(rule=rule, delta=change.tolist()))
        return rule, change

    def merits(pair):
        rule, (h, fp, full, covered, lost) = pair
        return (h + 0.75 * full + 0.02 * covered - 0.80 * fp, h, -fp, rule["threshold"])

    def qualified(pair):
        _, (h, fp, full, _, lost) = pair
        return h >= 2 and fp <= 1.5 * h and full >= 0 and not lost

    trials = [trial(dict(threshold=t, limit=n)) for t in thresholds for n in (1, 3)]
    # Deferred joins, full face splits and three-way junctions have different error rates.
    settings = {}
    for family in ("seam", "span", "junction", "corner"):
        isolated = [trial(dict(byFamily={family: t}, threshold=1.01, limit=3)) for t in thresholds]
        trials.extend(isolated)
        settings[family] = max(isolated, key=merits)[0]["byFamily"][family]
    trials.extend(trial(dict(byFamily=settings, threshold=1.01, limit=n)) for n in (1, 3))
    for minimum, maximum in ((0, 0.8), (0.65, 1.5), (0.80, 100)):
        for threshold in (0.04, 0.10, 0.21, 0.38, 0.6):
            trials.append(
                trial(
                    dict(
                        byFamily={"corner": threshold},
                        threshold=1.01,
                        limit=3,
                        minimumSeed=minimum,
                        maximumOutlet=maximum,
                    )
                )
            )
    strict = [pair for pair in trials if qualified(pair)]
    if strict:
        rule, delta = max(strict, key=merits)
        qualified_for_auto = True
    else:
        # An explicitly opt-in trial can expose a measurable recall/precision tradeoff.
        # Require repeat gains and protect existing hits. Default adoption is a separate decision.
        experimental = [p for p in trials if p[1][0] >= 2 and p[1][2] >= 0 and not p[1][4]]
        if experimental:
            rule, delta = max(
                experimental, key=lambda p: (p[1][0] / max(p[1][0] + p[1][1], 1), merits(p))
            )
        else:
            rule, delta = trial(dict(threshold=1.01, limit=1))
        qualified_for_auto = False
    save_arrays(model.WEIGHTS, **packed)
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.identity(),
            rules=rule,
            passesValidationGate=qualified_for_auto,
        ),
    )

    def counts(rows):
        return dict(
            roofs=len(rows),
            marks=sum(len(r["truth"]) for r in rows),
            candidates=sum(len(r["options"]) for r in rows),
            trainingPerturbations=sum(len(r["x"]) - len(r["options"]) for r in rows),
            missing=sum(len(r["truth"]) - len(r["accepted"]) for r in rows),
            withRoute=sum(r["availableMisses"] for r in rows),
            withFullRoute=sum(r["availableFull"] for r in rows),
            positiveSpans=sum(sum(r["matches"]) for r in rows),
            positiveEndpoints=sum(sum(r["ends"]) for r in rows),
        )

    atomic_json(
        OUT / "training.json",
        dict(
            training=counts(train_rows),
            validation=counts([r for r, _ in cal]),
            trainingIds=sorted(seen[0]),
            validationIds=sorted(seen[1]),
            targetSha256=model.DIGEST(data.TARGETS),
            trainer=model.DIGEST(__file__),
            selection=rule,
            passesValidationGate=qualified_for_auto,
            delta=delta.tolist(),
            deltaFields=["hits", "false", "full", "coveredM", "lostMarks"],
            policies=choices,
        ),
    )
    print("Fitted", counts(train_rows), rule, delta.tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit"))
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if a.stage == "fit":
        train()
    else:
        with ProcessPoolExecutor(
            a.workers, initializer=data.fit.layout.first.old.run.train.dev.init
        ) as pool:
            list(pool.map(generate, data.fit.batches()))
