"""Fit attachment checks on development roofs and replay the frozen search by roof."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_association import features, secondary_examples
from ..roof_footprint_parts import candidate_parts, describe, route
from ..roof_level_support import segments
from .replay_footprint_parts import splits, weights
from .train_footprint_parts import GROUPS, LEVELS
from .train_footprint_parts import OUT as PREV
from .train_footprint_parts import WORK as CACHE
from .train_wing_continuity import digest, infer, read, roster, survey, write

OUT = PREV / "association"
WORK = CACHE / "association" / "texture"
BASE_DIM = 112


def start():
    global old_model, old_heads
    cv2.setNumThreads(1)
    old_model, old_heads = weights()


def extract(job):
    group, s = job
    r = s["input"]
    info = survey(s)
    if not info or s["reference"]["policy"] not in ("separate", "intact"):
        return
    p, low, rgb, g, _ = info
    lines = segments(rgb, g)
    second = low is not None and low.area * g * g >= 1
    truth = p.union(low) if second else p
    key = r["id"]
    record = dict(id=key, secondary=bool(second), candidates=0, secondaryCandidates=0)
    z = None
    if any(candidate_parts(p, [], lines, g)):
        z = route(p, [], rgb, np.zeros(2), g, old_model, old_heads, infer, trial=True)
    x = []
    meta = []
    strips = []

    def add(q, part, mode, chosen=False):
        if np.any(q < 1) or np.any(q >= np.array(rgb.shape[:2][::-1]) - 1):
            return
        cover = part.intersection(truth).area / part.area
        hit = bool(second and part.intersection(low).area >= 0.65 * low.area and cover >= 0.65)
        row = dict(
            id=key,
            kind=mode,
            selected=chosen,
            correct=bool(cover >= 0.65),
            hit=hit,
            area=part.area * g * g,
            inside=cover,
        )
        if mode != "mine":
            row["pts"] = q.tolist()
            record["candidates"] += 1
            record["secondaryCandidates"] += int(
                second and part.intersection(low).area >= 0.65 * part.area
            )
        x.append(features(rgb, lines, p, q, g))
        strips.append(q)
        meta.append(row)

    if z:
        for opt in z["options"]:
            part = Polygon(opt["part"])
            chosen = bool(z["parts"] and part.equals(Polygon(z["parts"][0])))
            q = np.array(opt["part"][:4])
            if opt["mode"] == "step" and group in GROUPS[:2]:
                continue
            if opt["mode"] not in ("block", "eave"):
                raise ValueError("Unexpected candidate type")
            add(q, part, opt["mode"], chosen)
            if chosen:
                record.update(
                    src=r["image"]["path"],
                    sha=r["image"]["sha256"],
                    main=list(p.exterior.coords),
                    part=opt["part"],
                    g=g,
                    oldScore=opt["attachment"],
                )
    if group in GROUPS[:2]:
        for q in secondary_examples(p, lines, g):
            add(q, Polygon(q), "mine")
    if x:
        if len(x[0]) != BASE_DIM:
            raise ValueError("Feature layout changed")
        x = np.column_stack([x, describe(rgb, g, strips, lines)])
    return record, x, meta


def prepare():
    splits()
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    ids = {"tile": set(), "photo": set()}
    with ProcessPoolExecutor(5, initializer=start) as pool:
        for group in GROUPS:
            src = roster(group)
            for k, seen in ids.items():
                keys = {
                    s["input"]["tile"] if k == "tile" else s["input"]["image"]["sha256"]
                    for _, s in src
                }
                if seen & keys:
                    raise ValueError("Shared " + k)
                seen.update(keys)
            rows = []
            mat = []
            meta = []
            for i, res in enumerate(pool.map(extract, [(group, s) for _, s in src], chunksize=12)):
                if res:
                    rec, x, t = res
                    rows.append(rec)
                    mat.extend(x)
                    meta.extend(t)
                if i % 2500 == 2499:
                    print(group, i + 1, flush=True)
            x = np.array(mat)
            if not np.isfinite(x).all():
                raise ValueError("Non-finite features")
            path = WORK / (group + ".npy")
            np.save(path, x)
            write(
                WORK / (group + ".json"),
                dict(
                    sha=digest(path),
                    ids=digest(LEVELS / (group + "-ids.json")),
                    model=digest(PREV / "model.json"),
                    rows=rows,
                    proposals=meta,
                ),
            )
            print(
                group,
                len(rows),
                x.shape,
                Counter((v["kind"], v["correct"]) for v in meta),
                "selected",
                Counter((v["correct"], v["hit"]) for v in meta if v["selected"]),
                flush=True,
            )


def data(group):
    source = read(WORK / (group + ".json"))
    path = WORK / (group + ".npy")
    if (
        source["ids"] != digest(LEVELS / (group + "-ids.json"))
        or source["sha"] != digest(path)
        or source["model"] != digest(PREV / "model.json")
    ):
        raise ValueError("Changed source data")
    return np.load(path), source["proposals"], source["rows"]


def fit_stage(name, width):
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .train_interior_valleys import export

    x, t, rows = data("train")
    v, cal, _ = data("calibration")
    x = np.ascontiguousarray(x[:, :width])
    v = np.ascontiguousarray(v[:, :width])
    y = np.array([r["correct"] for r in t])
    cy = np.array([r["correct"] for r in cal])
    focus = np.array([1 if r["kind"] == "mine" else 3 for r in t])
    model = HistGradientBoostingClassifier(
        max_iter=145,
        max_leaf_nodes=12,
        min_samples_leaf=24,
        l2_regularization=3,
        learning_rate=0.08,
        random_state=481,
        early_stopping=False,
    )
    model.fit(x, y, sample_weight=focus * np.where(y, 8.0, 1.0))
    coef = export(model)
    path = OUT / (name + ".npz")
    np.savez_compressed(path, **coef)
    s = infer(v, coef)
    np.testing.assert_allclose(s, model.predict_proba(v)[:, 1], atol=1.0e-6)
    # Measure a precision oriented decision and a retrieval decision, both
    # chosen on separate calibration tiles. Freeze before opening any test labels.
    rules = {}
    for name, beta in [("precise", 0.5), ("balanced", 1.0), ("review", 2.0)]:
        scores = []
        for threshold in np.arange(0.025, 0.99, 0.005):
            accepted = s >= threshold
            tp = int((accepted & cy).sum())
            fp = int((accepted & ~cy).sum())
            fn = int(cy.sum()) - tp
            fb = (1 + beta**2) * tp / ((1 + beta**2) * tp + fp + beta**2 * fn)
            scores.append((fb, float(threshold), tp, fp, fn))
        fb, floor, tp, fp, fn = max(scores)
        rules[name] = dict(floor=floor, inside=tp, outside=fp, missed=fn)
    meta = dict(
        coef=digest(path),
        baseline=digest(PREV / "model.json"),
        training=digest(LEVELS / "train-ids.json"),
        calibration=digest(LEVELS / "calibration-ids.json"),
        examples=len(t),
        positive=int(y.sum()),
        roofs=len({r["id"] for r in t}),
        eligible=len(rows),
        calibrationRoofs=len({r["id"] for r in cal}),
        calibrationExamples=len(cal),
        rules=rules,
    )
    return meta


def fit():
    base = fit_stage("association", BASE_DIM)
    texture = fit_stage("texture", None)
    base["textureCoef"] = texture["coef"]
    base["textureRules"] = texture["rules"]
    write(OUT / "model.json", base)
    print(base)


def agree(model, a, b):
    return bool(
        a >= model["rules"]["balanced"]["floor"] and b >= model["textureRules"]["precise"]["floor"]
    )


def predict(x, params):
    return infer(x[:, :BASE_DIM], params[0]), infer(x, params[1])


def load_model():
    config = read(OUT / "model.json")
    if config["coef"] != digest(OUT / "association.npz") or config["baseline"] != digest(
        PREV / "model.json"
    ):
        raise ValueError("Model or features changed")
    if config["textureCoef"] != digest(OUT / "texture.npz"):
        raise ValueError("Changed texture check")
    return config, [dict(np.load(OUT / (n + ".npz"))) for n in ("association", "texture")]


def check():
    import os
    from pathlib import Path

    from PIL import Image

    splits()
    model, params = load_model()
    cases = []
    cohort = []
    cohorts = {}
    archive = read(PREV / "attachment-trial.json")
    if archive["model"] != model["baseline"] or not archive["unconfirmedAttachmentsEnabled"]:
        raise ValueError("Wrong attachment trial")
    details = []
    for group in GROUPS[2:]:
        x, candidates, rows = data(group)
        scores, texture = predict(x, params)
        cohort.extend(rows)
        cohorts[group] = rows
        byid = {r["id"]: r for r in rows}
        for opt, prob, score in zip(candidates, scores, texture, strict=True):
            item = dict(
                **opt,
                prob=float(prob),
                texture=float(score),
                retained=agree(model, prob, score),
                group=group,
            )
            details.append(item)
            if opt["selected"]:
                row = byid[opt["id"]]
                path = Path(row["src"])
                if digest(path) != row["sha"]:
                    raise ValueError("Image mismatch")
                with Image.open(path) as im:
                    size = im.size
                cases.append(
                    dict(
                        **{k: row[k] for k in ("main", "part", "g", "oldScore", "sha")},
                        **item,
                        src=os.path.relpath(path, OUT),
                        size=size,
                    )
                )

    def counts(rows):
        return dict(
            roofs=len(rows),
            mixed=sum(r["secondary"] for r in rows),
            proposed=sum(bool(r["candidates"]) for r in rows),
            secondaryCandidates=sum(r["secondaryCandidates"] for r in rows),
        )

    def measure(pool):
        return dict(
            drawn=len(pool),
            falseAddition=sum(not o["correct"] for o in pool),
            recovered=sum(o["hit"] for o in pool),
            trueParts=sum(o["correct"] for o in pool),
            unsupported=sum(o["area"] * (1 - o["inside"]) for o in pool),
            supported=sum(o["area"] * o["inside"] for o in pool),
        )

    def paired(rows, pool, expected):
        sizes, earlier = counts(rows), measure(pool)
        for k in [*sizes, "drawn", "falseAddition", "recovered"]:
            if {**sizes, **earlier}[k] != expected.get(k, 0):
                raise ValueError("Different benchmark " + k)
        return dict(
            stats=sizes,
            earlier=earlier,
            combined=measure([o for o in pool if o["retained"]]),
        )

    by_group = {
        group: paired(
            rows, [o for o in cases if o["group"] == group], archive["test"][group]["search"]
        )
        for group, rows in cohorts.items()
    }
    summary = paired(cohort, cases, archive["total"]["search"])
    stats, prior = summary["stats"], summary["earlier"]
    results = {}
    for name, z in model["rules"].items():
        accepted = [o for o in cases if o["prob"] >= z["floor"]]
        results[name] = measure(accepted)
    results["texture"] = measure(
        [o for o in cases if o["texture"] >= model["textureRules"]["precise"]["floor"]]
    )
    results["combined"] = summary["combined"]
    print(stats, prior, results)
    write(
        OUT / "survey.json",
        dict(
            stats=stats,
            earlier=prior,
            filtered=results,
            groups=by_group,
            cases=cases,
            source=digest(PREV / "attachment-trial.json"),
            model=digest(OUT / "model.json"),
        ),
    )
    write(WORK / "assessment.json", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "fit", "check"])
    {"prepare": prepare, "fit": fit, "check": check}[parser.parse_args().stage]()
