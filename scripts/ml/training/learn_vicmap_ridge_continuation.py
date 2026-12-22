"""Fit and calibrate canopy-side ridge extension on roof-disjoint native and survey images."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import vicmap_ridge_continuation as model
from . import rank_vicmap_crest_pairs as earlier
from . import vicmap_canopy_trials as trials
from . import vicmap_rescue_roofs as roofs

fit, corpus = earlier.fit, roofs.corpus
PARENT = roofs.PARENT.parent / "4f1604796a8c8efc"
OUT = Path("docs/mooroolbark-residential/vicmap-canopy-ridge")
WORK = Path(".run/vicmap-ridge-continuation")


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=1)
def groups():
    g = roofs.roster()
    train = g["fit"] + earlier.ends.moves.bank.extras()
    hist = (
        g["historic"]
        + g["fresh"]
        + earlier.ends.new_roofs()
        + earlier.crest.new_roofs()
        + earlier.new_roofs()
    )
    parts = dict(train=train, dev=g["dev"], historic=hist)
    known = [r for items in parts.values() for r in items]
    ids = {r["id"] for _, r in known}
    images = {roofs.source.vectors.chip(k, r) for k, r in known}
    cells = {r["spatialGroup"] for k, r in g["fresh"]}
    pool = [
        r
        for r in corpus.records(corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] in cells
        and r["id"] not in ids
        and r["image"]["sha256"] not in images
        and roofs.sources.viable(r)
    ]
    fresh = []
    for cell in sorted(cells):
        batch = roofs.source.order(
            [r for r in pool if r["spatialGroup"] == cell], "occluded-ridge-confirmation/"
        )[:5]
        for r in batch:
            if r["id"] in ids or r["image"]["sha256"] in images:
                raise ValueError("Duplicate new confirmation")
            ids.add(r["id"])
            images.add(r["image"]["sha256"])
            fresh.append(("ch-canopy-fresh", roofs.sources.survey_row(r)))
    parts["fresh"] = fresh
    return parts


def enroll():
    record = {
        s: [
            dict(
                id=r["id"],
                role=k,
                chip=roofs.source.vectors.chip(k, r),
                cell=r.get("cell", r.get("spatialGroup")),
            )
            for k, r in rows
        ]
        for s, rows in groups().items()
    }
    x = list(record.values())
    for j, g in enumerate(x):
        for key in ("id", "chip", "cell"):
            vs = {r[key] for r in g}
            if key != "cell" and len(vs) != len(g):
                raise ValueError("Repeated roof or frame")
            for other in x[:j]:
                if key == "cell" and j == 3 and other is x[2]:
                    continue
                if vs & {r[key] for r in other}:
                    raise ValueError("Train, development and evaluation overlap")
    dest = OUT / "enrollment.json"
    if dest.exists() and read(dest) != record:
        raise ValueError("Continuation enrollment changed")
    corpus.save(dest, record)
    print({k: len(v) for k, v in record.items()}, flush=True)


def make_fresh():
    enroll()
    rows = groups()["fresh"]
    roofs.source.vectors.make_maps(rows)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(fit.prepared, rows, chunksize=2))
    with ProcessPoolExecutor(6) as pool:
        new = list(pool.map(earlier.new, rows, chunksize=2))
    corpus.jsonl(WORK / "fresh-control.jsonl", new)
    print("Frozen new baseline", len(new), flush=True)


def examples(job):
    cv2.setNumThreads(1)
    k, r, phase = job
    allowed = {
        "train": {"fit", "added-fit", "earlier", "ch-fit"},
        "dev": {
            "tune",
            "ch-train",
            "ch-extra",
            "ch-compound-dev",
            "ch-gate-dev",
            "ch-attachment-dev",
        },
    }
    if phase not in allowed or k not in allowed[phase]:
        raise ValueError("Unexpected label split")
    image, roof, g = fit.field.photo_roof(k, r)
    marks = fit.field.labels(k, r)
    base = json.loads(str(fit.pack(k, r)["base"]))
    natural = trials.natural(image, roof, g, base, marks, k.startswith("ch-"))
    return (
        r["id"],
        k,
        natural + trials.stress(image, roof, g, marks, r["id"], k.startswith("ch-"), phase),
    )


def code():
    return {
        k: fit.old.sha(p)
        for k, p in dict(
            geometry=Path(model.__file__),
            trials=Path(trials.__file__),
            training=Path(__file__),
            parent=PARENT / "manifest.json",
            split=OUT / "enrollment.json",
        ).items()
    }


def train():
    enroll()
    with ProcessPoolExecutor(6) as pool:
        items = list(
            pool.map(examples, [(k, r, "train") for k, r in groups()["train"]], chunksize=3)
        )
    xs, ys, weights = [], [], []
    counts = Counter()
    types = Counter()
    roofs_used = []
    for uid, k, tips in items:
        n = sum(len(t.candidates) for t in tips)
        if n:
            roofs_used.append(uid)
        for tip in tips:
            counts[tip.group] += 1
            for x, gain, _, err in tip.candidates:
                target = int(gain > 0.20 and err < max(0.60, 0.40 * tip.old_error))
                types[(tip.group, target)] += 1
                xs.append(x)
                ys.append(target)
                weights.append(
                    (2.0 if tip.group == "natural" else 1.0)
                    * (1.5 if not k.startswith("ch-") else 1.0)
                    / max(1, n / 18)
                )
    x = np.asarray(xs)
    y = np.asarray(ys)
    m = HistGradientBoostingClassifier(
        learning_rate=0.065,
        max_iter=100,
        max_leaf_nodes=7,
        max_depth=3,
        min_samples_leaf=14,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=1359,
    )
    m.fit(x, y, sample_weight=np.asarray(weights))
    w = fit.trees.export(m)
    if not np.allclose(
        1 / (1 + np.exp(-fit.trees.endpoint_score(w, x[:25]))), m.predict_proba(x[:25])[:, 1]
    ):
        raise ValueError("Exported stop weights changed")
    dest = OUT / "weights.npz"
    np.savez_compressed(dest, **w)
    corpus.save(
        OUT / "training.json",
        dict(
            examples=len(y),
            positive=int(y.sum()),
            roofs=roofs_used,
            groupCounts=dict(counts),
            outcomes={k + "-" + str(v): c for (k, v), c in types.items()},
            source=code(),
            weights=fit.old.sha(dest),
            featureCount=x.shape[1],
            eligibleRoofs=len(items),
        ),
    )
    print(
        "Trained on",
        len(y),
        "candidate ends,",
        len(roofs_used),
        "contributing roofs",
        dict(types),
        flush=True,
    )


@lru_cache(maxsize=1)
def weights():
    t = read(OUT / "training.json")
    if t["source"] != code() or t["weights"] != fit.old.sha(OUT / "weights.npz"):
        raise ValueError("Stale canopy ridge model")
    with np.load(OUT / "weights.npz", allow_pickle=False) as z:
        return dict(z)


def posterior(x):
    return 1 / (1 + np.exp(-np.clip(fit.trees.endpoint_score(weights(), x), -30, 30)))


SCREENS = {
    "all": (0.0, 0.0, -2.0),
    "same-faces": (0.025, 0.65, -0.06),
    "clear-faces": (0.045, 0.74, -0.035),
    "continuous-seam": (0.065, 0.78, -0.025),
    "localized-seam": (0.035, 0.68, 0.002),
    "occluded-seam": (0.025, 0.68, -0.018),
    "occluded-strong-seam": (0.052, 0.80, 0.012),
    "occluded-seam-or-model": (0.025, 0.68, -0.018),
    "occluded-strong-seam-or-model": (0.052, 0.80, 0.012),
}


def screened(x, raw, screen):
    jump, share, peak = SCREENS[screen]
    small = x[:, -8:-4]
    wide = x[:, -4:]
    supported = (small[:, 0] >= jump) & (small[:, 1] >= share) & (small[:, 2] >= peak)
    if screen != "all":
        supported &= (small[:, 3] >= 0.32) & (wide[:, 0] >= 0.50 * jump)
    if screen.startswith("occluded"):
        # A tree beside the building is common. Foliage must touch this particular
        # continuation, with the same contrast on the still-exposed parts of the two planes.
        supported &= (x[:, -9] >= 0.18) & (wide[:, 1] >= 0.60) & (wide[:, 2] >= -0.025)
        if screen.endswith("or-model"):
            # The optical witness and the fitted probability are independent decision routes.
            # Validation compares this union with either route used on its own.
            return np.where(supported & (raw >= 0.22), 0.98 + 0.02 * raw, raw)
    return np.where(supported, raw, -1.0)


def grade_tips(tips, policies):
    result = {label: {} for label in policies}
    for tip in tips:
        ids = tip.candidates
        scores = {}
        if ids:
            x = np.array([v[0] for v in ids])
            raw = posterior(x)
            for screen in {s for s, threshold in policies.values()}:
                a = screened(x, raw, screen)
                j = int(np.argmax(a))
                scores[screen] = (a[j], ids[j])
        for label, (screen, threshold) in policies.items():
            score, picked = scores.get(screen, (-1, None))
            row = result[label].setdefault(tip.group, Counter())
            row["tips"] += 1
            row["candidates"] += bool(ids)
            row["beforeErrorM"] += tip.old_error
            gain = 0
            if score >= threshold and picked:
                _, gain, length, err = picked
                row["extended"] += 1
                row["improved"] += gain > 0.15
                row["worsened"] += gain < -0.15
                row["falseExtensionM"] += length if tip.false_line else 0.0
            row["afterErrorM"] += tip.old_error - gain
            row["withinHalfBefore"] += tip.old_error <= 0.50
            row["withinHalfAfter"] += tip.old_error - gain <= 0.50
    return {
        n: {
            k: {
                m: round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v)
                for m, v in c.items()
            }
            for k, c in out.items()
        }
        for n, out in result.items()
    }


def calibrate():
    with ProcessPoolExecutor(6) as pool:
        items = list(pool.map(examples, [(k, r, "dev") for k, r in groups()["dev"]], chunksize=3))
    tips = [t for _, _, values in items for t in values]
    options = {
        s + "/" + str(t): (s, t)
        for s in SCREENS
        for t in (0.22, 0.36, 0.50, 0.65, 0.78, 0.88, 0.96)
    }
    options["defer"] = ("all", 1.1)
    res = grade_tips(tips, options)

    def benefit(t):
        d = res[t]
        # Natural drawings determine safety. Controlled positive ends and flat-roof controls
        # then choose a useful operating point in this uncommon error class.
        n = d.get("natural", {})
        safe = n.get("afterErrorM", 0) <= n.get("beforeErrorM", 0) + 0.25
        v = sum(
            z["beforeErrorM"]
            - z["afterErrorM"]
            - 0.85 * z.get("worsened", 0)
            - 0.5 * z.get("falseExtensionM", 0)
            for z in d.values()
        )
        return safe, v, options[t][1]

    selected = max(options, key=benefit)
    corpus.save(
        OUT / "policy.json",
        dict(
            selected=selected,
            screen=options[selected][0],
            threshold=options[selected][1],
            developmentRoofs=len(items),
            scores=res,
            training=fit.old.sha(OUT / "training.json"),
        ),
    )
    print("Selected", selected, res[selected], flush=True)


def policy():
    p = read(OUT / "policy.json")
    if p["training"] != fit.old.sha(OUT / "training.json"):
        raise ValueError("Stale decision policy")
    return p["screen"], p["threshold"]


def apply(k, r, base):
    im, poly, g = fit.field.photo_roof(k, r)
    if base["chip"] != roofs.source.vectors.chip(k, r) or abs(g - base["g"]) > 1.0e-7:
        raise ValueError("Wrong image for canopy continuation")
    screen, t = policy()
    ls, ed = model.draw(
        model.Frame(im, poly, g), base["revised"], lambda x: screened(x, posterior(x), screen), t
    )
    return dict(
        id=r["id"], role=k, chip=base["chip"], g=g, before=base["revised"], after=ls, edits=ed
    )


def predict(uid):
    r = next(q for q in corpus.records(fit.old.parent("corpus.jsonl")) if q["id"] == uid)
    result = earlier.predict(uid)
    return apply("predict", r, dict(revised=result["lines"], g=result["g"], chip=result["chip"]))


def blind(job):
    cv2.setNumThreads(1)
    k, r, base = job
    return apply(k, roofs.sources.survey_row(r), base)


def bindings():
    return {
        n: fit.old.sha(OUT / n)
        for n in (
            "enrollment.json",
            "training.json",
            "weights.npz",
            "policy.json",
            "drawings.jsonl",
        )
    }


def freeze():
    g = groups()
    original = {
        r["id"]: r for r in corpus.records(roofs.sources.bound(PARENT, "pair-check/drawings.jsonl"))
    }
    extra = corpus.records(WORK / "fresh-control.jsonl")
    if {r["id"] for r in extra} != {r["id"] for _, r in g["fresh"]}:
        raise ValueError("New batch mismatch")
    original.update({r["id"]: r for r in extra})
    jobs = [(k, r, original[r["id"]]) for k, r in g["historic"] + g["fresh"]]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(blind, jobs, chunksize=3))
    corpus.jsonl(OUT / "drawings.jsonl", rows)
    corpus.save(OUT / "seal.json", bindings())
    print(
        "Sealed",
        len(rows),
        "native drawings",
        sum(bool(r["edits"]) for r in rows),
        "changed",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["enroll", "fresh", "train", "calibrate", "freeze", "predict"])
    p.add_argument("id", nargs="?")
    arg = p.parse_args()
    if arg.mode == "predict":
        print(json.dumps(predict(arg.id), allow_nan=False))
    else:
        {
            "enroll": enroll,
            "fresh": make_fresh,
            "train": train,
            "calibrate": calibrate,
            "freeze": freeze,
        }[arg.mode]()
