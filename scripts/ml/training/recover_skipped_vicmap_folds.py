"""Fit a residual drawing model on skipped local folds and additional surveyed hard negatives."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import covers, linestrings
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import vicmap_fold_additions as model
from .. import vicmap_fold_field as field
from .. import vicmap_fold_vectors as vectors
from .. import vicmap_junction_folds as junction
from .. import vicmap_long_folds as wide
from . import evaluate_vicmap_long_folds as ev
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as first
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as previous
from . import vicmap_fold_replay as replay
from .bench_roof_line_field import accumulated
from .fieldwork_native_fold_check import OUT, WORK
from .fit_mooroolbark_vicmap import seed

OPTIONS = {
    "fill": dict(add=0.4, clean=False, replace=False, maxNew=4, margin=0.25, pitched=0.69),
    "fill-supported": dict(
        add=0.28, clean=False, replace=False, maxNew=5, margin=0.25, pitched=0.65
    ),
    "strict-repair": dict(add=0.50, clean=True, replace=True, maxNew=3, margin=0.24, pitched=0.74),
    "repair": dict(add=0.34, clean=True, replace=True, maxNew=5, margin=0.18, pitched=0.66),
    "recover": dict(add=0.24, clean=True, replace=True, maxNew=7, margin=0.14, pitched=0.61),
    "recover-long": dict(add=0.18, clean=True, replace=True, maxNew=9, margin=0.14, pitched=0.61),
}


def load(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def units(x, p, q, ps, shape, g):
    return np.column_stack((x, p, q, model.shape_features(ps, shape, g))).astype("float32")


def surface(f, m, g, roof, base):
    mask = f["mask"].astype(bool)
    x = f["x"]
    v = []
    for band in m[:4]:
        z = band[mask]
        v.extend(np.quantile(z, [0.35, 0.75, 0.92, 0.98]))
        v.extend([(z > t).mean() for t in (0.30, 0.50, 0.70)])
    v.extend(
        [
            np.log1p(roof.area * g * g),
            roof.length**2 / roof.area,
            len(roof.simplify(0.5 / g).exterior.coords),
            len(base),
            sum(np.linalg.norm(np.diff(line["points"], axis=0), axis=1).sum() * g for line in base)
            / max(1, roof.length * g),
            np.mean(abs(x[3][mask])),
        ]
    )
    return np.array(v, "float32")


def observation(job):
    mode, k, r, original_head = job
    cv2.setNumThreads(1)
    uid = r["id"]
    src = WORK / "vectors" / mode / (uid + ".npz")
    dest = WORK / "additions" / mode / (uid + ".npz")
    signature = (
        old.sha(src)
        + old.sha(Path(model.__file__))
        + old.sha(original_head)
        + old.sha(Path(__file__))
    )
    if dest.exists():
        with np.load(dest, allow_pickle=False) as a:
            if str(a["sig"]) == signature:
                return str(dest)
    a = load(src)
    n = int(a["count"])
    g = float(a["g"])
    base = json.loads(str(a["prior"]))
    im, roof, _ = train.photo_roof(k, r)
    frame = field.view(im, roof, g)
    with np.load(WORK / "fields" / (uid + ".npz")) as b:
        heat = b["heat"]
    opt = first.base(k, r, im, roof)
    variants = model.skeletons(roof, g)
    candidate = np.concatenate([s for s, _ in variants]) if variants else vectors.EMPTY
    candidate = wide.pack_paths(candidate, g)
    if len(candidate):
        candidate = candidate[
            (np.linalg.norm(candidate[:, 1] - candidate[:, 0], axis=1) * g >= 1.05)
            & covers(roof.buffer(0.06 / g), linestrings(candidate))
        ]
    observer = vectors.Creases(im, roof, g, frame, heat, base, opt.get("attachments", []))
    starts = old.native_lines(base)
    extra = np.concatenate((starts, candidate))
    raw = observer.describe(extra)
    # Only native candidates are available when scoring. Supervised extent perturbations follow count.
    natural = a["paths"][:n]
    ps = np.concatenate((starts, natural, candidate, a["paths"][n:]))
    if len(extra):
        x = np.concatenate((raw[: len(starts)], a["x"][:n], raw[len(starts) :], a["x"][n:]))
    else:
        x = a["x"]
    p, q = first.scores(x, original_head)
    x = units(x, p, q, ps, variants, g)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        sig=signature,
        x=x,
        paths=ps,
        count=len(extra) + n,
        prior=a["prior"],
        surface=surface(frame, heat, g, roof, base),
        kinds=a["kinds"],
        truth=a["truth"],
        skipped=a["skipped"],
        g=g,
        role=k,
        chip=a["chip"],
    )
    tmp.replace(dest)
    return str(dest)


def datafiles(rows, mode, workers, oldfold=None):
    jobs = [
        (
            mode,
            k,
            r,
            WORK / f"rank-fold-{oldfold[r['id']]}.npz"
            if oldfold and r["id"] in oldfold
            else OUT / "vector-weights.npz",
        )
        for k, r in rows
    ]
    with ProcessPoolExecutor(workers) as pool:
        out = []
        for i, p in enumerate(pool.map(observation, jobs, chunksize=1), 1):
            out.append(Path(p))
            if i % 40 == 0:
                print("Prepared residual", mode, i, "/", len(jobs), flush=True)
    return out


def examples(paths):
    xx = []
    yy = []
    ww = []
    ex = []
    ey = []
    ew = []
    sx = []
    sy = []
    sw = []
    counts = Counter()
    for path in paths:
        a = load(path)
        x, ps, truth, ks = a["x"], a["paths"], a["truth"], a["kinds"]
        n = int(a["count"])
        g = float(a["g"])
        local = not str(a["role"]).startswith("ch-")
        rng = np.random.default_rng(seed(path.stem))
        m, extent, agree = previous.agreement(ps, truth, g)
        counts["localRoofs" if local else "surveyRoofs"] += 1
        counts["markedFolds"] += int((ks > 0).sum())
        counts["skippedLongFolds"] += int(a["skipped"].sum())
        if (ks > 0).any() or not local:
            sx.append(a["surface"])
            sy.append(int((ks > 0).any()))
            sw.append(1.5 if local else 1.0)
        for j, k in enumerate(ks):
            ids = np.flatnonzero((m == j) & (agree > 0.5))
            real = ids[ids < n]
            if len(real):
                real = real[np.argsort(-extent[real], kind="stable")[:8]]
            picks = np.r_[real, ids[ids >= n][:5]]
            if len(picks):
                z = (4.8 if local else 1.0) * (2.4 if a["skipped"][j] else 1.0)
                xx.append(x[picks])
                yy.append(np.repeat(k, len(picks)))
                ww.append(np.full(len(picks), 7 * z / len(picks)))
            if not k:
                continue
            ids = np.flatnonzero(m == j)
            if len(ids):
                if len(ids) > 35:
                    ids = rng.choice(ids, 35, replace=False)
                ex.append(x[ids])
                ey.append(extent[ids])
                ew.append(np.full(len(ids), (16 if local else 5) / len(ids)))
        if not local:
            ids = np.flatnonzero((m[:n] < 0) | (agree[:n] < 0.5))
            if len(ids):
                # Reuse the first-stage probabilities (out-of-fold on its fitting roofs).
                merit = x[ids, -10:-7].max(1) * (0.5 + 0.5 * x[ids, -7])
                hard = ids[np.argsort(-merit, kind="stable")[:85]]
                skeleton = ids[np.argsort(-x[ids, -6:-3].max(1), kind="stable")[:45]]
                picks = np.unique(
                    np.r_[hard, skeleton, rng.choice(ids, min(len(ids), 100), replace=False)]
                )
                xx.append(x[picks])
                yy.append(np.zeros(len(picks), int))
                ww.append(np.full(len(picks), max(45, 12 * len(truth)) / len(picks)))
    return (
        (np.vstack(xx), np.concatenate(yy), np.concatenate(ww)),
        (np.vstack(ex), np.concatenate(ey), np.concatenate(ew)),
        (np.stack(sx), np.array(sy), np.array(sw)),
        dict(counts),
    )


def weights(paths, target):
    t, e, s, counts = examples(paths)
    cfg = dict(
        max_iter=105,
        max_depth=4,
        max_leaf_nodes=13,
        min_samples_leaf=16,
        learning_rate=0.065,
        l2_regularization=1.7,
        early_stopping=False,
        random_state=785,
    )
    ct = HistGradientBoostingClassifier(**cfg).fit(t[0], t[1], sample_weight=t[2])
    ce = HistGradientBoostingRegressor(**cfg).fit(e[0], e[1], sample_weight=e[2])
    cs = HistGradientBoostingClassifier(
        max_depth=2,
        max_leaf_nodes=4,
        max_iter=55,
        min_samples_leaf=6,
        early_stopping=False,
        l2_regularization=1.4,
        random_state=512,
    ).fit(s[0], s[1], sample_weight=s[2])
    if list(ct.classes_) != [0, 1, 2, 3] or list(cs.classes_) != [0, 1]:
        raise ValueError("Missing supervision")
    data = {
        prefix + k: v
        for prefix, learner in [("t_", ct), ("e_", ce), ("s_", cs)]
        for k, v in previous.export(learner).items()
    }
    with target.open("wb") as f:
        np.savez_compressed(f, **data)
    return {
        **counts,
        "typedExamples": len(t[0]),
        "extentExamples": len(e[0]),
        "sha256": old.sha(target),
    }


def predicted(x, s, ckpt):
    with np.load(ckpt, allow_pickle=False) as a:
        t, e, sf = [
            {k[2:]: a[k] for k in a.files if k.startswith(prefix)} for prefix in ("t_", "e_", "s_")
        ]
    p = junction.probabilities(t, x) if len(x) else np.empty((0, 4))
    q = previous.endpoint_score(e, x) if len(x) else np.empty(0)
    surface_score = float(1 / (1 + np.exp(-previous.endpoint_score(sf, s[None])[0])))
    return p, q, surface_score


def dev(job):
    path, ck = job
    a = load(path)
    n = int(a["count"])
    g = float(a["g"])
    ps = a["paths"][:n]
    p, q, s = predicted(a["x"][:n], a["surface"], ck)
    truth, ks, sk = a["truth"], a["kinds"], a["skipped"]
    base = json.loads(str(a["prior"]))
    ref = ev.refgroups(truth, ks, g)
    neg = (truth[ks == 0] * g).tolist()
    complete = str(a["role"]).startswith("ch-")
    stats = {}
    for name, choice in [("swiss", None), *OPTIONS.items()]:
        lines = base if choice is None else model.draw(base, ps, p, q, g, s, choice)
        misses = first.skipped(truth, ks, lines, g)
        stats[name] = dict(
            **ev.markscores(ref, lines, g, complete, neg)[1],
            recovered=int((sk & ~misses).sum()),
            skippedTotal=int(sk.sum()),
        )
    return stats


def calibrate(workers):
    groups = train.prepared()
    extra = replay.roster()
    former = first.folds(groups["rank"])
    files = datafiles(groups["rank"] + extra, "rank", workers, former)
    tune = datafiles(groups["tune"], "tune", workers)
    ck = OUT / "addition-weights.npz"
    stats = weights(files, ck)
    # For local out-of-fold scoring, all Swiss roofs are independent of the withheld local component.
    local = {r["id"] for k, r in groups["rank"] + groups["tune"] if not k.startswith("ch-")}
    for fold in range(3):
        removed = {r for r in local if former.get(r) == fold}
        weights([p for p in files if p.stem not in removed], WORK / f"add-fold-{fold}.npz")
    batches = {
        "localCrossFit": [
            (p, WORK / f"add-fold-{former[p.stem]}.npz") for p in files if p.stem in local
        ],
        "localTuning": [(p, ck) for p in tune if p.stem in local],
        "surveyTuning": [(p, ck) for p in tune if p.stem not in local],
    }
    totals = {}
    with ProcessPoolExecutor(workers) as pool:
        for domain, j in batches.items():
            scores = list(pool.map(dev, j, chunksize=1))
            totals[domain] = {a: accumulated(r[a] for r in scores) for a in scores[0]}

    def utility(m):
        return (
            0.33 * m["matched"] / max(1, m["marked"])
            + 0.28 * m["coveredM"] / max(1, m["markedM"])
            + 0.35 * m["recovered"] / max(1, m["skippedTotal"])
            + 0.08 * m["full"] / max(1, m["marked"])
            - 0.23 * (m["confirmedFalse"] + m["markedNonfoldHits"]) / max(1, m["marked"])
        )

    def score(a):
        return sum(
            w * utility(totals[d][a])
            for d, w in [("localCrossFit", 0.51), ("localTuning", 0.18), ("surveyTuning", 0.31)]
        )

    selected = max(OPTIONS, key=score)
    survey = totals["surveyTuning"]
    guarded = max(
        OPTIONS,
        key=lambda a: (
            -max(0, survey[a]["confirmedFalse"] - survey["swiss"]["confirmedFalse"]),
            score(a),
        ),
    )
    corpus.save(
        OUT / "addition-policy.json",
        dict(
            selected=selected,
            guarded=guarded,
            options=OPTIONS,
            development=totals,
            weights=stats,
            source=old.sha(Path(model.__file__)),
            trainer=old.sha(Path(__file__)),
            firstSeal=old.sha(OUT / "seal.json"),
            criterion="Weighted local out-of-fold, separate local and survey development. Reward correctly typed recovery of Swiss long misses and total agreement; penalise confirmed false lines. Guarded variant first minimises excess survey false lines. Both policies are frozen before scoring.",
        ),
    )
    print("Selected residual", selected, guarded, stats, flush=True)


def frozen():
    return dict(
        drawings=OUT / "addition-drawings.jsonl",
        candidates=WORK / "addition-pool.jsonl",
        weights=OUT / "addition-weights.npz",
        policy=OUT / "addition-policy.json",
        field=OUT / "field-training.json",
        first=OUT / "seal.json",
        replay=OUT / "rank-replay.json",
        source=Path(model.__file__),
        runner=Path(__file__),
    )


def freeze(workers):
    jobs = train.prepared()["check"]
    card = json.loads((OUT / "addition-policy.json").read_bytes())
    ck = OUT / "addition-weights.npz"
    if (
        old.sha(ck) != card["weights"]["sha256"]
        or card["source"] != old.sha(Path(model.__file__))
        or card["trainer"] != old.sha(Path(__file__))
    ):
        raise ValueError("Mismatch in frozen residual weights")
    files = datafiles(jobs, "check", workers)
    rows = []
    pools = []
    for f in files:
        a = load(f)
        n = int(a["count"])
        g = float(a["g"])
        base = json.loads(str(a["prior"]))
        ps = a["paths"][:n]
        if n != len(ps) or len(a["truth"]) or n != len(a["paths"]):
            raise ValueError("Target traces in blind drawing")
        p, q, s = predicted(a["x"][:n], a["surface"], ck)
        for arm, policy in [("recovery", card["selected"]), ("recovery-guarded", card["guarded"])]:
            lines = model.draw(base, ps, p, q, g, s, card["options"][policy])
            rows.append(
                dict(id=f.stem, role=str(a["role"]), arm=arm, g=g, chip=str(a["chip"]), lines=lines)
            )
        if str(a["role"]) == "human":
            pools.append(dict(id=f.stem, paths=ps.round(5).tolist()))
    corpus.jsonl(OUT / "addition-drawings.jsonl", rows)
    corpus.jsonl(WORK / "addition-pool.jsonl", pools)
    corpus.save(OUT / "addition-seal.json", {k: old.sha(p) for k, p in frozen().items()})
    print("Frozen residual drawings:", len(files), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "freeze", "all"])
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.mode in ("fit", "all"):
        calibrate(args.workers)
    if args.mode in ("freeze", "all"):
        freeze(args.workers)
