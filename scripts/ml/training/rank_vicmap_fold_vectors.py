"""Learn to select complete folds Swiss skipped. Freeze calibrated drawings before evaluation."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import vicmap_fold_field as field
from .. import vicmap_fold_vectors as vectors
from .. import vicmap_junction_folds as junction
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import evaluate_vicmap_long_folds as ev
from . import mooroolbark_vicmap_corpus as corpus
from . import mooroolbark_vicmap_trial as trial
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prior
from .bench_roof_line_field import accumulated
from .fieldwork_native_fold_check import OUT, WORK
from .fit_mooroolbark_vicmap import seed

POLICIES = {
    "strict": dict(threshold=0.65, limit=10, lengthBonus=0.12),
    "strong": dict(threshold=0.52, limit=14, lengthBonus=0.22),
    "span": dict(threshold=0.40, limit=17, lengthBonus=0.36),
    "connected": dict(threshold=0.31, limit=21, lengthBonus=0.33),
    "long": dict(threshold=0.24, limit=23, lengthBonus=0.50),
    "open": dict(threshold=0.18, limit=26, lengthBonus=0.50),
}


def chip(k, r):
    return r["image"]["sha256"] if k.startswith("ch-") else r["chipSha256"]


def base(k, r, im, roof):
    if k.startswith("ch-"):
        return trial.survey_baseline(r, im, roof, "calibration-swiss")
    p = corpus.WORK / "baseline" / (r["id"] + ".json")
    if not p.exists():
        trial.draw(r, arm="swiss")
    raw = json.loads(p.read_bytes())
    if raw["chip"] != r["chipSha256"] or raw["mask"] != corpus.digest(
        json.dumps(r["rings"], separators=(",", ":")).encode()
    ):
        raise ValueError("Released baseline has different pixels or eave")
    return raw


def make_maps(jobs):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = train.network()
    stamp = old.sha(OUT / "fold-field.npz") + old.sha(Path(field.__file__))
    for i in range(0, len(jobs), 10):
        todo = []
        for k, r in jobs[i : i + 10]:
            uid = r["id"]
            path = WORK / "fields" / (uid + ".npz")
            sig = (
                stamp
                + chip(k, r)
                + corpus.digest(json.dumps(r.get("rings", r.get("eave")), sort_keys=True).encode())
            )
            if path.exists():
                with np.load(path, allow_pickle=False) as a:
                    if str(a["sig"]) == sig:
                        continue
            im, roof, g = train.photo_roof(k, r)
            if not roof.is_valid or roof.area * g * g < 12:
                raise ValueError("Invalid enrolled roof " + uid)
            todo.append((path, field.view(im, roof, g), sig))
        if not todo:
            continue
        values = field.infer(model, [f for _, f, _ in todo], train.device())
        for (path, _, sig), v in zip(todo, values, strict=True):
            path.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(path, heat=v, sig=sig)


def skipped(truth, kinds, pred, g):
    ids = set()
    for i, k in enumerate(vectors.KINDS, 1):
        ix = np.flatnonzero(kinds == i)
        lines = [(np.asarray(q["points"]) * g).tolist() for q in pred if q["kind"] == k]
        ids.update(int(ix[j]) for j, _ in line_match_pairs((truth[ix] * g).tolist(), lines))
    lengths = np.linalg.norm(truth[:, 1] - truth[:, 0], axis=1) * g
    return np.asarray(
        [
            i not in ids and k > 0 and n >= 1.1
            for i, (k, n) in enumerate(zip(kinds, lengths, strict=True))
        ],
        bool,
    )


def materialize(job):
    mode, k, r = job
    cv2.setNumThreads(1)
    uid = r["id"]
    im, roof, g = train.photo_roof(k, r)
    frame = field.view(im, roof, g)
    raw = base(k, r, im, roof)
    with np.load(WORK / "fields" / (uid + ".npz"), allow_pickle=False) as a:
        heat = a["heat"]
        field_stamp = str(a["sig"])
    labels = train.labels(k, r) if mode in ("rank", "tune") else []
    sig = corpus.digest(
        json.dumps(
            [
                field_stamp,
                old.sha(Path(vectors.__file__)),
                old.sha(Path(__file__)),
                mode,
                raw,
                labels,
            ],
            sort_keys=True,
        ).encode()
    )
    dest = WORK / "vectors" / mode / (uid + ".npz")
    if dest.exists():
        with np.load(dest, allow_pickle=False) as a:
            if str(a["sig"]) == sig:
                return str(dest)
    observer = vectors.Creases(im, roof, g, frame, heat, raw["lines"], raw.get("attachments", []))
    ps = observer.paths
    count = len(ps)
    truth = old.native_lines(labels)
    kinds = np.array(
        [0 if m["kind"] == "none" else vectors.KINDS.index(m["kind"]) + 1 for m in labels], int
    )
    if mode == "rank" and len(truth):
        # Endpoint perturbations train the extent estimate on supervised creases only.
        # They are never available during tuning or drawing.
        v = truth[:, 1] - truth[:, 0]
        u = v / np.maximum(np.linalg.norm(v, axis=1)[:, None], 1e-8)
        normal = u[:, ::-1] * [-1, 1]
        aug = [truth]
        for dx, dy, ofs in (
            (0.13, -0.07, 0.15),
            (0.1, -0.15, -0.16),
            (0, -0.45, 0.08),
            (0.35, 0, -0.10),
            (-0.15, 0.15, 0),
        ):
            aug.append(
                truth + v[:, None] * np.array([dx, dy])[None, :, None] + normal[:, None] * ofs / g
            )
        ps = np.concatenate([ps, *aug])
    x = observer.describe(ps)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features on " + uid)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        sig=sig,
        id=uid,
        role=k,
        g=g,
        paths=ps,
        x=x,
        count=count,
        prior=json.dumps(raw["lines"]),
        truth=truth,
        kinds=kinds,
        skipped=skipped(truth, kinds, raw["lines"], g),
        chip=chip(k, r),
    )
    tmp.replace(dest)
    return str(dest)


def build(jobs, mode, workers):
    make_maps(jobs)
    with ProcessPoolExecutor(workers) as pool:
        out = []
        for i, p in enumerate(
            pool.map(materialize, [(mode, k, r) for k, r in jobs], chunksize=1), 1
        ):
            out.append(Path(p))
            if i % 30 == 0:
                print("Prepared", mode, i, "/", len(jobs), flush=True)
    return out


def dataset(paths):
    xx = []
    yy = []
    ww = []
    ex = []
    ey = []
    ew = []
    stats = Counter()
    for path in paths:
        with np.load(path, allow_pickle=False) as a:
            x, ps, tr, ks = a["x"], a["paths"], a["truth"], a["kinds"]
            g = float(a["g"])
            complete = str(a["role"]).startswith("ch-")
            boost = a["skipped"]
            uid = str(a["id"])
            n = int(a["count"])
        stats["surveyRoofs" if complete else "localRoofs"] += 1
        stats["skippedMarkedFolds"] += int(boost.sum())
        stats["markedFolds"] += int((ks > 0).sum())
        m, extent, agree = prior.agreement(ps, tr, g)
        rng = np.random.default_rng(seed(uid))
        coverage = []
        for i, k in enumerate(ks):
            inds = np.flatnonzero((m == i) & (agree > 0.5))
            if not len(inds):
                continue
            # Balance one annotated physical line against neighbours with many near-duplicates.
            natural = inds[inds < n]
            synthetic = inds[inds >= n]
            if len(natural):
                natural = natural[np.argsort(-extent[natural], kind="stable")[:9]]
            pick = np.r_[natural, synthetic[:5]]
            strength = (2.8 if not complete else 1.0) * (2.4 if boost[i] else 1.0)
            xx.append(x[pick])
            yy.append(np.repeat(k, len(pick)))
            ww.append(np.full(len(pick), strength * 5 / len(pick)))
            if k:
                ei = np.flatnonzero(m == i)
                if len(ei) > 36:
                    ei = rng.choice(ei, 36, replace=False)
                ex.append(x[ei])
                ey.append(extent[ei])
                ew.append(np.full(len(ei), strength * 5 / len(ei)))
                coverage.extend(natural)
        if complete:
            bg = np.flatnonzero((m[:n] < 0) | (agree[:n] < 0.5))
            if len(bg):
                # Mix high optical response and a random sample. Unmarked local spans stay unknown.
                hard = bg[np.argsort(-x[bg, 4::9][:, :3].max(1), kind="stable")[:85]]
                random = rng.choice(bg, min(len(bg), 120), replace=False)
                picks = np.union1d(hard, random)
                xx.append(x[picks])
                yy.append(np.zeros(len(picks), int))
                ww.append(np.full(len(picks), max(30, len(tr) * 8) / len(picks)))
        stats["naturalPositiveCandidates"] += len(coverage)
    return (
        (np.vstack(xx), np.concatenate(yy), np.concatenate(ww)),
        (np.vstack(ex), np.concatenate(ey), np.concatenate(ew)),
        dict(stats),
    )


def fit_card(paths, target):
    typ, end, stats = dataset(paths)
    opt = dict(
        max_depth=4,
        max_leaf_nodes=14,
        max_iter=100,
        min_samples_leaf=13,
        learning_rate=0.065,
        l2_regularization=1.3,
        early_stopping=False,
        random_state=843,
    )
    t = HistGradientBoostingClassifier(**opt).fit(typ[0], typ[1], sample_weight=typ[2])
    e = HistGradientBoostingRegressor(**opt).fit(end[0], end[1], sample_weight=end[2])
    if list(t.classes_) != [0, 1, 2, 3]:
        raise ValueError("Missing fold type")
    wt, we = prior.export(t), prior.export(e)
    with target.open("wb") as f:
        np.savez_compressed(
            f, **{"t_" + k: v for k, v in wt.items()}, **{"e_" + k: v for k, v in we.items()}
        )
    if not np.allclose(
        junction.probabilities(wt, typ[0][:35]), t.predict_proba(typ[0][:35]), atol=1e-7
    ):
        raise ValueError("Cannot reproduce classifier")
    if not np.allclose(prior.endpoint_score(we, end[0][:35]), e.predict(end[0][:35]), atol=1e-7):
        raise ValueError("Cannot reproduce endpoint model")
    return dict(
        sha256=old.sha(target), **stats, typedExamples=len(typ[0]), extentExamples=len(end[0])
    )


def scores(x, checkpoint):
    with np.load(checkpoint, allow_pickle=False) as w:
        t = {k[2:]: w[k] for k in w.files if k.startswith("t_")}
        e = {k[2:]: w[k] for k in w.files if k.startswith("e_")}
    if not len(x):
        return np.empty((0, 4)), np.empty(0)
    return junction.probabilities(t, x), prior.endpoint_score(e, x)


def one_dev(job):
    path, weights = job
    with np.load(path, allow_pickle=False) as a:
        n = int(a["count"])
        x, ps = a["x"][:n], a["paths"][:n]
        g = float(a["g"])
        tr, ks, skip = a["truth"], a["kinds"], a["skipped"]
        base = json.loads(str(a["prior"]))
        complete = str(a["role"]).startswith("ch-")
    p, q = scores(x, weights)
    truth = ev.refgroups(tr, ks, g)
    neg = (tr[ks == 0] * g).tolist()
    out = {}
    for name, policy in [("swiss", None), *POLICIES.items()]:
        lines = base if policy is None else vectors.decode(ps, p, q, g, policy)
        total = ev.markscores(truth, lines, g, complete, neg)[1]
        hits = 0
        for k, kind in enumerate(vectors.KINDS, 1):
            ids = np.flatnonzero(ks == k)
            pr = [(np.asarray(m["points"]) * g).tolist() for m in lines if m["kind"] == kind]
            hits += sum(bool(skip[ids[j]]) for j, _ in line_match_pairs((tr[ids] * g).tolist(), pr))
        out[name] = dict(**total, skippedTotal=int(skip.sum()), recovered=int(hits))
    return out


def folds(jobs):
    loc = [r for k, r in jobs if not k.startswith("ch-")]
    groups = []
    for r in loc:
        adjacent = [g for g in groups if any(ev.overlaps(r, v) for v in g)]
        groups = [g for g in groups if g not in adjacent]
        groups.append([r, *[v for g in adjacent for v in g]])
    choices = {
        r["id"]: i % 3
        for i, component in enumerate(
            sorted(groups, key=lambda g: seed("vector-rank/" + min(r["id"] for r in g)))
        )
        for r in component
    }
    choices.update(
        {
            r["id"]: seed("rank-guard/" + r["spatialGroup"]) % 3
            for k, r in jobs
            if k.startswith("ch-")
        }
    )
    return choices


def fit(workers):
    groups = train.prepared()
    files = build(groups["rank"], "rank", workers)
    tune = build(groups["tune"], "tune", workers)
    ck = OUT / "vector-weights.npz"
    info = fit_card(files, ck)
    split = folds(groups["rank"])
    allcv = {}
    for i in range(3):
        ckcv = WORK / f"rank-fold-{i}.npz"
        subset = [p for p in files if split[p.stem] != i]
        allcv[i] = dict(
            sha256=fit_card(subset, ckcv)["sha256"],
            withheld=sorted(p.stem for p in files if split[p.stem] == i),
        )
    local = {r["id"] for k, r in groups["rank"] + groups["tune"] if not k.startswith("ch-")}
    batches = {
        "localCrossFit": [
            (p, WORK / f"rank-fold-{split[p.stem]}.npz") for p in files if p.stem in local
        ],
        "localTuning": [(p, ck) for p in tune if p.stem in local],
        "surveyTuning": [(p, ck) for p in tune if p.stem not in local],
    }
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        for key, j in batches.items():
            rr = list(pool.map(one_dev, j, chunksize=1))
            results[key] = {a: accumulated(v[a] for v in rr) for a in rr[0]}

    def gain(m):
        return (
            0.36 * m["matched"] / max(1, m["marked"])
            + 0.30 * m["coveredM"] / max(1, m["markedM"])
            + 0.32 * m["recovered"] / max(1, m["skippedTotal"])
            + 0.08 * m["full"] / max(1, m["marked"])
            - 0.28 * (m["confirmedFalse"] + m["markedNonfoldHits"]) / max(1, m["marked"])
        )

    def metric(k):
        return sum(
            w * gain(results[z][k])
            for z, w in [("localCrossFit", 0.48), ("localTuning", 0.16), ("surveyTuning", 0.36)]
        )

    best = max(POLICIES, key=metric)
    survey = results["surveyTuning"]
    bounded = max(
        POLICIES,
        key=lambda n: (
            -max(0, survey[n]["confirmedFalse"] - survey["swiss"]["confirmedFalse"]),
            metric(n),
        ),
    )
    corpus.save(
        OUT / "vector-policy.json",
        dict(
            selected=best,
            guarded=bounded,
            policies=POLICIES,
            development=results,
            weights=info,
            folds=allcv,
            field=old.sha(OUT / "field-training.json"),
            engine=old.sha(Path(vectors.__file__)),
            trainer=old.sha(Path(__file__)),
            criterion="Select on typed matches, metres, newly recovered long Swiss misses, endpoint completeness and confirmed errors across spatial local out-of-fold, separate local tuning, separate survey tuning. The guarded option minimises growth in survey false lines first.",
        ),
    )
    print("Development selected", best, bounded, info, flush=True)


def freeze(workers):
    card = json.loads((OUT / "vector-policy.json").read_bytes())
    if (
        card["engine"] != old.sha(Path(vectors.__file__))
        or card["trainer"] != old.sha(Path(__file__))
        or card["weights"]["sha256"] != old.sha(OUT / "vector-weights.npz")
        or card["field"] != old.sha(OUT / "field-training.json")
    ):
        raise ValueError("Unbound inference or model")
    rows = []
    pools = []
    roster = train.prepared()["check"]
    files = build(roster, "check", workers)
    for path in files:
        with np.load(path, allow_pickle=False) as a:
            if len(a["truth"]) or len(a["paths"]) != int(a["count"]):
                raise ValueError("Holdout input has traces")
            x, ps, g = a["x"], a["paths"], float(a["g"])
            base = json.loads(str(a["prior"]))
            k = str(a["role"])
            uid = path.stem
            sha = str(a["chip"])
        p, q = scores(x, OUT / "vector-weights.npz")
        for arm, option in [
            ("field", card["selected"]),
            ("guarded", card["guarded"]),
            ("swiss", None),
        ]:
            lines = vectors.decode(ps, p, q, g, card["policies"][option]) if option else base
            rows.append(dict(id=uid, role=k, chip=sha, g=g, arm=arm, lines=lines))
        if k == "human":
            pools.append(dict(id=uid, paths=ps.round(5).tolist()))
    corpus.jsonl(OUT / "drawings.jsonl", rows)
    corpus.jsonl(WORK / "held-out-pool.jsonl", pools)
    corpus.save(OUT / "seal.json", {k: old.sha(p) for k, p in sealed().items()})
    print("Predictions sealed", len(files), flush=True)


def sealed():
    return dict(
        predictions=OUT / "drawings.jsonl",
        pool=WORK / "held-out-pool.jsonl",
        field=OUT / "fold-field.npz",
        rank=OUT / "vector-weights.npz",
        training=OUT / "field-training.json",
        policy=OUT / "vector-policy.json",
        encoder=Path(field.__file__),
        vectors=Path(vectors.__file__),
        runner=Path(__file__),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "freeze", "all"])
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.mode in ("all", "fit"):
        fit(args.workers)
    if args.mode in ("all", "freeze"):
        freeze(args.workers)
