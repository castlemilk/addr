"""Learn native crease rankings from natural candidate pools on independent roofs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import vicmap_fold_rescue as model
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as optical
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as trees
from . import vicmap_junction_sources as sources
from . import vicmap_rescue_roofs as roofs
from .fit_mooroolbark_vicmap import seed
from .vicmap_rescue_roofs import OUT, PARENT, WORK


@lru_cache(maxsize=1)
def feature_signature():
    return corpus.digest(
        "".join(
            old.sha(p)
            for p in (
                Path(model.__file__),
                Path(__file__),
                PARENT / "manifest.json",
                Path(roofs.__file__),
            )
        ).encode()
    )


def pack(k, row, raw=None, base=None):
    uid = row["id"]
    row = sources.survey_row(row)
    bank = optical.WORK / "vectors/junction-predict" / (uid + ".npz")
    chip = optical.chip(k, row)
    if not bank.exists():
        optical.make_maps([(k, row)])
        optical.materialize(("junction-predict", k, row))
    with np.load(bank, allow_pickle=False) as natural:
        if len(natural["truth"]) or str(natural["chip"]) != chip or str(natural["id"]) != uid:
            raise ValueError("Unregistered candidate bank")
        key = feature_signature() + str(natural["sig"])
        dest = WORK / "features" / (uid + ".npz")
        if dest.exists() and raw is None:
            with np.load(dest, allow_pickle=False) as cached:
                if str(cached["key"]) == key:
                    return {n: cached[n] for n in ("paths", "x", "g", "base", "chip")}
        p = natural["paths"]
        x = natural["x"]
        if len(p) != int(natural["count"]):
            raise ValueError("Supervised candidate in the optical pool")
    if raw is None:
        raw = roofs.source.input_for(k, row)
    if base is None:
        base = roofs.baseline(k, row, raw)
    photo, outline, g = field.photo_roof(k, row)
    incumbent = np.array([model.path(q) for q in base], dtype=float).reshape(-1, 2, 2)
    if len(incumbent):
        frame = optical.field.view(photo, outline, g)
        with np.load(optical.WORK / "fields" / (uid + ".npz"), allow_pickle=False) as heat:
            z = heat["heat"]
        original = optical.base(k, row, photo, outline)
        observer = model.optical.Creases(
            photo, outline, g, frame, z, original["lines"], original.get("attachments", [])
        )
        x_base = observer.describe(incumbent)
        x = np.vstack([x_base, x]) if len(x) else x_base
    p = np.concatenate([incumbent, p])
    if len(p):
        context = model.Context(photo, outline, g, base)
        x = np.column_stack((x, context.features(p))).astype("float32")
    value = dict(paths=p, x=x, g=g, base=json.dumps(base, sort_keys=True), chip=chip)
    if not np.isfinite(x).all() or chip != raw["chip"]:
        raise ValueError("Invalid features or mismatched chip")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(temp, key=key, **value)
    temp.replace(dest)
    return value


def prepared(job):
    cv2.setNumThreads(1)
    k, r = job
    return r["id"], len(pack(k, r)["paths"])


def inside_fraction(start, end, width, length):
    """Fraction of a segment inside a finite rectangular scoring corridor, in its own axes."""
    delta = end - start
    fixed = abs(delta) < 1.0e-9
    low = np.column_stack((np.zeros(len(length)), -width * np.ones(len(length))))
    high = np.column_stack((length, np.full(len(length), width)))
    inv = np.divide(1.0, delta, out=np.zeros_like(delta), where=~fixed)
    t0, t1 = (low - start) * inv, (high - start) * inv
    lower = np.where(fixed, -np.inf, np.minimum(t0, t1)).max(1).clip(min=0)
    upper = np.where(fixed, np.inf, np.maximum(t0, t1)).min(1).clip(max=1)
    valid = ~np.any(fixed & ((start < low) | (start > high)), axis=1)
    return np.where(valid, np.maximum(0.0, upper - lower), 0.0)


def agreement(p, mark):
    """Vectorized typed-label geometry for natural segments, in metres."""
    n = len(p)
    v = mark[1] - mark[0]
    size = np.linalg.norm(v)
    if size < 1.0e-7 or not n:
        return np.zeros(n, bool), np.zeros(n)
    length, u = model.axes(p)
    t = v / size
    normal = t[::-1] * [-1, 1]
    rel = p - mark[0]
    local = np.stack((rel @ t, rel @ normal), axis=2)
    along = np.einsum("nkd,nd->nk", mark[None] - p[:, :1], u)
    across = np.einsum("nkd,nd->nk", mark[None] - p[:, :1], u[:, ::-1] * [-1, 1])
    inv = np.stack((along, across), axis=2)
    cover_draw = inside_fraction(local[:, 0], local[:, 1], 0.5, np.full(n, size))
    cover_ref = inside_fraction(inv[:, 0], inv[:, 1], 0.5, length)

    def far(c, limit):
        diff = c[:, :, 0] - np.clip(c[:, :, 0], 0, limit[:, None])
        return np.sqrt(diff**2 + c[:, :, 1] ** 2).max(1)

    ends = np.where(length <= size, far(local, np.full(n, size)), far(inv, length))
    hits = (
        (abs(u @ t) >= np.cos(np.deg2rad(10)))
        & (ends <= 0.5)
        & (np.minimum(cover_draw, cover_ref) >= 0.5)
    )
    quality = np.minimum(cover_draw, cover_ref) * np.clip((abs(u @ t) - 0.90) / 0.10, 0, 1)
    return hits, quality


def examples(job):
    cv2.setNumThreads(1)
    k, r = job
    if k not in ("fit", "added-fit", "earlier", "ch-fit"):
        raise ValueError("Only fitting roofs can contribute labels")
    a = pack(k, r)
    x, p, g = a["x"], a["paths"], float(a["g"])
    base = json.loads(str(a["base"]))
    n = len(base)
    if not len(p):
        return None
    marks = [
        q
        for q in field.labels(k, r)
        if q["kind"] in (*model.KINDS, "none") and len(q["points"]) == 2
    ]
    rng = np.random.default_rng(seed("fold-rescue-fit/" + r["id"]))
    valid = np.zeros(len(p), bool)
    soft = np.zeros(len(p))
    records = []
    for mark in marks:
        kind = mark["kind"]
        hit, quality = agreement(p * g, model.path(mark) * g)
        soft = np.maximum(soft, quality)
        valid |= hit
        ids = np.flatnonzero(hit)
        if not len(ids):
            continue
        best = ids[np.argsort(-quality[ids], kind="stable")[:5]]
        other = np.setdiff1d(ids, best)
        select = np.unique(
            np.r_[best, rng.choice(other, min(8, len(other)), replace=False), ids[ids < n]]
        )
        index = 0 if kind == "none" else 1 + model.KINDS.index(kind)
        missed = not any(base[j]["kind"] == kind for j in ids[ids < n])
        weight = (2.2 if k != "ch-fit" else 1.0) * (1.6 if missed else 1.0) * 6 / len(select)
        records.append((select, index, np.full(len(select), weight)))
    if k == "ch-fit":
        bad = np.flatnonzero(~valid)
        if len(bad):
            strong = x[bad, 4:31:9].max(1)
            diverse = rng.choice(bad, min(105, len(bad)), replace=False)
            negative = np.unique(
                np.r_[
                    bad[bad < n],
                    bad[np.argsort(-strong)[:60]],
                    bad[np.argsort(-soft[bad])[:45]],
                    diverse,
                ]
            )
            strength = max(32.0, 7.0 * len(marks))
            records.append((negative, 0, np.full(len(negative), strength / len(negative))))
    if not records:
        return None
    idx = np.concatenate([q[0] for q in records])
    y = np.concatenate([np.full(len(q[0]), q[1], dtype=np.int8) for q in records])
    return r["id"], k, x[idx], y, np.concatenate([q[2] for q in records])


def train():
    groups = roofs.enroll()
    with ProcessPoolExecutor(6) as pool:
        rows = [r for r in pool.map(examples, groups["fit"], chunksize=2) if r is not None]
    x = np.vstack([r[2] for r in rows])
    y = np.concatenate([r[3] for r in rows])
    w = np.concatenate([r[4] for r in rows])
    est = HistGradientBoostingClassifier(
        max_iter=115,
        max_leaf_nodes=18,
        max_depth=5,
        min_samples_leaf=17,
        l2_regularization=2.2,
        learning_rate=0.065,
        early_stopping=False,
        random_state=4172,
    ).fit(x, y, sample_weight=w)
    weights = trees.export(est)
    if list(est.classes_) != [0, 1, 2, 3] or not np.allclose(
        model.graph.probabilities(weights, x[:100]), est.predict_proba(x[:100]), atol=1.0e-7
    ):
        raise ValueError("Cannot reproduce fitted class probabilities")
    path = OUT / "weights.npz"
    np.savez_compressed(path, **weights)
    card = dict(
        roofs=sorted(r[0] for r in rows),
        nativeRoofs=sum(r[1] != "ch-fit" for r in rows),
        samples=len(y),
        counts={name: int((y == i).sum()) for i, name in enumerate(("other", *model.KINDS))},
        features=x.shape[1],
        weights=old.sha(path),
        featureSignature=feature_signature(),
        enrollment=old.sha(OUT / "enrollment.json"),
    )
    corpus.save(OUT / "training.json", card)
    print("Fitted", len(rows), "roofs", len(y), "examples", card["counts"], flush=True)


@lru_cache(maxsize=1)
def weights():
    card = json.loads((OUT / "training.json").read_bytes())
    dest = OUT / "weights.npz"
    if (
        card["featureSignature"] != feature_signature()
        or card["weights"] != old.sha(dest)
        or card["enrollment"] != old.sha(OUT / "enrollment.json")
    ):
        raise ValueError("Weights or source changed")
    with np.load(dest, allow_pickle=False) as a:
        return dict(a)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("mode", choices=("prepare", "train"))
    cmd.add_argument("groups", nargs="*")
    arg = cmd.parse_args()
    if arg.mode == "train":
        train()
    else:
        stage = roofs.enroll()
        selected = [q for n in arg.groups for q in stage[n]]
        with ProcessPoolExecutor(6) as pool:
            total = sum(n for _, n in pool.map(prepared, selected, chunksize=2))
        print(
            "Prepared",
            len(selected),
            "roofs",
            total,
            "natural and incumbent candidates",
            flush=True,
        )
