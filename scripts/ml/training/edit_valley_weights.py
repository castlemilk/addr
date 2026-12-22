"""Directly refit the published neural valley output on training roofs and calibrate by geography."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from inspect import getsource
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .. import roof_valley_weights as model
from ..scene_training import atomic_json
from . import evaluate_fold_junctions as prior
from . import reserve_weight_roofs as fresh
from .continuity_cases import cases
from .edit_crest_weights import proximity
from .prepare_roof_crests import jobs
from .trace_height_ridges import inputs

WORK = Path(".run/valley-weights-v24")
REPORT = prior.OUT.parent / "learned-valley-weights-v24"
PATH = WORK / "fitted.npz"
FIT = WORK / "fit.json"
CHOSEN = WORK / "selection.json"
SEALED = REPORT / "sealed-drawings.json"


@cache
def prefix():
    # Cache only registered training sources and the code that produces features/labels.
    functions = (
        model.observations,
        model.hidden,
        model.section_features,
        model.sketch,
        model.height_features,
        model.comparisons,
        example,
        dense_case,
        photo_context,
        slim,
        collect_photo,
    )
    signature = (
        "".join(getsource(f) for f in functions)
        + model.specialist.checkpoint()[1]
        + model.file_hash(model.encoder.REGISTRATION)
        + model.file_hash(model.direct.REGISTRATION)
    )
    return WORK / ("evidence-" + hashlib.sha256(signature.encode()).hexdigest()[:12])


def slim(graph):
    def crop(t):
        return {k: t[k] for k in ("lines", "apexes", "parallelChecks", "disputedPairs") if k in t}

    return {"automatic": crop(graph), "review": crop(graph["reviewCrests"])}


def output(folder, tile):
    return prefix() / folder / (tile + ".npz")


def save(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)


def data_key(p):
    return json.dumps(np.asarray(p).round(4).tolist(), separators=(",", ":"))


def photo_context(tiers, raw, p, roof, g, classify):
    all_points = {data_key(q): q.round(4).tolist() for q in p}
    neighbours = {}
    for tier, layer in tiers.items():
        all_points.update({data_key(r["points"]): r["points"] for r in layer["lines"]})
        matches = model.comparisons(layer, raw, p, roof, g)
        neighbours[tier] = {
            i: (near, [(j, new.tolist()) for j, new in options], isolated)
            for i, (near, options, isolated) in matches.items()
        }
        for _, options, _ in matches.values():
            all_points.update({data_key(new): new.tolist() for _, new in options})
    labels = (
        {}
        if classify is None
        else {
            key: int(val)
            for key, val in zip(all_points, classify(list(all_points.values())), strict=True)
        }
    )
    return dict(labels=labels, neighbours=neighbours)


def example(im, roof, g, refs, classify, *, xyz=None, base=None, complete=None, meta=None):
    raw, p, h, x = model.observations(im, roof, g)
    z = model.height_features(im, roof, g, raw, xyz)
    if classify is None:
        y = proximity(p, refs["valley"], g).astype(int)
    else:
        labels = classify(p)
        y = np.where(labels < 0, -1, labels == 3)
    bundle = dict(h=h, x=x, z=z, y=y, raw=raw, p=p)
    if base is not None:
        tiers = slim(base)
        extra = photo_context(tiers, raw, p, roof, g, classify)
        bundle["context"] = json.dumps(
            dict(
                **meta,
                g=g,
                tiers=tiers,
                refs={k: np.asarray(refs[k]).tolist() for k in prior.cases.KINDS},
                **extra,
                complete=complete,
            )
        )
    return bundle


def stable(key):
    return int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:4], "big")


def collect_photo(task):
    split, job = task
    cv2.setNumThreads(1)
    name = "-".join(job)
    marker = output(split, name)
    if marker.exists():
        return
    ids = []
    arrays = []
    region = "Bern" if job[1].endswith("bern") else "Christchurch"
    for uid, im, roof, g, ref, check in cases(job):
        # Sampling is determined solely by the source building ID and area.
        if stable((region, uid)) % 5 >= (2 if split == "train" else 1):
            continue
        ids.append(uid)
        if split == "train":
            d = example(im, roof, g, ref, check)
            known = d["y"] >= 0
            arrays.append(tuple(d[k][known] for k in ("h", "x", "z", "y")))
        else:
            meta = dict(id=uid, area=name, region=region)
            casefile = output("photo-validation-cases", name + "_" + uid)
            if not casefile.exists():
                v21 = model.parent.parent.parent.predict(im, roof, g)
                data = example(im, roof, g, ref, check, base=v21, complete=check is None, meta=meta)
                save(casefile, **data)
    cols = {}
    if arrays:
        cols = {
            k: np.concatenate(v)
            for k, v in zip(("h", "x", "z", "y"), zip(*arrays, strict=True), strict=True)
        }
    save(marker, ids=ids, region=region, **cols)
    print(split, name, len(ids), flush=True)


def dense_case(task):
    split, row = task
    cv2.setNumThreads(1)
    uid = row["id"]
    dest = output(split, uid)
    if dest.exists():
        return
    if split == "test":
        im, roof, g, b, orig = fresh.inputs(uid, original=True)
        early, late = fresh.EARLY, fresh.LATE
    else:
        im, roof, g, b, orig = inputs(uid, original=True)
        early, late = prior.sources(row["split"])
    xyz = prior.raw.points(uid, b, g, register=early)
    v23 = None
    if split != "height-train":
        v20 = model.parent.parent.parent.parent.predict(
            im, roof, g, prior.cases.surface("older", b, roof, g)
        )
        v21 = model.parent.parent.parent.apply(v20, roof, g, xyz, im)
        v22 = model.parent.parent.apply(im, roof, g, v21, xyz)
        v23 = model.parent.apply(im, roof, g, v22, xyz, orig)
    # Complete the predictors and all input features before opening the later survey.
    raw, p, h, x = model.observations(im, roof, g)
    z = model.height_features(im, roof, g, raw, xyz)
    latest = prior.later.points(uid, b, g, register=late)
    judge = prior.check.survey.Judge(latest, g)
    labels = judge.classify(p)
    data = dict(h=h, x=x, z=z, raw=raw, p=p, y=np.where(labels < 0, -1, labels == 3))
    if v23 is not None:
        native = model.optical.extract(im, roof, g)[0]
        ref = prior.check.survey.references(native, judge)
        layers = slim(v23)
        extra = photo_context(layers, raw, p, roof, g, judge.classify)
        data["context"] = json.dumps(
            dict(
                id=uid,
                region="Christchurch",
                area=row["cluster"],
                g=g,
                tiers=layers,
                refs={k: np.asarray(v).tolist() for k, v in ref.items()},
                **extra,
                complete=False,
            )
        )
    save(dest, **data)


def prepare(split, workers):
    if split in ("test", "replay"):
        locked = prior.read(SEALED)
        if locked["model"] != model.file_hash(model.REGISTRATION) or len(locked[split]) != 96:
            raise ValueError("Freeze the predictions before opening the independent reference")
    with ProcessPoolExecutor(workers) as ex:
        if split in ("train", "validation"):
            list(ex.map(collect_photo, [(split, job) for job in jobs(split)]))
        else:
            if split == "test":
                if not model.REGISTRATION.exists():
                    raise ValueError("Freeze the model before opening the fresh test")
                rows = list(fresh.roster()[1].values())
            else:
                group = {
                    "height-train": "replay80",
                    "height-validation": "replay72",
                    "replay": "unseen",
                }[split]
                rows = [r for r in prior.study_rows(True) if r["split"] == group]
                if split == "replay" and not model.REGISTRATION.exists():
                    raise ValueError("Freeze the model before replay")
            list(ex.map(dense_case, [(split, row) for row in rows]))
    print(split, "ready", flush=True)


def training_rows():
    areas = []
    blocks = []
    identities = []
    for job in jobs("train"):
        path = output("train", "-".join(job))
        with np.load(path, allow_pickle=False) as r:
            ids = list(map(str, r["ids"]))
            identities.extend((str(r["region"]), uid) for uid in ids)
            areas.append(dict(file=path.name, sha256=model.file_hash(path), roofs=len(ids)))
            if ids:
                blocks.append(tuple(r[k] for k in ("h", "x", "z", "y")))
    geo = prior.fresh.previous.prior.roster()[1]
    height = []
    for row in geo:
        path = output("height-train", row["id"])
        identities.append(("Christchurch", row["id"]))
        with np.load(path, allow_pickle=False) as r:
            known = r["y"] >= 0
            height.append(tuple(r[k][known] for k in ("h", "x", "z", "y")))
    if len(set(identities)) != len(identities):
        raise ValueError("A training roof occurs twice")
    return (
        [np.concatenate(column) for column in zip(*blocks, strict=True)],
        [np.concatenate(column) for column in zip(*height, strict=True)],
        identities,
        areas,
    )


def solve(x, offset, y, start, penalty, weight):
    total = weight.sum()

    def loss(w):
        logits = offset + x @ w
        distance = w - start
        return np.sum(weight * (np.logaddexp(0, logits) - y * logits)) / total + 0.5 * np.sum(
            penalty * distance**2
        ), x.T @ (weight * (expit(logits) - y)) / total + penalty * distance

    result = minimize(
        loss,
        np.asarray(start, dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 450, "ftol": 1e-12, "gtol": 1e-7},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(result.message)
    return result.x


def fit():
    photo, dense, ids, areas = training_rows()
    params, source = model.specialist.checkpoint()
    h, x, _, y = (np.concatenate((a, b)) for a, b in zip(photo, dense, strict=True))
    mean, scale = x.mean(0), np.maximum(x.std(0), 0.05)
    design = np.column_stack((h, np.ones(len(y)), (x - mean) / scale))
    frozen = h @ params["w2"] + params["b2"]
    rivals = np.logaddexp(frozen[:, 0], frozen[:, 2])
    start = np.r_[params["w2"][:, 1], params["b2"][1], np.zeros(len(model.PHOTO))]
    weights = np.where(y, 3.0, 1.0)
    edited = solve(design, -rivals, y, start, 0.00065, weights)
    w = dict(
        w2=params["w2"].copy(),
        b2=params["b2"].copy(),
        photo_mean=mean,
        photo_scale=scale,
        photo_w=edited[33:],
        height_w=np.zeros(len(model.HEIGHT)),
    )
    w["w2"][:, 1] = edited[:32]
    w["b2"][1] = edited[32]
    h, x, z, y = dense
    logits = h @ w["w2"] + w["b2"]
    offset = (
        logits[:, 1]
        - np.logaddexp(logits[:, 0], logits[:, 2])
        + ((x - mean) / scale) @ w["photo_w"]
    )
    valid = (z[:, 0] > 0) | (z[:, len(model.SECTION)] > 0)
    w["height_w"] = solve(
        z[valid],
        offset[valid],
        y[valid],
        np.zeros(len(model.HEIGHT)),
        0.002,
        np.where(y[valid], 3.0, 1.0),
    )
    save(PATH, **w)
    atomic_json(
        FIT,
        dict(
            parent=source,
            weights=model.file_hash(PATH),
            areas=areas,
            ids=sorted(ids),
            photoKnown=len(photo[-1]),
            photoValleys=int(photo[-1].sum()),
            heightKnown=len(y),
            heightValleys=int(y.sum()),
            heightRoofs=len(prior.fresh.previous.prior.roster()[1]),
            headChange=np.round(edited[:33] - start[:33], 6).tolist(),
            photoCoefficients=dict(zip(model.PHOTO, edited[33:].tolist(), strict=True)),
            heightCoefficients=dict(zip(model.HEIGHT, w["height_w"].tolist(), strict=True)),
        ),
    )
    print(
        "Edited",
        len(edited),
        "photo parameters and",
        len(w["height_w"]),
        "height parameters on",
        len(ids),
        "roofs",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "train",
            "validation",
            "height-train",
            "height-validation",
            "fit",
            "replay",
            "test",
        ),
    )
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "fit":
        fit()
    else:
        prepare(args.action, args.workers)
