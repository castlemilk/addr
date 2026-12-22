"""Directly solve new values for the published ridge, hip and apex filters on native-scale evidence."""

import argparse
import copy
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .. import direct_roof_crests as base
from .. import roof_crest_detail as model
from ..scene_training import atomic_json
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs, roof_cases

WORK = Path(".run/roof-crest-edits-v10")
REPORT = Path("docs/mooroolbark-residential/roof-crest-weight-edit")
CHANNELS = 28
CONTEXT = 12


def parent():
    import torch

    from .train_roof_crests import edit_head
    from .train_roof_crests import parent as valley_parent

    card = read(base.REGISTRATION)
    path = base.REGISTRATION.with_name(card["trainingFile"])
    if digest(path) != card["trainingFileSha256"]:
        raise ValueError("Editable v9 weights mismatch")
    net = edit_head(copy.deepcopy(valley_parent()[0]))
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["state"])
    return net.eval(), card


def encoder():
    import torch

    net, _ = parent()
    net.head = torch.nn.Identity()
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / "encoder.onnx"
    torch.onnx.export(
        net,
        torch.zeros(1, 4, 96, 96),
        str(out),
        opset_version=17,
        dynamo=False,
        input_names=["roof"],
        output_names=["features"],
        dynamic_axes={"roof": {0: "batch"}, "features": {0: "batch"}},
    )


def proximity(lines, reference, g):
    if not len(reference):
        return np.zeros(len(lines), bool)
    q = np.asarray(reference) * g
    t = lines * g
    dt = t[:, 1] - t[:, 0]
    dq = q[:, 1] - q[:, 0]
    length = np.linalg.norm(dt, axis=1)
    measured = np.linalg.norm(dq, axis=1)
    u = dq / np.maximum(measured[:, None], 1e-6)
    at = t[:, None] - q[None, :, :1, :]
    along = np.einsum("ntpk,tk->ntp", at, u)
    cross = np.abs(np.einsum("ntpk,tk->ntp", at, u[:, ::-1] * [-1, 1]))
    overlap = np.maximum(0, np.minimum(along.max(2), measured) - np.maximum(0, along.min(2)))
    angle = np.abs((dt / np.maximum(length[:, None], 1e-6)) @ u.T)
    return (
        (angle >= np.cos(np.deg2rad(10)))
        & (cross.max(2) <= 0.50)
        & (overlap >= 0.48 * np.maximum(length[:, None], measured))
    ).any(1)


def labels(data, refs, g, classify):
    line_data, p = data
    if not line_data:
        return (), ()
    lines = line_data[0]
    if classify is not None:
        cls = classify(lines)
        y = np.column_stack([np.where(cls < 0, -1, cls == k) for k in (1, 2)])
    else:
        y = np.column_stack([proximity(lines, refs[k], g) for k in ("ridge", "hip")]).astype(int)
        y[y.sum(1) > 1] = -1
    if refs["apex"] is None:
        py = np.full(len(p[0]), -1)
    elif not len(refs["apex"]):
        py = np.zeros(len(p[0]))
    else:
        dist = np.linalg.norm(p[0][:, None] - np.array(refs["apex"])[None], axis=2).min(1) * g
        py = np.where(dist <= 0.50, 1, np.where(dist > 0.85, 0, -1))
    return y, py


def collect(task):
    split, job = task
    cv2.setNumThreads(1)
    engine = model.valley.session(WORK / "encoder.onnx")
    rows = [[], [], [], []]
    ids = []
    for uid, photo, roof, g, ref, _, classify in roof_cases(job):
        dat = model.evidence(photo, roof, g, engine)
        if not dat[0]:
            continue
        line_data, p = dat
        y, py = labels(dat, ref, g, classify)
        a = np.column_stack([line_data[1], line_data[2]])
        b = np.column_stack([p[1], p[2]])
        for q, value in zip(rows, (a, y, b, py), strict=True):
            q.append(value.astype(np.float32))
        ids.append(str(uid))
    result = WORK / split / ("-".join(job) + ".npz")
    result.parent.mkdir(parents=True, exist_ok=True)
    if rows[0]:
        np.savez_compressed(
            result,
            **{
                k: np.concatenate(v)
                for k, v in zip(("line", "y", "point", "py"), rows, strict=True)
            },
            ids=ids,
        )
    print(split, job, len(ids), flush=True)


def prepare(workers):
    encoder()
    tasks = [(sp, j) for sp in ("train", "validation") for j in jobs(sp)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(collect, tasks))


def write_atomic_npz(path, weights):
    temp = path.with_suffix(".pending.npz")
    np.savez_compressed(temp, **weights)
    os.replace(temp, path)


def fit():
    import torch

    from .train_direct_valleys import state_hash

    net, card = parent()
    before = state_hash(net)
    oldweight = net.head.weight.detach().flatten(1).numpy().copy()[list(model.ROWS)]
    oldbias = net.head.bias.detach().numpy().copy()[list(model.ROWS)]
    # Direct v9 coefficients are the starting point. New native measurements initially carry zero weight.
    result = dict(
        head=oldweight.copy(), bias=oldbias.copy(), context=np.zeros((3, CONTEXT), np.float32)
    )
    report = []
    for i, name in enumerate(model.KINDS):
        vectors, targets = [], []
        for f in sorted((WORK / "train").glob("*.npz")):
            with np.load(f, allow_pickle=False) as z:
                x, y = (z["point"], z["py"]) if i == 2 else (z["line"], z["y"][:, i])
                known = y >= 0
                if known.any():
                    vectors.append(x[known])
                    targets.append(y[known])
        x = np.concatenate(vectors).astype(float)
        y = np.concatenate(targets)
        # For high-volume negatives, subsample by fixed seed and preserve the observed class prevalence.
        rng = np.random.default_rng(6914 + i)
        pos = np.flatnonzero(y > 0)
        neg = np.flatnonzero(y == 0)
        keep = np.r_[pos, rng.choice(neg, min(len(neg), max(24000, 8 * len(pos))), replace=False)]
        importance = np.r_[
            np.ones(len(pos)), np.full(len(keep) - len(pos), len(neg) / (len(keep) - len(pos)))
        ]
        x = x[keep]
        y = y[keep]
        importance /= importance.sum()
        center = x.mean(0)
        scale = x.std(0).clip(0.03, None)
        prior = np.r_[result["head"][i], result["context"][i, : x.shape[1] - CHANNELS]]
        w = np.r_[prior * scale, oldbias[i] + center @ prior]
        design = np.column_stack([(x - center) / scale, np.ones(len(x))])
        reg = np.full(len(w), 0.002)
        reg[:CHANNELS] = 0.008
        reg[-1] = 0.0001

        def objective(theta, design, importance, y, w, reg):
            logits = design @ theta
            loss = importance @ (np.logaddexp(0, logits) - y * logits)
            d = theta - w
            return loss + 0.5 * (reg * d) @ d, design.T @ (
                importance * (expit(logits) - y)
            ) + reg * d

        opt = minimize(
            objective,
            w,
            args=(design, importance, y, w, reg),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=160, ftol=1e-11),
        )
        if not opt.success or not np.isfinite(opt.fun):
            raise ValueError(opt.message)
        weights = opt.x[:-1] / scale
        result["head"][i] = weights[:CHANNELS]
        result["bias"][i] = opt.x[-1] - center @ weights
        result["context"][i, : len(weights) - CHANNELS] = weights[CHANNELS:]
        report.append(
            dict(
                kind=name,
                known=len(pos) + len(neg),
                positives=len(pos),
                negatives=len(neg),
                output=model.ROWS[i],
                before=oldweight[i].tolist(),
                after=result["head"][i].tolist(),
                biasBefore=float(oldbias[i]),
                biasAfter=float(result["bias"][i]),
                changed=int((result["head"][i] != oldweight[i]).sum()),
                l2=float(np.linalg.norm(oldweight[i] - result["head"][i])),
            )
        )
    with torch.no_grad():
        for i, j in enumerate(model.ROWS):
            net.head.weight[j, :, 0, 0].copy_(torch.from_numpy(result["head"][i]))
            net.head.bias[j].copy_(torch.tensor(result["bias"][i]))
    pack = dict(
        state=net.state_dict(), nativeContext=torch.from_numpy(result["context"]), parent=before
    )
    tmp = WORK / "edited.pending.pt"
    torch.save(pack, tmp)
    os.replace(tmp, WORK / "edited.pt")
    write_atomic_npz(WORK / "edited.npz", result)
    write_atomic_npz(
        WORK / "unmodified.npz",
        dict(head=oldweight, bias=oldbias, context=np.zeros_like(result["context"])),
    )
    sources = {p.name: digest(p) for p in sorted((WORK / "train").glob("*.npz"))}
    atomic_json(
        WORK / "fit.json",
        dict(
            startState=before,
            editedState=state_hash(net),
            parentSha256=card["trainingFileSha256"],
            edits=report,
            trainingSources=sources,
        ),
    )
    print([(r["kind"], r["changed"], r["l2"], r["positives"]) for r in report], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "fit"])
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.workers)
    else:
        fit()
