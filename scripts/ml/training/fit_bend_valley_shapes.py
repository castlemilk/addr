"""Learn survey-backed valley support on alternative layouts, then calibrate two independent checks."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_bend_valleys as model
from . import bend_valley_development as dev
from .prepare_parallel_folds import saved
from .train_valley_branches import export


def train():
    xs = []
    ys = []
    ws = []
    for job, ids in dev.last.jobs():
        if job[0] == "calibration":
            continue
        packet = saved(dev.last.cache(job))
        if packet["signature"] != dev.last.sig(job):
            raise ValueError("Unsigned v41 fitting examples")
        for row in packet["rows"]:
            if row["id"] not in ids:
                raise ValueError("Unexpected fitting roof")
            seen = set()
            for opt in row["options"]:
                for i, q in enumerate(opt["graph"]["lines"]):
                    if q["kind"] != "valley":
                        continue
                    p = tuple(sorted(tuple(np.round(v, 2)) for v in q["points"]))
                    features = np.asarray(opt["x"][i])
                    key = (p, tuple(features[29:35].round(2)))
                    if key in seen:
                        continue
                    seen.add(key)
                    xs.append(np.r_[features[:5], features[26:60]])
                    ys.append(int(opt["y"][i] > 0.8))
                    ws.append(2.5 if opt["name"] in ("previous", "earlier", "valley-repair") else 1)
    head = HistGradientBoostingRegressor(
        max_iter=110,
        max_leaf_nodes=9,
        min_samples_leaf=18,
        learning_rate=0.052,
        l2_regularization=4,
        early_stopping=False,
        random_state=42,
    )
    with threadpool_limits(1):
        head.fit(xs, ys, sample_weight=ws)
    return export(head), dict(options=len(xs), positive=sum(ys), roofs=len(dev.last.ids()[0]))


def gate(scores, shape, truth, source):
    # Select on predictions actually drawn on a separate sheet. A positive can
    # survive either expert. No calibration hit may be removed from either group.
    policies = {}
    for name in ("restored", "incumbent"):
        # Masking the previous valleys on calibration roofs gives additional
        # recovered examples with the same final faces as service inference.
        active = (
            np.isin(source, ["current new", "current incumbent"])
            if name == "restored"
            else source == "current incumbent"
        )
        evidence = np.c_[scores[active], shape[active]]
        labels = truth[active].astype(bool)
        if not labels.any():
            raise ValueError("Calibration lacks a recovered valley")
        opts = []
        for cut in np.arange(0.05, 0.71, 0.025):
            for corroboration in np.arange(0.03, 0.53, 0.025):
                # Require a margin for survey/ortho registration uncertainty.
                protect = (evidence[:, 0] < cut + 0.025) & (evidence[:, 1] < corroboration + 0.025)
                drop = (evidence[:, 0] < cut) & (evidence[:, 1] < corroboration)
                if (labels & protect).any():
                    continue
                novel = source[active] == "current new"
                count = (~labels & drop).sum() + (
                    4 * (~labels & drop & novel).sum() if name == "restored" else 0
                )
                opts.append((int(count), -cut - corroboration, float(cut), float(corroboration)))
        if not opts:
            policies[name + "Gate"] = [0.0, 0.0]
        else:
            policies[name + "Gate"] = list(max(opts)[2:])
    return policies


def drainage_rule(rows):
    pairs = []
    roofs = 0
    for r in rows:
        p = np.asarray(r["ref"]["valley"]).reshape(-1, 2, 2)
        before = len(pairs)
        for i, a in enumerate(p):
            for b in p[:i]:
                if min(np.linalg.norm(a[1] - a[0]), np.linalg.norm(b[1] - b[0])) * r["g"] < 1.0:
                    continue
                gap, angle, ratio = model.junction_shape(a, b, r["g"])
                if gap <= 0.35 and 20 <= angle <= 160:
                    pairs.append((gap, angle, ratio))
        roofs += len(pairs) > before
    data = np.asarray(pairs)
    if len(data) < 5:
        raise ValueError("Insufficient independent surveyed drainage junctions")
    # The capture tolerance includes the native photo's pixel registration.
    policy = dict(
        maxGapM=float(
            np.clip(np.quantile(data[:, 0], 0.95) + np.median([r["g"] for r in rows]), 0.12, 0.40)
        ),
        minAngle=float(np.quantile(data[:, 1], 0.05)),
        maxAngle=float(np.quantile(data[:, 1], 0.95)),
        minRatio=float(np.quantile(data[:, 2], 0.10)),
        partialSupport=0.60,
    )
    return policy, dict(pairs=len(data), roofs=roofs)
