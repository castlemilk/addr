"""A distinct feature contract and calibrated abstention threshold per operation."""

import pickle
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from . import square_eave_context as extra
from . import train_eave_context as trial
from .reserve_eave_context import OUT, ROOT, SPLIT, base, confirm, files, read, seal, verify

WEIGHTS = ROOT / "operations.pkl"
RULE = OUT / "operations.json"
TRAIN = [base.WORK / "train.pkl", base.parent.WORK / "training.pkl"]
CONTEXT = {"free", "side", "frame"}
BLOCK = {"shift", "registration", "camera", "intact"}


def groups(file):
    v = pickle.loads(file.read_bytes())
    return {"train": v["train"], "calibration": v.get("validation", v.get("calibration"))}


def archived(file, roles):
    out = defaultdict(lambda: defaultdict(list))
    for role, rows in groups(file).items():
        for r in rows:
            assert roles[r["key"]] == role
            offered = defaultdict(list)
            for o in r["offers"]:
                if o["kind"] not in CONTEXT:
                    offered[o["kind"]].append(o)
            for kind, part in offered.items():
                names = sorted(part[0]["x"])
                x = np.asarray([[o["x"][n] for n in names] for o in part], "f")
                out[kind][role].append(
                    dict(
                        id=r["key"],
                        mode=r["mode"],
                        base=r["base"],
                        x=x,
                        names=names,
                        ys=[o["y"] for o in part],
                    )
                )
    return out


def new(roles):
    out = defaultdict(lambda: defaultdict(list))
    for path in (trial.dev.BANK, extra.PATH):
        for role, rows in groups(path).items():
            for r in rows:
                assert roles[r["id"]] == role
                for kind in set(r["kind"]):
                    ix = np.flatnonzero(np.array(r["kind"]) == kind)
                    out[kind][role].append(
                        dict(
                            id=r["id"],
                            mode=r["mode"],
                            base=r["base"],
                            x=r["x"][ix],
                            names=r["names"],
                            ys=[r["ys"][j] for j in ix],
                        )
                    )
    return out


def fit(rows):
    x = np.concatenate([r["x"] for r in rows])
    y = np.array(
        [
            trial.target(z, r["base"]) if r["mode"] not in BLOCK else -1.0
            for r in rows
            for z in r["ys"]
        ]
    )
    w = np.asarray([1 / np.sqrt(len(r["ys"])) for r in rows for _ in r["ys"]])
    net = HistGradientBoostingRegressor(
        max_iter=86,
        max_leaf_nodes=13,
        max_bins=80,
        learning_rate=0.093,
        l2_regularization=1,
        min_samples_leaf=18,
        random_state=2041,
        early_stopping=False,
    )
    net.fit(x, y, sample_weight=w * (1 + 1.3 * (y > 0)))
    return net


def valid_move(z, r):
    return r["mode"] not in BLOCK and trial.usable(z, r["base"])


def validate(net, rows):
    x = np.concatenate([r["x"] for r in rows])
    scores = net.predict(x)
    best = []
    offset = 0
    for r in rows:
        n = len(r["ys"])
        j = int(np.argmax(scores[offset : offset + n]))
        z = r["ys"][j]
        best.append(
            (
                float(scores[offset + j]),
                valid_move(z, r),
                r["id"],
                z["gap"] <= 0.35 < r["base"]["gap"],
                r["mode"],
            )
        )
        offset += n
    level = max([0.0] + [a + 0.000001 for a, b, *_ in best if not b])
    safe = [z for z in best if z[0] >= level]
    if len({v[2] for v in safe}) < 2:
        safe = []
        level = 2.0
    return dict(
        limit=level,
        calibration=len(best),
        accepted=len(safe),
        roofs=len({v[2] for v in safe}),
        passes=sum(v[3] for v in safe),
        errors=sum(not v[1] for v in safe),
    )


def main():
    verify()
    confirm(read(extra.RESULT)["files"])
    roles = read(SPLIT)["roles"]
    nets = {}
    meta = {}
    for path in [None, *TRAIN]:
        dataset = archived(path, roles) if path else new(roles)
        for kind in sorted(dataset):
            a = dataset[kind]["train"]
            b = dataset[kind]["calibration"]
            names = a[0]["names"]
            if kind in nets or not all(r["names"] == names for r in a + b):
                raise ValueError(kind)
            nets[kind] = fit(a)
            low = min(z["gap"] for r in a for z in r["ys"])
            meta[kind] = dict(
                names=names,
                training=sum(len(r["ys"]) for r in a),
                minTargetGapM=low,
                **validate(nets[kind], b),
            )
            print(kind, meta[kind]["training"], meta[kind]["accepted"], meta[kind]["passes"])
    trial.offer.save(WEIGHTS, nets)
    seal(
        RULE,
        dict(
            info=meta,
            files=files(
                WEIGHTS,
                __file__,
                OUT / "families.md",
                extra.RESULT,
                trial.dev.MANIFEST,
                trial.RULES,
                *TRAIN,
            ),
        ),
    )


if __name__ == "__main__":
    main()
