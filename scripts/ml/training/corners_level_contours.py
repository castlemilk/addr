"""Ablation isolating broken corners with both incident supports and local material evidence."""

import pickle

import cv2
from sklearn.ensemble import ExtraTreesClassifier

from . import (
    chips_level_contours as chips,
)
from . import (
    data_level_contours as d,
)
from . import (
    predict_level_contours as first,
)
from .reserve_level_contours import FIXED, OUT, ROOT, WORK, digest, read, seal

MODEL = ROOT / "corner.pkl"
RULES = OUT / "corner-fit.json"
PRED = WORK / "corner.json"
LOCK = OUT / "corner-lock.json"


def eligible(x):
    count, along, support, angle, fraction, convex, compact, _, visible, similar, _ = x
    return (
        count >= 3
        and along < 0.94
        and support > 0.48
        and angle > 0.975
        and fraction < 0.10
        and convex > 0.55
        and compact > 0.023
        and visible > 0.18
        and similar > 0.55
    )


def train():
    block = read(WORK / "chips.json")
    if block["source"] != digest(chips.__file__):
        raise ValueError("Examples changed")
    opts = [z for r in block["train"] for z in r["options"]]
    model = ExtraTreesClassifier(
        n_estimators=192, max_features=0.55, min_samples_leaf=4, random_state=28149
    )
    model.fit([z["x"] for z in opts], [z["hit"] > 0.94 and z["cov"] > 0.85 for z in opts])
    valid = block["calibration"]
    score = iter(model.predict_proba([q["x"] for r in valid for q in r["options"]])[:, 1])
    candidates = [[(float(next(score)), q) for q in r["options"]] for r in valid]

    def test(thr):
        actions = [
            max(
                ((s, q) for s, q in entries if s >= thr and eligible(q["x"])),
                key=lambda c: c[0],
                default=None,
            )
            for entries in candidates
        ]
        accepted = [z[1] for z in actions if z]
        return dict(
            t=thr,
            total=len(actions),
            eligible=len(accepted),
            bad=sum(q["hit"] < 0.65 for q in accepted),
            good=sum(q["hit"] > 0.94 and q["cov"] > 0.85 for q in accepted),
            roofs=len({r["src"] for r, z in zip(valid, actions, strict=True) if z}),
        )

    table = [test(j / 100) for j in range(60, 102)]
    limit = max(0.8, min(1.01, min(m["t"] for m in table if m["bad"] == 0) + 0.03))
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(model, protocol=5))
    seal(
        RULES,
        dict(
            n=len(opts),
            fitCases=len(block["train"]),
            files={
                str(f): digest(f)
                for f in [
                    MODEL,
                    __file__,
                    chips.__file__,
                    WORK / "chips.json",
                    OUT / "corner-plan.md",
                    first.BIND,
                ]
            },
            curve=table,
            chosen=test(limit),
        ),
    )
    print(test(limit))


def load():
    a = read(RULES)
    for f, h in a["files"].items():
        if digest(f) != h:
            raise ValueError(f)
    return pickle.loads(MODEL.read_bytes()), a["chosen"]["t"]


def result(sc, p, g, state, others):
    model, t = state
    opts = list(chips.candidates(sc, p, g))
    if not opts:
        return []
    out = []
    for (opt, x), prob in zip(opts, model.predict_proba([x for _, x in opts])[:, 1], strict=True):
        veto = any(opt.delta.distance(m) * g < 0.20 for m in others)
        out.append(
            dict(
                prob=float(prob),
                x=x,
                shape=d.dump(opt.shape),
                veto=veto,
                accepted=bool(prob >= t and eligible(x) and not veto),
            )
        )
    return sorted(out, key=lambda z: -z["prob"])


def main():
    cv2.setNumThreads(1)
    if read(first.BIND)["files"] != first.signature():
        raise ValueError("Input drift")
    train()
    state = load()
    catalog = {r["code"]: r for r in read(FIXED)}
    world = {k: p for k, _, _, _, p in d.records()}
    rows = {}
    for k, path, key, g, p in d.records():
        near = list(first.neighbours(p, k, world, catalog))
        rows[k] = result(d.scene(path, key, True), p, g, state, near)
    seal(PRED, rows)
    seal(LOCK, dict(files={str(f): digest(f) for f in [PRED, RULES, first.BIND]}))
    print("changed", sum(any(z["accepted"] for z in q) for q in rows.values()))


if __name__ == "__main__":
    main()
