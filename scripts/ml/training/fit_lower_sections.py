"""Fit on distinct real upper and complete building outlines. Never use test labels."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .collect_lower_sections import WORK, labels, load
from .select_patch_support import infer
from .train_interior_valleys import export


def train():
    rows, x = load("train")
    p, r = labels("train", rows).T
    val, z = load("calibration")
    pv, rv = labels("calibration", val).T
    ia = np.repeat([a["kind"] == "level" for a in rows], [a["count"] for a in rows])
    print("train positive", sum((p >= 0.65) & (r >= 0.65)), sum(ia))
    for name, target, w, mask, seed in (
        ("extent", (p >= 0.78) & (r >= 0.43), 20, np.ones(len(x), bool), 541),
        ("part", p >= 0.84, 9, np.ones(len(x), bool), 776),
        ("rank", (p >= 0.66) & (r >= 0.62), 5, ia, 782),
    ):
        h = HistGradientBoostingClassifier(
            max_iter=140,
            max_leaf_nodes=14,
            min_samples_leaf=23,
            l2_regularization=2.5,
            learning_rate=0.092,
            early_stopping=False,
            random_state=seed,
        )
        h.fit(x[mask], target[mask], sample_weight=np.where(target[mask], w, 1))
        path = WORK / (name + ".npz")
        np.savez_compressed(path, **export(h))
        with np.load(path) as ck:
            score = infer(z, dict(ck))
        np.testing.assert_allclose(score, h.predict_proba(z)[:, 1], atol=1e-7)
        np.save(WORK / (name + ".npy"), score)
        k = 0
        win = []
        for a in val:
            if a["count"]:
                j = k + score[k : k + a["count"]].argmax()
                win.append((score[j], pv[j], rv[j], a["kind"]))
            k += a["count"]
        print(
            name,
            len(win),
            [
                (round(s, 3), round(a, 2), round(b, 2), t[0])
                for s, a, b, t in sorted(win, reverse=True)[:20]
            ],
        )


if __name__ == "__main__":
    train()
