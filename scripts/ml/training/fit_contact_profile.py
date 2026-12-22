"""Calibrate the second decision on training folds and validation only."""

from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from .. import roof_contact_profile as profile
from ..roof_contact_detector import weights
from .section_contact_data import DEST, digest, write
from .train_contact_decision import development, gate, load, relief_bank, train


def limits(x, h, y):
    pos = y[:, :2].min(1) >= 0.65
    return dict(
        dropPerMetre=float((h[pos, 37] / x[pos, 17]).max()),
        depth=float(np.percentile(x[pos, 17], 10)),
        aspect=float(np.percentile(x[pos, 18], 25)),
    )


def check(x, h, y, original, domain, partial):
    scores = gate.predict(gate.design(x, h), original)
    eligible = gate.eligible(x, h) & (y[:, 2] > 1.25) & (y[:, 3] == 0)
    prior = eligible & (x[:, 19] >= partial["span"]) & (scores >= partial["threshold"])
    new = profile.partial(x, h, domain) & eligible & ~prior
    return np.column_stack((np.where(new, scores, -1000), y[:, :2]))


def run():
    x, y = development("fit")
    h = relief_bank("fit")
    tiles = np.array([r["tile"] for r in load("fit")[0] if "position" in r])
    keep = np.isfinite(h).all(1)
    x, h, y, tiles = x[keep], h[keep], y[keep], tiles[keep]
    w = weights()["surface"]
    cv = []
    for a, b in GroupKFold(5).split(x, groups=tiles):
        domain = limits(x[a], h[a], y[a])
        model = train(gate.design(x[a], h[a]), y[a])
        cv.append(check(x[b], h[b], y[b], model, domain, w))
    domain = limits(x, h, y)
    v, r = development("validation")
    z = relief_bank("validation")
    dev = check(v, z, r, w, domain, w)
    folds = np.vstack(cv)
    results = []

    def tally(data, limit):
        score, precision, recall = data.T
        take = score >= limit
        return dict(
            hit=int((take & (np.minimum(precision, recall) >= 0.65)).sum()),
            false=int((take & (precision < 0.65)).sum()),
            draw=int(take.sum()),
        )

    for cut in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
        results.append(dict(cut=cut, folds=tally(folds, cut), validation=tally(dev, cut)))
    ok = [
        r
        for r in results
        if not r["folds"]["false"]
        and not r["validation"]["false"]
        and r["folds"]["hit"] >= 2
        and r["validation"]["hit"] > 0
    ]
    limit = ok[0]["cut"] if ok else 1e6
    domain["threshold"] = limit
    print(domain, results)
    write(
        DEST / "profile.json",
        dict(
            limits=domain,
            sweep=results,
            model=digest(DEST / "model.json"),
            code=digest(Path(profile.__file__)),
            trainer=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    run()
