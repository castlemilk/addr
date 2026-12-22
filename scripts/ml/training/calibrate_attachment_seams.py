"""Select a review rule using only separate calibration buildings."""

from pathlib import Path

import numpy as np
from shapely import from_wkt

from .. import roof_attachment_seam as detector
from . import collect_attachment_seams as data
from . import fit_attachment_seams as fit
from . import freeze_join_review as prior
from .reserve_contact_check import digest, prev, read, write
from .reserve_roof_seams import CACHE, OUT, jobs
from .score_lower_sections import measure
from .wall_validation import current


def models():
    meta = read(OUT / "fit.json")
    if meta["weights"] != digest(OUT / "seam.npz") or meta["version"] != fit.versions():
        raise ValueError("Changed weights or code")
    return (
        dict(np.load(OUT / "seam.npz")),
        prior.weights(),
        dict(np.load(prior.parent.OUT / "walls.npz")),
        dict(read(prior.OUT / "policy.json")["rule"], alternatives=True),
        read(prior.parent.OUT / "agreement.json")["reviewRule"],
    )


def cases(job, bundle):
    w, old, base, rule, anc = bundle
    matrix, indices = data.load(job)
    scores = fit.infer(matrix, w)
    wall = prior.last_picks(job, base)
    first = last = idx = 0
    for (bank, j, x, v), s in zip(prior.scores(job, old), wall, strict=True):
        last = np.searchsorted(indices, idx + len(j))
        sub = indices[first:last] - idx
        assert np.array_equal(matrix[first:last, : x.shape[1]], x[sub]) or np.allclose(
            matrix[first:last, : x.shape[1]], x[sub], atol=0.00011
        )
        yield bank, (j, x, v, s, rule, anc, sub, matrix[first:last], scores[first:last])
        idx += len(j)
        first = last
    assert last == len(indices)


def predict(p, near, old, b, args):
    return detector.evaluate(p, 0.125, near, old, b["bank"], args)


def calibration():
    bundle = models()
    training = read(OUT / "fit.json")
    seen = set(training["roofs"])
    ctrl = current("validation")
    cases_out = []
    rosters = set()
    for job in jobs("validation"):
        _, t, s, *_ = job
        assert t not in training["tiles"]
        raw, near, _ = prev.inputs(t, s)
        for a, y, (b, args) in zip(raw, prev.labels(t, s), cases(job, bundle), strict=True):
            r, old, _ = next(ctrl)
            uid = r["uid"]
            assert uid == a["uid"] == b["uid"] == y["uid"] and uid not in seen
            rosters.add(uid)
            if not old or old.get("pick"):
                continue
            p = from_wkt(a["p"])
            plans = predict(p, near[uid], old, b, args)
            if not any(plans.values()):
                continue
            truth = from_wkt(y["reference"])
            for q in [plans["earlier"], plans["baseline"], *plans["options"]]:
                if q:
                    q["metric"] = measure(p, truth, q, 0.125, near[uid])
            cases_out.append(dict(uid=uid, tile=t, kind=y["kind"], **plans))
    assert next(ctrl, None) is None
    print(len(rosters), len(cases_out), sum(len(r["options"]) for r in cases_out))
    write(
        CACHE / "calibration.json",
        dict(
            buildings=sorted(rosters),
            cases=cases_out,
            weights=training["weights"],
            module=digest(Path(detector.__file__)),
        ),
    )


if __name__ == "__main__":
    calibration()
