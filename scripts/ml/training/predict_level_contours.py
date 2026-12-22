"""Target-free inference. Keep the raw choice, the constrained repair and the whole candidate set apart."""

from pathlib import Path

import cv2
from shapely.affinity import translate

from .. import level_contours as geom
from . import data_level_contours as d
from . import edges_level_contours as edges
from . import train_level_contours as train
from .reserve_level_contours import FIXED, LOCK, OUT, WORK, digest, read, seal, verify

PRED = WORK / "predictions.json"
BIND = OUT / "predictions-lock.json"
HERE = Path(__file__).parent


def neighbours(p, code, world, catalog):
    r = catalog[code]
    x, y = r["origin"]
    for other, q in world.items():
        if other == code or r["base"] != catalog[other]["base"]:
            continue
        dx, dy = catalog[other]["origin"]
        local = translate(q, dx - x, dy - y)
        if local.distance(p) < 22 / r["g"] and local.intersection(p).area < 0.03 * min(
            p.area, local.area
        ):
            yield local


def decide(candidates, cutoffs):
    # A slide affects both ends of one visible run. Require both colour and mask support
    # for accepting these more destructive edits on real intact roofs.
    raw = None
    final = None
    for n, r in enumerate(candidates):
        if r["score"] >= 0.5 and raw is None:
            raw = n
        if r["reason"] or r["score"] < cutoffs[r["head"]]:
            continue
        if final is None:
            final = n
    return raw, final


def predict(sc, p, g, models, cutoffs, nearby=()):
    field = sc.field(p)
    proposals = []
    for opt in geom.offers(p, g, sc.cache, sc.im.shape[1::-1]):
        x = geom.describe(p, opt, g, sc, field)
        if x is not None:
            proposals.append(("grow", opt.kind, opt.shape, x))
    for q, x in edges.proposed(sc, p, g, field):
        proposals.append(("slide", "inward" if x[0] < 0 else "outward", q, x))
    entries = []
    for head in models:
        opts = [z for z in proposals if z[0] == head]
        if not opts:
            continue
        probs = models[head].predict_proba([z[3] for z in opts])[:, 1]
        for (_, kind, q, x), prob in zip(opts, probs, strict=True):
            reason = train.veto(head, x)
            if head == "slide" and not reason:
                # Near either end a competing detection or foliage may look like a strong step.
                ends = [x[17:28], x[28:39]]
                if (
                    min(z[1] for z in ends) < 0.30
                    or min(z[0] for z in ends) < 0.067
                    or max(z[6] for z in ends) > 0.22
                ):
                    reason = "unconfirmed ends"
                elif abs(x[0]) > 1.65 or prob < 0.96:
                    reason = "large or marginal slide"
            added = q - p
            if any(added.distance(other) * g < 0.20 for other in nearby if not added.is_empty):
                reason = "mapped building contact"
            entries.append(
                dict(
                    kind=kind,
                    head=head,
                    score=round(float(prob), 8),
                    reason=reason,
                    shape=d.dump(q),
                )
            )
    entries.sort(key=lambda s: -s["score"])
    raw, checked = decide(entries, cutoffs)
    return dict(before=d.dump(p), offers=entries, raw=raw, checked=checked)


def signature():
    files = [
        __file__,
        train.FIT,
        FIXED,
        d.BASE / "predictions.json",
        LOCK,
        WORK.parent / "landmark-eaves/dashboard.json",
        HERE / "judge_whole_eaves.py",
        HERE / "score_eave_routing.py",
        OUT / "split.json",
        WORK / "catalog.json",
        PRED,
    ]
    return {str(f): digest(f) for f in files}


def main():
    verify()
    cv2.setNumThreads(1)
    models, threshold = train.reload()
    batch = list(d.records())
    catalog = {r["code"]: r for r in read(FIXED)}
    world = {k: p for k, _, _, _, p in batch}
    if len(batch) != 190 or set(world) != set(catalog):
        raise ValueError("Lost site")
    rows = []
    for i, (code, path, key, g, p) in enumerate(batch):
        r = catalog[code]
        if key != r["sha"] or abs(g - r["g"]) > 1.0e-8:
            raise ValueError(code)
        sc = d.scene(path, key, True)
        near = list(neighbours(p, code, world, catalog))
        row = predict(sc, p, g, models, threshold, near)
        rows.append(dict(code=code, sha=key, g=g, near=len(near), **row))
        if i % 35 == 0:
            print(i)
    seal(PRED, rows)
    seal(
        BIND,
        dict(
            files=signature(),
            masks={k: digest(d.BASE / "sam" / (k + ".npz")) for _, _, k, _, _ in batch},
            threshold=threshold,
        ),
    )
    print(len(rows), *(sum(r[s] is not None for r in rows) for s in ["raw", "checked"]))


if __name__ == "__main__":
    main()
