"""Adjudicate eave extensions against a wide photograph and both geometric hypotheses."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from . import canopy_wing_photos as photos
from . import select_canopy_endpoint as selector

learn = selector.learn


def hypotheses(ops, a, b, incumbent, base, optical, rule):
    """Return one existing choice and one independently supported alternate, with confidence."""
    if base >= 0 and ops[base]["mode"] in ("rim", "junction"):
        return base, 2.0, -1, -1.0
    vision = np.asarray(optical)
    projected = np.array([q["mode"] in ("mapped", "photographed") for q in ops])
    if not projected.any():
        return base, 2.0, -1, -1.0
    photo, crest = vision.T
    valid = projected & (crest >= rule["ridge"])
    if base >= 0:
        keep = photo[base] if valid[base] else 0.0
        # An independently registered photograph can anchor the end even where the tree
        # hides the ridge. To overturn it, both visible shoulders must favour the nearer end.
        if selector.photographed_anchor(ops, incumbent) and base == incumbent:
            keep = 2.0
    else:
        keep = -1.0
    cred = rule["vision"] * photo + (1 - rule["vision"]) * a
    permit = valid & (a >= rule["floor"])
    if not permit.any():
        return base, keep, -1, -1.0
    j = int(np.argmax(np.where(permit, cred + 0.10 * b, -np.inf)))
    return base, keep, j, float(cred[j])


def decide(options, a, b, incumbent, base, optical, rule):
    kept, s, new, t = hypotheses(options, a, b, incumbent, base, optical, rule)
    if kept >= 0 and s >= rule["veto"]:
        return kept
    return new if t >= rule["accept"] else -1


def development():
    rows = learn.data("dev")
    legacy = learn.prior.dataset("dev")
    learn.prior.score_all(legacy)
    selector.previous.assign([q for r in legacy for c in r["data"] for q in c["candidates"]])
    prev = {
        (c["key"], c["group"]): selector.existing(c["candidates"])
        for r in legacy
        for c in r["data"]
    }
    keys, x = photos.dataset("dev")
    predictions = {tuple(q[:3]): v for q, v in zip(keys, photos.score(x), strict=True)}
    del x
    events = []
    main = selector.policy()
    for r in rows:
        for c in r["data"]:
            ops = c["options"]
            if not ops:
                continue
            xx = learn.features(ops)
            a, b = learn.scores(xx)
            a = selector.blend(a, learn.paired_scores(xx), main["pairedWeight"])
            i = selector.incumbent_index(ops, prev.get((c["key"], c["group"])))
            base = selector.select_index(ops, (a, b), i, main)
            optical = [
                predictions.get((c["key"], c["group"], k), [0.0, 0.0]) for k in range(len(ops))
            ]
            events.append((c, ops, a, b, i, base, optical))
    return events


def fit():
    events = development()
    groups = np.array([c["group"] for c, *_ in events])
    start = np.array([c["startError"] for c, *_ in events])
    truth = [np.array([q["error"] for q in ops]) for _, ops, *_ in events]
    natural = groups == "natural"
    pos = np.isin(groups, ("covered", "beside", "short-wing", "offset-eave"))
    neg = [groups == k for k in ("true-stop", "unshifted-stop", "false-crease", "intact-wing")]
    best = None
    th = np.r_[np.arange(0.04, 0.97, 0.045), 0.98, 0.993, 1.01]
    for crest, vision, floor in product((0.4, 0.8, 0.95), (0.55, 0.8, 1.0), (0.03, 0.16, 0.36)):
        params = dict(ridge=crest, vision=vision, floor=floor)
        h = [hypotheses(*e[1:], params) for e in events]
        kept, keep_score, j, rescue = np.array(h).T
        ke = np.array(
            [v[int(i)] if i >= 0 else s for v, i, s in zip(truth, kept, start, strict=True)]
        )
        je = np.array([v[int(i)] if i >= 0 else s for v, i, s in zip(truth, j, start, strict=True)])
        for veto in np.r_[0.0, np.arange(0.05, 0.96, 0.05), 0.99]:
            keep = (kept >= 0) & (keep_score >= veto)
            add = (~keep)[None] & (rescue[None] >= th[:, None])
            errors = np.where(keep[None], ke[None], np.where(add, je[None], start[None]))
            moved = keep[None] | add
            nc = np.stack([moved[:, n].sum(1) for n in neg])
            change = start[None] - errors
            plus = (errors[:, pos] <= 0.50) & (start[pos] > 0.50)
            minus = (errors[:, pos] > 0.50) & (start[pos] <= 0.50)
            safe = (
                (nc[0] <= 3)
                & (nc[1] <= 2)
                & (nc[2] <= 2)
                & (nc[3] <= 2)
                & (change[:, natural].sum(1) >= -0.08)
            )
            useful = (
                plus.sum(1) - minus.sum(1) + change[:, pos].sum(1) + 3 * change[:, natural].sum(1)
            )
            # A physical overrun costs more than a single recovered endpoint.
            value = (
                useful
                - 12 * nc[0]
                - 8 * nc[1]
                - 7 * nc[2]
                - 6 * nc[3]
                + 2 * np.minimum(change[:, ~pos], 0).sum(1)
            )
            if not safe.any():
                continue
            z = int(np.argmax(np.where(safe, value, -np.inf)))
            if best is None or value[z] > best[0]:
                summary = {
                    k: dict(
                        moves=int(moved[z, groups == k].sum()),
                        misses=int((errors[z, groups == k] > 0.50).sum()),
                        coveredError=float(errors[z, groups == k].sum()),
                    )
                    for k in sorted(set(groups))
                }
                best = (
                    float(value[z]),
                    dict(**params, veto=float(veto), accept=float(th[z])),
                    summary,
                )
    if best is None:
        raise ValueError("No wide-view decision met the validation stop criteria")
    score, rule, groups = best
    learn.cases.corpus.save(
        learn.OUT / "whole-wing-selection.json",
        dict(
            rule=rule,
            groups=groups,
            score=score,
            widePhoto=learn.prior.sha(learn.OUT / "whole-wing-photo.json"),
            ranker=learn.prior.sha(learn.OUT / "selection.json"),
            source=learn.prior.sha(Path(__file__)),
        ),
    )
    print("Selected whole-roof check", rule, groups, flush=True)


@lru_cache(maxsize=1)
def policy():
    r = learn.old.read(learn.OUT / "whole-wing-selection.json")
    if (
        r["widePhoto"] != learn.prior.sha(learn.OUT / "whole-wing-photo.json")
        or r["ranker"] != learn.prior.sha(learn.OUT / "selection.json")
        or r["source"] != learn.prior.sha(Path(__file__))
    ):
        raise ValueError("Photographic decision is no longer bound to these weights")
    return r["rule"]


def native(frame, line, end, ops, a, b, incumbent, base):
    caps = [i for i, q in enumerate(ops) if q["mode"] in ("mapped", "photographed")]
    if not caps or (base >= 0 and base not in caps):
        return base
    obs = np.zeros((len(ops), 2))
    obs[caps] = photos.score(
        [photos.view(frame, learn.path(line), end, ops[i]["distanceM"]) for i in caps]
    )
    return decide(ops, a, b, incumbent, base, obs, policy())


if __name__ == "__main__":
    fit()
