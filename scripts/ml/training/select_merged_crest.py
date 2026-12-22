"""Choose stopping thresholds on separate development photos and fragment controls."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from . import learn_merged_crest as fit
from .valley_span_metrics import measure

m, d, old = fit.model, fit.dataset, fit.old


def rules(merged):
    if merged:
        return [
            dict(merged=v, other=2.0, relative=r, gain=q, seam=s)
            for v, (r, q), s in product(
                (0.22, 0.46, 0.65), ((0.04, 0.025), (0.15, 0.075)), (0.0, 0.6, 1.05, 1.55)
            )
        ]
    return [
        dict(merged=2.0, other=v, relative=r, gain=q, seam=0.0)
        for v, r, q in product((0.28, 0.46, 0.64, 0.78, 0.92, 1.1), (0.06, 0.18), (0.035, 0.11))
    ]


def counts(p, t):
    errors = np.linalg.norm(p - t, axis=1)
    u = m.unit(t[1] - t[0])
    signed = np.array([-(p[0] - t[0]) @ u, (p[1] - t[1]) @ u])
    return np.r_[
        (errors <= 0.5).sum(),
        (signed > 0.5).sum(),
        (signed < -0.5).sum(),
        errors.clip(0, 6).sum(),
        np.maximum(signed, 0).sum(),
    ]


def native(truth, lines, g):
    obs = measure(
        [(m.geom.base.path(t) * g).tolist() for t in truth],
        [(m.geom.base.path(line) * g).tolist() for line in lines if line["kind"] == "ridge"],
    )
    return np.array(
        [
            len(obs["matches"]),
            len(obs["whole"]),
            len(obs["precise"]),
            obs["coveredM"],
            obs["unsupportedM"],
        ]
    )


def evaluate(job):
    split, row, base, marks = job
    cv2.setNumThreads(1)
    im, roof, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    frame = m.Frame(im, roof, g)
    profiles = [rules(False), rules(True)]
    results = [np.zeros((len(ps), 12)) for ps in profiles]
    drawings = [{} for _ in profiles[0]]
    for lines, slot, members, truth, mode in fit.trials(frame, base, marks, split):
        inspected = m.inspect(frame, lines, slot, members)
        if inspected is None:
            continue
        a, b, seed, pred = inspected
        merged = len(members) > 1
        natural = mode == "natural"
        group = int(merged)
        locked = (
            m.blocked_ends(
                lines, slot, base["edits"], {int(k): v for k, v in base["mapping"].items()}
            )
            if natural
            else [False, False]
        )
        start = counts(seed, truth) if truth is not None else None
        for i, rule in enumerate(profiles[group]):
            ia, ib = m.selection(a, b, seed, pred, rule, merged, locked)
            if not ia and not ib:
                continue
            p = np.array([a.points[ia], b.points[ib]])
            if natural and not merged:
                drawings[i][slot] = p
            if start is None:
                continue
            delta = counts(p, truth) - start
            weight = 1 if natural else 0.5
            results[group][i, :5] += weight * delta
            was = np.linalg.norm(seed - truth, axis=1) <= 0.5
            now = np.linalg.norm(p - truth, axis=1) <= 0.5
            results[group][i, 5] += weight * (was & ~now).sum()
            results[group][i, 6] += weight * (~was & now).sum()
    cache = {}
    base_counts = native(marks, base["lines"], g)
    for i, changed in enumerate(drawings):
        sig = tuple((j, tuple(p.ravel())) for j, p in changed.items())
        if sig not in cache:
            ls = [
                dict(line, points=(changed[j] / g).tolist()) if j in changed else line
                for j, line in enumerate(base["lines"])
            ]
            cache[sig] = native(marks, ls, g) - base_counts if changed else np.zeros(5)
        results[0][i, 7:] = cache[sig]
    return results


def select():
    jobs = fit.fold_jobs("dev")
    with ProcessPoolExecutor(6) as workers:
        rows = list(workers.map(evaluate, jobs, chunksize=2))
    alternatives = []
    winners = []
    for group in (0, 1):
        stats = np.stack([r[group] for r in rows]).sum(0)
        opts = []
        for p, x in zip(rules(group == 1), stats, strict=True):
            (
                correct,
                over,
                short,
                err,
                past,
                lost,
                gained,
                hits,
                whole,
                precise,
                covered,
                unsupported,
            ) = x
            # Native drawn length must earn its place on the roof. A lost good end
            # and a new overrun each carry more cost than a single rescued short tip.
            utility = float(
                correct
                - 0.9 * lost
                - 0.7 * over
                - 0.18 * err
                - 0.18 * past
                + 3 * hits
                + whole
                + precise
                + 0.45 * covered
                - 0.8 * unsupported
            )
            if not group and (hits < 0 or covered < -0.1 or unsupported > max(1.0, 0.65 * covered)):
                utility -= 10000
            opts.append(
                dict(
                    rule=p,
                    utility=utility,
                    delta=dict(
                        zip(
                            (
                                "correctEnds",
                                "overshoots",
                                "shortEnds",
                                "tipErrorM",
                                "overrunM",
                                "lostGoodEnds",
                                "gainedGoodEnds",
                                "matches",
                                "full",
                                "precise",
                                "coveredM",
                                "unsupportedM",
                            ),
                            x.tolist(),
                            strict=True,
                        )
                    ),
                )
            )
        best = max(opts, key=lambda o: o["utility"])
        alternatives.append(opts)
        winners.append(best)
    u, v = [w["rule"] for w in winners]
    # Keep separate development thresholds for merges and standalone fragments.
    selected = dict(
        merged=v["merged"],
        other=u["other"],
        relative=u["relative"],
        gain=u["gain"],
        seam=v["seam"],
        mergeRelative=v["relative"],
        mergeGain=v["gain"],
    )
    old.corpus.save(
        d.OUT / "selection.json",
        dict(
            training=m.whole.sha(d.OUT / "training.json"),
            selector=m.whole.sha(Path(__file__)),
            rule=selected,
            developmentRoofs=len(jobs),
            developmentInputs=m.whole.sha(d.WORK / "dev-parent.jsonl"),
            alternatives=alternatives,
            winners=winners,
            controls="Survey-derived fragment errors on intact original development photos. The 0.5 m endpoint tolerance is Euclidean.",
        ),
    )
    print(selected, winners, flush=True)


if __name__ == "__main__":
    select()
