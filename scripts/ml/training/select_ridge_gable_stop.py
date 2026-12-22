"""Calibrate the whole-wing stop decision on independent roofs before drawing either fresh panel."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from . import learn_ridge_gable_stop as fit

core, wing, d, old, pick = fit.core, fit.wing, fit.d, fit.old, fit.pick
sha = fit.sha


def profile():
    return [
        dict(prior=p, gable=g, axis=a, path=s, reach=r, veto=0.12)
        for p, g, a, s, r in product(
            (0.0, 0.45, 0.85, 1.3, 1.75),
            (0.60, 0.78, 0.90, 1.03, 1.18),
            (0.20, 0.43, 0.65, 0.81),
            (0.15, 0.34, 0.53),
            (0.42, 0.90, 2.4),
        )
    ]


def sample_data():
    seal = old.read(d.WORK / "dev-seal.json")
    if seal["cases"] != sha(d.WORK / "dev-choices.jsonl") or seal["model"] != sha(
        d.OUT / "training.json"
    ):
        raise ValueError("Development observations changed")
    raw = {r["id"]: r for r in old.corpus.records(d.WORK / "dev-wing-features.jsonl")}
    roofs = []
    for roof in old.corpus.records(d.WORK / "dev-choices.jsonl"):
        h = raw.pop(roof["id"])["samples"]
        samples = []
        for r, extra in zip(roof["samples"], h, strict=True):
            z, s = pick.unpack(r)
            j, rating = (
                (0, None)
                if extra is None
                else (int(extra[0]), wing.ratings(z, extra[0], np.array(extra[1])))
            )
            oi, value = core.selected(z, s, core.policy())
            samples.append((r["slot"], r["end"], r["mode"], z, s, j, rating, oi, value, r["truth"]))
        roofs.append(dict(id=roof["id"], g=roof["g"], samples=samples))
    if raw:
        raise ValueError("Unknown development roofs")
    return roofs


def shortlist(roofs, rules):
    p, g, a, s, r, v = [
        np.array([q[key] for q in rules])
        for key in ("prior", "gable", "axis", "path", "reach", "veto")
    ]
    results = np.zeros((len(rules), 3, 9))
    for roof in roofs:
        for _, _, mode, z, local, j, rating, oi, _, t in roof["samples"]:
            chosen = np.full(len(rules), oi)
            if rating is not None:
                gable, axis, regular, _, ratio = rating
                chosen = np.where((oi != 0) & z.eave[oi] & (gable < v), 0, chosen)
                valid = (
                    (gable + p * regular >= g)
                    & (axis >= a)
                    & (local["path"][j] >= s)
                    & (ratio <= r)
                )
                chosen[valid] = j
            stats = pick.statistics(z, t)
            idx = 0 if mode == "native" else 2 if mode == "actual-stop" else 1
            results[:, idx] += stats[chosen]
    pool = []
    for idx, (rule, delta) in enumerate(zip(rules, results, strict=True)):
        native, cut, real_stops = delta

        def utility(x):
            won, lost, over, worse, past, false, covered, error, _ = x
            return (
                4.5 * won
                - 6 * lost
                - 10 * over
                - 3 * worse
                - 2 * past
                - 0.52 * false
                + 0.60 * covered
                + 0.28 * error
            )

        score = utility(native) + 0.44 * utility(cut) + 0.90 * utility(real_stops)
        if native[2] or real_stops[2] or cut[2] > max(1, 0.075 * cut[0]):
            score -= 1000 * (native[2] + real_stops[2] + max(0, cut[2] - max(1, 0.075 * cut[0])))
        pool.append(
            dict(
                index=idx,
                rule=rule,
                utility=float(score),
                native=native.tolist(),
                cut=cut.tolist(),
                realStops=real_stops.tolist(),
            )
        )
    ranked = sorted(pool, key=lambda q: -q["utility"])
    unique = {}
    for q in ranked:
        k = tuple(np.round(np.r_[q["native"], q["cut"], q["realStops"]], 3))
        unique.setdefault(k, q)
    distinct = list(unique.values())
    candidates = distinct[:18]
    # A high-recall shortlist can discard every policy that protects a previously
    # overlong tip. Check the conservative frontier in the real drawings too.
    for lost, worse in ((0, 0), (1, 0), (0, 1)):
        safe = [
            q
            for q in distinct
            if q["native"][1] <= lost
            and q["native"][3] <= worse
            and q["native"][2] == 0
            and q["realStops"][2] == 0
        ]
        candidates.extend(safe[:28])
    for conf in (0.43, 0.65, 0.81):
        for probability in (0.78, 0.90, 1.03, 1.18):
            candidates.extend(
                [
                    q
                    for q in distinct
                    if q["rule"]["axis"] == conf and q["rule"]["gable"] == probability
                ][:4]
            )
    candidates = list({q["index"]: q for q in candidates}.values())
    off = dict(prior=0.0, gable=2.0, axis=1.0, path=1.0, reach=0.0, veto=0.12)
    candidates.append(dict(index=-1, rule=off, utility=0.0, native=[], cut=[], realStops=[]))
    return candidates


def assess(pack):
    roof, base, marks, alt = pack
    g = roof["g"]
    nat = [q for q in roof["samples"] if q[2] == "native"]
    initial, initial_ends = pick.actual(marks, base["lines"], g)
    memo = {}
    values = []
    for item in alt:
        rule = item["rule"]
        proposals = []
        for slot, side, _, z, s, j, r, _, _, _ in nat:
            out, value = wing.decide(z, s, core.policy(), j, r, rule)
            if out:
                proposals.append((value[out] - value[0], slot, side, z, s, out))
        lines, moves = core.render_moves(base["lines"], g, proposals)
        key = tuple(sorted((m["inputToParentSlot"], m["end"], *m["tip"]) for m in moves))
        if key not in memo:
            if not key:
                memo[key] = np.zeros(10)
            else:
                scores, ends = pick.actual(marks, lines, g)
                common = initial_ends.keys() & ends.keys()
                over = sum(int(((initial_ends[k] <= 0.5) & (ends[k] > 0.5)).sum()) for k in common)
                worse = sum(
                    int(((ends[k] > 0.5) & (ends[k] > initial_ends[k] + 0.25)).sum())
                    for k in common
                )
                memo[key] = np.r_[
                    scores - initial,
                    over,
                    worse,
                    len(initial_ends.keys() - ends.keys()),
                    len(moves),
                ]
        values.append(memo[key])
    return np.stack(values)


def main():
    roofs = sample_data()
    shortlist_ = shortlist(roofs, profile())
    base = {r["id"]: (b, marks) for _, r, b, marks in pick.fit.training_jobs("dev")}
    with ProcessPoolExecutor(5) as workers:
        results = np.stack(
            list(workers.map(assess, [(r, *base[r["id"]], shortlist_) for r in roofs], chunksize=4))
        ).sum(0)
    ranked = []
    for q, x in zip(shortlist_, results, strict=True):
        hit, fp, whole, exact, cov, extra, new, worse, lost, moves = x
        score = (
            5.5 * hit
            - 4 * fp
            + 1.3 * whole
            + 2.2 * exact
            + 0.75 * cov
            - 0.75 * extra
            - 10 * new
            - 5 * worse
            - 5 * lost
            + 0.18 * q["utility"]
        )
        if hit < 0 or fp > 0 or new or worse or cov < -0.1 or extra > max(1.0, 0.9 * cov):
            score -= 10000
        ranked.append(
            dict(
                **q,
                score=float(score),
                drawnDelta=dict(
                    zip(
                        (
                            "matches",
                            "false",
                            "full",
                            "precise",
                            "coveredM",
                            "unsupportedM",
                            "newOvers",
                            "worsenedOvers",
                            "lostMatches",
                            "moves",
                        ),
                        x.tolist(),
                        strict=True,
                    )
                ),
            )
        )
    best = max(ranked, key=lambda x: x["score"])
    old.corpus.save(
        wing.OUT / "selection.json",
        dict(
            training=sha(wing.OUT / "training.json"),
            localSelection=sha(d.OUT / "selection.json"),
            developmentPhotos=sha(d.WORK / "dev-baseline.jsonl"),
            developmentObservations=sha(d.WORK / "dev-wing-features.jsonl"),
            program=sha(Path(__file__)),
            roofs=len(roofs),
            rule=best["rule"],
            chosen=best,
            alternatives=ranked,
        ),
    )
    print("Selected", best, flush=True)


if __name__ == "__main__":
    main()
