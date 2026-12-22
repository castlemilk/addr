"""Compare independent branch sources on calibration and freeze ordinary and wider settings."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import missing_valley_policy as policy
from .. import valley_return_detector as returns
from ..scene_training import atomic_json
from . import fit_missing_valley_evidence as verifier
from .prepare_parallel_folds import compressed, saved

release = verifier.release
fit = verifier.fit
roster = fit.roster
OUT = roster.OUT


def path(area, t):
    return roster.WORK / "return-predictions" / (area + "-" + t + ".json.gz")


def build(job):
    area, t = job
    refs = fit.data.base(*job)
    rows = []
    for uid, im, roof, g in fit.data.frames(*job):
        b = refs[uid]
        if roster.old.run.batch.fingerprint(im, roof, g) != b["input"]:
            raise ValueError("Return input registration changed")
        opts = returns.propose(im, roof, g, b["base"])
        rows.append(dict(id=uid, input=b["input"], options=opts))
    compressed(
        path(*job),
        dict(
            checkpoint=release.edge.digest(returns.WEIGHTS),
            code=release.edge.digest(returns.__file__),
            rows=rows,
        ),
    )
    print("Eave returns", job, len(rows), sum(len(q["options"]) for q in rows), flush=True)


def predictions(job, evaluate=False):
    records = verifier.predictions(job, evaluate)
    extra = saved(path(*job))
    if (extra["checkpoint"], extra["code"]) != (
        release.edge.digest(returns.WEIGHTS),
        release.edge.digest(returns.__file__),
    ):
        raise ValueError("Eave-prediction checkpoint changed")
    out = {}
    for b in extra["rows"]:
        q, d, v = records[b["id"]]
        new = b["options"]
        if b["input"] != q["input"]:
            raise ValueError("Return coordinates use another frame")
        opts = q["options"] + new
        x = np.array([o["returnScore"] for o in new])
        out[b["id"]] = (
            {**q, "options": opts},
            np.r_[d, np.full(len(new), np.nan)],
            np.r_[v, np.zeros(len(new))],
            np.r_[np.zeros(len(v)), x],
        )
    return out


def choose(trials, wide):
    # Do not publish a source on the strength of one fortunate mark.
    accepted = [q for q in trials if q["hits"] >= 2 and q["losses"] == 0]
    if not accepted:
        return None
    if wide:
        peak = max(q["hits"] for q in accepted)
        eligible = [q for q in accepted if q["hits"] >= max(2, 0.38 * peak)]
        price = next(
            k for k in (1, 2, 3, 5, 8, 1000) if any(q["false"] <= k * q["hits"] for q in eligible)
        )
        if price > 8:
            return None
        eligible = [q for q in eligible if q["false"] <= price * q["hits"]]
        return max(
            eligible,
            key=lambda q: (
                1.8 * q["hits"] + 0.65 * q["full"] + 0.06 * q["length"] - 0.28 * q["false"],
                q["threshold"],
            ),
        )
    eligible = [
        q
        for q in accepted
        if q["false"] <= 2.5 * q["hits"]
        and (q["tilesHit"] >= 2 or q["hits"] >= 3 or q["false"] == 0)
    ]
    if not eligible:
        return None
    price = next(
        k for k in (0.5, 1, 1.5, 2, 2.5) if any(q["false"] <= k * q["hits"] for q in eligible)
    )
    return max(
        (q for q in eligible if q["false"] <= price * q["hits"]),
        key=lambda q: (
            1.8 * q["hits"] + q["full"] + 0.06 * q["length"] - 0.8 * q["false"],
            q["threshold"],
        ),
    )


def calibrate():
    rows = []
    block = []
    for job in fit.data.jobs("calibration"):
        pred = predictions(job)
        for r in saved(fit.paths(*job)[0])["rows"]:
            q, d, p, e = pred[r["id"]]
            ops = q["options"]
            rows.append({**r, "options": ops})
            block.append((d, p, e, policy.corroboration(ops, r["g"]), policy.parts(ops)))
    base = [fit.measure(r["truth"], r["base"]) for r in rows]
    result_by_choice = {}

    def quality(i, take):
        if not take:
            return np.zeros(7)
        key = (i, tuple(sorted(take)))
        if key not in result_by_choice:
            r = rows[i]
            m = (np.array([r["options"][j]["points"] for j in take]) * r["g"]).tolist()
            result_by_choice[key] = fit.geometry.metric.delta(
                base[i], fit.measure(r["truth"], r["base"] + m)
            )
        return result_by_choice[key]

    trials = {}
    policies = {"automatic": {}, "wider": {}}
    for family in policy.NAMES:
        tt = []
        for power in (1.0,) if family == "return" else (0.0, 0.45, 0.75, 1.0):
            for required in (1, 2, 3):
                candidates = []
                for r, (d, p, e, v, groups) in zip(rows, block, strict=True):
                    ids = np.flatnonzero((groups == family) & (v >= required))
                    s = e[ids] if family == "return" else release.mix(d[ids], p[ids], power)
                    candidates.append((ids, [r["options"][j] for j in ids], s))
                for th in np.r_[0.025, 0.05, 0.075, np.arange(0.10, 0.951, 0.025)]:
                    tile = {}
                    for i, (r, (ids, opts, s)) in enumerate(zip(rows, candidates, strict=True)):
                        local = release.raw.select(opts, s, r["g"], th)
                        if local:
                            tile.setdefault(r["tile"], np.zeros(7))
                            tile[r["tile"]] += quality(i, tuple(ids[local]))
                    hits, fp, full, ends, length, extra, lost = sum(tile.values(), np.zeros(7))
                    tt.append(
                        dict(
                            power=power,
                            threshold=round(float(th), 5),
                            witnesses=required,
                            hits=int(hits),
                            false=int(fp),
                            full=int(full),
                            length=round(float(length), 4),
                            losses=int(lost),
                            tilesHit=int(sum(v[0] > 0 for v in tile.values())),
                        )
                    )
        trials[family] = tt
        for mode in policies:
            best = choose(tt, mode == "wider")
            policies[mode][family] = (
                {k: best[k] for k in ("threshold", "power", "witnesses")} if best else None
            )
            print(mode, family, best, flush=True)
    totals = {}
    for key, rules in policies.items():
        vals = []
        for i, (r, (d, p, e, v, _)) in enumerate(zip(rows, block, strict=True)):
            s = policy.score(r["options"], d, p, e, v, rules)
            vals.append(quality(i, tuple(release.raw.select(r["options"], s, r["g"], 0.5))))
        hits, fp, whole, ends, length, extra, lost = sum(vals, np.zeros(7))
        totals[key] = dict(
            hits=int(hits),
            false=int(fp),
            full=int(whole),
            bothEnds=int(ends),
            length=round(float(length), 4),
            lost=int(lost),
        )
    card = dict(
        version=release.VERSION,
        code=raw_digest(release.__file__),
        evidenceCode=raw_digest(release.evidence.__file__),
        detectorCard=raw_digest(release.raw.CARD),
        weights=raw_digest(release.WEIGHTS),
        policyCode=raw_digest(policy.__file__),
        returnCode=raw_digest(returns.__file__),
        returns=raw_digest(returns.WEIGHTS),
        limit=6,
        threshold=0.5,
        rules=policies,
    )
    atomic_json(release.CARD, card)
    atomic_json(
        OUT / "final-calibration.json",
        dict(
            roofs=len(rows),
            selected=totals["automatic"],
            wider=totals["wider"],
            rules=policies,
            allTrials=trials,
            weights=raw_digest(release.CARD),
            returnFit=raw_digest(OUT / "return-fit.json"),
            evidenceFit=raw_digest(OUT / "evidence-fit.json"),
            rawCalibration=raw_digest(OUT / "calibration.json"),
        ),
    )
    print("CALIBRATED", totals, flush=True)


raw_digest = release.edge.digest

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "calibrate"))
    p.add_argument("--areas", nargs="+", default=["calibration", *verifier.EVAL])
    a = p.parse_args()
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("Model already frozen")
    if a.stage == "calibrate":
        calibrate()
    else:
        with ProcessPoolExecutor(6, initializer=roster.old.run.train.dev.init) as pool:
            list(pool.map(build, [j for area in a.areas for j in fit.data.jobs(area)]))
