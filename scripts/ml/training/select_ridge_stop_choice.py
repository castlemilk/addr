"""Select finite stops on development roofs with penalties for crossing a measured endpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from . import learn_ridge_stop_choice as fit
from .valley_span_metrics import measure

m, d, old = fit.model, fit.data, fit.old
OFF = dict(stop=2.0, risk=0.0, axis=1.0, path=1.0, gain=2.0)


def extract(job):
    split, row, b, marks = job
    cv2.setNumThreads(1)
    im, shell, g = old.fit.field.photo_roof(d.roofs.ROLE, row)
    frame = m.parent.Frame(im, shell, g)
    samples = []
    rng = np.random.default_rng(old.trials.seed("ordered-stop/" + split + "/" + row["id"]))
    for lines, slot, group, truth, side, mode in fit.example_paths(frame, b, marks, rng):
        z = m.evidence(frame, lines, slot, side, group)
        if z is None:
            continue
        s = m.scores(z)
        t = None if truth is None else truth[int((truth @ z.outward).argmax())].tolist()
        samples.append(
            dict(
                slot=slot,
                end=side,
                mode=mode,
                truth=t,
                points=z.points.tolist(),
                kinds=z.kinds.tolist(),
                station=z.station.tolist(),
                edge=z.eave.tolist(),
                family=z.family.tolist(),
                direction=z.outward.tolist(),
                predictions={k: v.tolist() for k, v in s.items()},
            )
        )
    return dict(id=row["id"], g=g, samples=samples)


def cache():
    jobs = fit.training_jobs("dev")
    with ProcessPoolExecutor(6) as workers:
        obs = list(workers.map(extract, jobs, chunksize=2))
    old.corpus.jsonl(d.WORK / "dev-choices.jsonl", obs)
    old.corpus.save(
        d.WORK / "dev-seal.json",
        dict(
            model=m.parent.whole.sha(d.OUT / "training.json"),
            cases=m.parent.whole.sha(d.WORK / "dev-choices.jsonl"),
            baseline=m.parent.whole.sha(d.WORK / "dev-baseline.jsonl"),
        ),
    )
    print(
        "Development", len(jobs), sum(len(r["samples"]) for r in obs), "endpoint trials", flush=True
    )


def unpack(r):
    p = np.array(r["points"])
    t = np.array(r["station"])
    empty = np.empty((0, 0))
    z = m.Choices(
        p,
        np.array(r["kinds"]),
        t,
        empty,
        empty,
        empty,
        t - t[0],
        np.array(r["edge"]),
        np.array(r["family"]),
        np.array(r["direction"]),
    )
    return z, {k: np.asarray(v) for k, v in r["predictions"].items()}


def profiles():
    return [
        dict(stop=s, risk=r, axis=a, path=p, gain=v)
        for s, r, (a, p), v in product(
            (0.18, 0.33, 0.50, 0.65, 0.80),
            (0.12, 0.25, 0.40, 0.55),
            ((0.22, 0.20), (0.45, 0.34), (0.63, 0.46)),
            (0.035, 0.14),
        )
    ] + [OFF]


def statistics(z, target):
    a = z.advance
    if target is None:
        x = np.zeros((len(a), 9))
        x[:, 5] = a
        x[:, 8] = a > 0
        return x
    diff = z.points - np.array(target)
    err = np.linalg.norm(diff, axis=1)
    good = err <= 0.50
    signed = diff @ z.outward
    past = signed > 0.50
    change = np.maximum(0, signed) - max(0, signed[0])
    # Positive length has to lie between the previous end and the independently
    # surveyed stop. Any distance beyond that station is measured separately.
    covered = np.minimum(a, max(0, -signed[0]))
    return np.stack(
        [
            good & ~good[0],
            ~good & good[0],
            past & ~past[0],
            (change > 0.25) & past,
            np.maximum(0, change),
            np.zeros(len(a)),
            covered,
            err[0] - err,
            a > 0,
        ],
        axis=1,
    )


def shortlist(roofs, profiles_):
    out = np.zeros((3, len(profiles_), 2, 9))
    raw = tuple(
        np.array([r[k] for r in profiles_])[:, None]
        for k in ("stop", "risk", "axis", "path", "gain")
    )
    for row in roofs:
        for r in row["samples"]:
            z, s = unpack(r)
            families, value = m.alternatives(z, s)
            v = value - value[0]
            stat = statistics(z, r["truth"])
            valid = (
                (s["rank"] >= raw[0])
                & (s["risk"] <= raw[1])
                & (s["axis"] >= raw[2])
                & (s["path"] >= raw[3])
                & (v >= raw[4])
                & (z.advance > 0.18)
            )
            for i in np.unique(families[1:]):
                ok = valid & (families == i)
                j = np.where(ok.any(1), np.argmax(np.where(ok, value, -np.inf), axis=1), 0)
                out[i, :, int(r["mode"] != "native")] += stat[j]
    best = []
    for arms in out:
        pool = []
        for idx, (native, controls) in enumerate(arms):

            def utility(x):
                won, lost, over, worse, past, false, covered, improvement, _ = x
                return (
                    4.2 * won
                    - 6.5 * lost
                    - 7 * over
                    - 2 * worse
                    - 1.5 * past
                    - 0.75 * false
                    + 0.50 * covered
                    + 0.18 * improvement
                )

            score = utility(native) + 0.48 * utility(controls)
            # These tests concern real original drawings and real stops on
            # development-only modeled truncations. Include abstention in every grid.
            if native[2] > 0 or controls[2] > max(1.0, 0.055 * controls[0]):
                score -= 10000
            pool.append(
                dict(
                    index=idx,
                    rule=profiles_[idx],
                    utility=float(score),
                    natural=native.tolist(),
                    controls=controls.tolist(),
                )
            )
        ranked = sorted(pool, key=lambda r: -r["utility"])
        uniq = []
        seen = set()
        for r in ranked:
            signature = tuple(np.round(np.r_[r["natural"], r["controls"]], 3))
            if signature not in seen:
                uniq.append(r)
                seen.add(signature)
            if len(uniq) >= 4:
                break
        if not any(r["rule"] == OFF for r in uniq):
            uniq.append(pool[-1])
        best.append(uniq)
    return best


def actual(marks, lines, g):
    v = measure(
        [(m.parent.geom.base.path(ref) * g).tolist() for ref in marks],
        [(m.parent.geom.base.path(line) * g).tolist() for line in lines if line["kind"] == "ridge"],
    )
    _, ends = d.prior.previous.test.ridge_matches(lines, marks, g)
    return np.r_[
        len(v["matches"]),
        v["drawn"] - len(v["matches"]),
        len(v["whole"]),
        len(v["precise"]),
        v["coveredM"],
        v["unsupportedM"],
    ], ends


def assess(job):
    obs, baseline, marks, policies = job
    g = obs["g"]
    lines = baseline["lines"]
    nat = [(r["slot"], r["end"], *unpack(r)) for r in obs["samples"] if r["mode"] == "native"]
    initial, a = actual(marks, lines, g)
    measured = {}
    out = np.zeros((len(policies), 9))
    for i, rules in enumerate(policies):
        pred, logs = m.render(lines, g, nat, rules)
        if not logs:
            continue
        key = tuple(sorted((q["inputToParentSlot"], q["end"], *q["tip"]) for q in logs))
        if key not in measured:
            score, b = actual(marks, pred, g)
            common = a.keys() & b.keys()
            new = sum(int(((a[k] <= 0.5) & (b[k] > 0.5)).sum()) for k in common)
            worse = sum(int(((b[k] > 0.5) & (b[k] > a[k] + 0.25)).sum()) for k in common)
            lost = len(a.keys() - b.keys())
            measured[key] = np.r_[score - initial, new, worse, lost]
        out[i] = measured[key]
    return out


def select():
    seal = old.read(d.WORK / "dev-seal.json")
    if seal["model"] != m.parent.whole.sha(d.OUT / "training.json") or seal[
        "cases"
    ] != m.parent.whole.sha(d.WORK / "dev-choices.jsonl"):
        raise ValueError("Development features changed")
    roofs = list(old.corpus.records(d.WORK / "dev-choices.jsonl"))
    short = shortlist(roofs, profiles())
    choices = list(product(*short))
    policies = [[r["rule"] for r in p] for p in choices]
    jobs_by_id = {r["id"]: (b, marks) for _, r, b, marks in fit.training_jobs("dev")}
    with ProcessPoolExecutor(6) as workers:
        measured = np.stack(
            list(
                workers.map(
                    assess, [(r, *jobs_by_id[r["id"]], policies) for r in roofs], chunksize=2
                )
            )
        ).sum(0)
    ranked = []
    for group, p, x in zip(choices, policies, measured, strict=True):
        hit, fp, full, exact, covered, extra, new_over, worse, lost = x
        diagnostics = sum(r["utility"] for r in group)
        score = (
            5 * hit
            - 4 * fp
            + 1.5 * full
            + 2 * exact
            + 0.9 * covered
            - 1.05 * extra
            - 7 * new_over
            - 3 * worse
            - 5 * lost
            + 0.18 * diagnostics
        )
        if (
            hit < 0
            or fp > 0
            or new_over > 0
            or worse > 0
            or covered < -0.05
            or extra > max(0.5, 0.78 * covered)
        ):
            score -= 100000
        ranked.append(
            dict(
                rule=p,
                score=float(score),
                nativeDelta=dict(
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
                        ),
                        x.tolist(),
                        strict=True,
                    )
                ),
            )
        )
    best = max(ranked, key=lambda r: r["score"])
    old.corpus.save(
        d.OUT / "selection.json",
        dict(
            training=seal["model"],
            program=m.parent.whole.sha(Path(__file__)),
            rule=best["rule"],
            chosen=best,
            shortlist=short,
            alternatives=ranked,
            devRegistration=seal,
            roofs=len(roofs),
        ),
    )
    print("Selected", best, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=("cache", "select"))
    {"cache": cache, "select": select}[a.parse_args().stage]()
