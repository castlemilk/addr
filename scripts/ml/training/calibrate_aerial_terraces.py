"""Choose a photographic cut using complete buildings on four independent calibration tiles."""

import numpy as np

from .. import roof_aerial_terraces as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .aerial_terrace_trial import WORK
from .fit_aerial_terraces import cached
from .small_eave_returns import read, write


def records():
    with np.load(WORK / "weights.npz") as w:
        weights = dict(w)
    with np.load(WORK / "closure-weights.npz") as w:
        weights.update(dict(w))
    rows = []
    for r in cached("validation"):
        path = WORK / "calibration-baseline" / (r["id"] + ".json")
        ref = r["ref"].tolist()
        if not path.is_file() and (
            ref or not (WORK / "calibration-timeouts" / path.name).is_file()
        ):
            raise ValueError("Calibration baseline missing without a surveyed zero-step timeout")
        # With no surveyed steps, allowing every candidate past the legacy overlap veto
        # gives a conservative false-line count if a legacy fold drawing is unavailable.
        base = read(path) if path.is_file() else dict(steps=[], folds=[])
        steps = base["steps"]
        opts, anchor = (
            model.signals(r["x"], r["s"], weights)
            if len(r["s"])
            else (np.empty((0, 5)), np.empty(0, bool))
        )
        corroborated = model.supported_closures(r["p"], r["s"], r["x"], anchor, 1)
        rows.append(
            dict(
                id=r["id"],
                p=r["p"],
                s=r["s"],
                opts=opts,
                anchor=anchor,
                group=anchor.astype(int) + corroborated.astype(int),
                ref=ref,
                steps=steps,
                existing=steps + base["folds"],
                old=len(line_match_pairs(ref, steps)),
                family=str(r["family"]),
                route=base.get("family"),
                tile=str(r["tile"]),
                conservative=not path.is_file(),
            )
        )
    return rows


def sweep(rows, tag):
    thresholds = np.round(np.arange(0.45, 0.991, 0.025), 3)
    totals = {}
    for r in rows:
        evaluated = {}
        for mode in range(r["opts"].shape[1]):
            ss = r["opts"][:, mode]
            previous = {}
            for cut in thresholds:
                key = (mode, cut)
                agg = totals.setdefault(
                    key, dict(tp=0, fp=0, simple=0, pitched=0, roofs=0, regions=set())
                )
                eligible = (r["anchor"] == tag) & (ss >= cut)
                if not eligible.any():
                    continue
                mask = eligible.tobytes()
                if mask not in previous:
                    previous[mask] = model.select(r["p"], r["s"], ss, eligible, r["existing"], 1)
                keep = previous[mask]
                if not keep:
                    continue
                key_marks = tuple(sorted(keep))
                if key_marks not in evaluated:
                    evaluated[key_marks] = (
                        len(line_match_pairs(r["ref"], r["steps"] + r["p"][keep].tolist()))
                        - r["old"]
                    )
                hit = evaluated[key_marks]
                fp = len(keep) - hit
                agg["tp"] += hit
                agg["fp"] += fp
                agg["simple"] += fp if not r["ref"] else 0
                agg["pitched"] += fp if r["family"] == "pitched" else 0
                agg["roofs"] += hit > 0
                if hit:
                    agg["regions"].add(r["tile"])
    results = [
        dict(mode=m, cut=float(c), **{**q, "regions": sorted(q["regions"])})
        for (m, c), q in totals.items()
    ]

    # Pay twice for an incorrect addition and a further three for subdividing an
    # unstepped roof. Abstaining has value zero. A single region cannot release a rule.
    def benefit(q):
        return q["tp"] - 2 * q["fp"] - 3 * q["simple"]

    good = [q for q in results if len(q["regions"]) >= 2 and benefit(q) > 0]
    winner = (
        max(good, key=lambda q: (benefit(q), -q["simple"], -q["fp"], q["cut"], -q["mode"]))
        if good
        else dict(mode=0, cut=1.01)
    )
    return winner, results


def main():
    rows = records()
    rules = {}
    details = {}
    square = read(WORK / "single-validation.json")
    candidates = []
    for cut in np.round(np.arange(0.60, 1.0, 0.01), 2):
        accepted = [r for r in square["rows"] if r["score"] >= cut]
        if (
            len(accepted) >= 8
            and len({r["tile"] for r in accepted}) >= 3
            and not any(r["hasEdges"] for r in accepted)
        ):
            candidates.append((len(accepted), cut, accepted))
    count, cut, accepted = (
        max(candidates, key=lambda q: (q[0], q[1])) if candidates else (0, 1.01, [])
    )
    rules["singleSurface"] = {"cut": float(cut), "roofs": count}
    print("single", rules["singleSurface"], flush=True)
    simple = {q["id"] for q in accepted}
    rows = [r for r in rows if r["id"] not in simple]
    with np.load(WORK / "bay-weights.npz") as w:
        weights = dict(w)
    bay_rows = []
    for r in rows:
        r["hasStep"] = bool(r["steps"])
        with np.load(WORK / "bays/validation" / (r["id"] + ".npz")) as a:
            p, x = a["p"], a["x"]
            opts = model.bay_signals(x, weights) if len(p) else np.empty((0, 4))
            bay_rows.append(
                {
                    **r,
                    "p": p,
                    "x": x,
                    "opts": opts,
                    "s": np.full(len(p), 3),
                    "anchor": np.ones(len(p), bool),
                }
            )
    rules["fourthSide"], details["fourthSide"] = sweep(bay_rows, True)
    print("fourthSide", rules["fourthSide"], flush=True)
    for r, b in zip(rows, bay_rows, strict=True):
        keep, _ = model.approved_bays(b["p"], b["x"], weights, rules, r["existing"], 1)
        additions = b["p"][keep].tolist()
        r["steps"] = r["steps"] + additions
        r["existing"] = r["existing"] + additions
        r["old"] = len(line_match_pairs(r["ref"], r["steps"]))
    for name, number, group in (
        ("levelTerrace", 2, [r for r in rows if r["hasStep"] and r["route"] == "low-slope"]),
        (
            "corroboratedExisting",
            2,
            [r for r in rows if r["hasStep"] and r["route"] != "low-slope"],
        ),
        ("corroboratedFirst", 2, [r for r in rows if not r["hasStep"]]),
        ("established", 1, [r for r in rows if r["hasStep"]]),
        ("anchored", 1, [r for r in rows if not r["hasStep"]]),
        ("interior", 0, rows),
    ):
        study = [
            {**r, "anchor": r["group"] == number, "opts": r["opts"][:, : 5 if number == 2 else 4]}
            for r in group
        ]
        rules[name], details[name] = sweep(study, True)
        print(name, rules[name], flush=True)
    from .small_eave_returns import digest

    with (
        np.load(WORK / "weights.npz") as a,
        np.load(WORK / "single-weights.npz") as b,
        np.load(WORK / "closure-weights.npz") as c,
    ):
        np.savez_compressed(WORK / "candidate.npz", **dict(a), **dict(b), **dict(c), **weights)
    card = dict(
        version=model.VERSION,
        weightsSha256=digest(WORK / "candidate.npz"),
        baseline="local-terrace-steps-v2",
        policy=rules,
        calibrationRoofs=len(rows) + len(simple),
        input="RGB aerial photographs registered to a supplied eave outline",
        trainingSha256=digest(WORK / "fit.json"),
    )
    write(
        WORK / "calibration.json",
        dict(
            policy=rules,
            sweep=details,
            conservativeControls=[r["id"] for r in rows if r["conservative"]],
        ),
    )
    write(WORK / "candidate.json", card)


def calibrate_parapets():
    # Replay frozen candidate decisions to evaluate finite wall widths on all calibration roofs.
    from .fit_aerial_terraces import cached

    card = read(WORK / "candidate.json")
    with np.load(WORK / "candidate.npz", allow_pickle=False) as archive:
        weights = dict(archive)
    policy = card["policy"]
    simple = {
        r["id"]
        for r in read(WORK / "single-validation.json")["rows"]
        if r["score"] >= policy["singleSurface"]["cut"]
    }
    widths = (0.0, 0.65, 0.80, 1.0, 1.2)
    totals = {band: dict(misses=0, false=0, removed=0, lost=0) for band in widths}
    for r in cached("validation"):
        if r["id"] in simple:
            continue
        path = WORK / "calibration-baseline" / (r["id"] + ".json")
        base = read(path) if path.exists() else dict(steps=[], folds=[], family="pitched")
        existing = base["steps"] + base["folds"]
        with np.load(WORK / "bays/validation" / (r["id"] + ".npz")) as a:
            p, x = a["p"], a["x"]
            first, _ = model.approved_bays(p, x, weights, policy, existing, 1)
            fourth = p[first].tolist()
        keep, _ = model.approved(
            r["p"],
            r["s"],
            r["x"],
            weights,
            policy,
            existing + fourth,
            1,
            bool(base["steps"]),
            base["family"],
        )
        marks = [dict(points=p) for p in fourth + r["p"][keep].tolist()]
        if not marks:
            continue
        ref = r["ref"].tolist()
        orig = {i for i, j in line_match_pairs(ref, base["steps"] + [m["points"] for m in marks])}
        for w in widths:
            items = model.unique_sides(marks, existing, 1, w) if w else marks
            guesses = base["steps"] + [m["points"] for m in items]
            hits = {i for i, j in line_match_pairs(ref, guesses)}
            totals[w]["false"] += len(guesses) - len(hits)
            totals[w]["misses"] += len(ref) - len(hits)
            totals[w]["lost"] += len(orig - hits)
            totals[w]["removed"] += len(marks) - len(items)
    # Among settings that retain every matched line choose the one with least false
    # lines. At a tie use the two-sided 0.5 m registration tolerance.
    best = min(
        (w for w in widths if not totals[w]["lost"]),
        key=lambda w: (totals[w]["false"], abs(w - 1.0), w),
    )
    card["policy"]["parapetBandM"] = best
    out = read(WORK / "calibration.json")
    out["parapetSweep"] = totals
    write(WORK / "calibration.json", out)
    publish(card)
    print(best, totals, flush=True)


def publish(card):
    import os
    import shutil
    from tempfile import NamedTemporaryFile

    from .small_eave_returns import digest

    if digest(WORK / "candidate.npz") != card["weightsSha256"]:
        raise ValueError("Calibration weights changed")
    weight_path = model.CARD.with_name(f"{model.VERSION}.{card['weightsSha256'][:12]}.npz")
    with (
        NamedTemporaryFile(dir=weight_path.parent, delete=False) as f,
        (WORK / "candidate.npz").open("rb") as source,
    ):
        shutil.copyfileobj(source, f)
    os.chmod(f.name, 0o644)
    os.replace(f.name, weight_path)
    with NamedTemporaryFile(dir=model.CARD.parent, delete=False) as f:
        stage = type(model.CARD)(f.name)
    write(stage, card)
    stage.chmod(0o644)
    os.replace(stage, model.CARD)


if __name__ == "__main__":
    import os
    import sys

    main()
    calibrate_parapets()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
