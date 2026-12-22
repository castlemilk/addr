"""Calibrate the mixed-wing fallback with simulated and real missing crest networks."""

import json

import numpy as np

from ..scene_training import atomic_json
from . import fit_roof_crest_repair as fit
from .prepare_parallel_folds import saved

model = fit.model


def samples(heads):
    groups = {"fit": [], "calibration": []}
    for job, _ in fit.jobs():
        cached = saved(fit.cache(job))
        if cached["signature"] != fit.sig(job):
            raise ValueError("Wrong features for wing calibration")
        for row in cached["rows"]:
            entries = row["options"]
            if not any("combined-fascia" in o["name"] for o in entries):
                continue
            options = [
                (q["name"], q["graph"], np.asarray(q["x"]), np.array(q["t"], int)) for q in entries
            ]
            probability = [
                model.probabilities(q[2], q[3], heads) if "combined-fascia" in q[0] else None
                for q in options
            ]
            base = entries[0]
            # Withhold earlier ridge/hip hypotheses from the independent head
            # exactly as at inference on a roof with no reported crest network.
            for i, (_, _, x, t) in enumerate(options):
                if probability[i] is None or np.size(x) == 0:
                    continue
                mask = x.copy()
                mask[:, [5, 6, 8, 9, 10, 12]] = 0
                mask[np.ix_(t != 3, [60, 61, 63, 64])] = 0
                mask[np.ix_(t == 3, [60, 61])] = 50 * row["g"]
                probability[i] = model.probabilities(mask, t, heads)
            baseline = fit.measurements(base, np.array(base["t"]) == 2)
            groups["calibration" if job[0] == "calibration" else "fit"].append(
                (row, options, probability, baseline)
            )
    return groups


def operating_points(group):
    scores = {}
    for cutoff in (0.22, 0.28, 0.34, 0.40, 0.46, 0.52):
        rows = []
        for r, options, p, b in group:
            chosen = model.fascia.choose(
                options, p, r["g"], dict(cutoff=cutoff, minimumSupport=0), simulate=True
            )
            if chosen is None:
                continue
            merit, i, mask, _ = chosen
            d = fit.measurements(r["options"][i], mask) - b
            extra = d[:, 1] - d[:, 0]
            # Reward actual spans and penalize unsupported branches. A metre
            # always has the same weight regardless of tile image resolution.
            value = (d[:4, 0] - 0.30 * extra[:4]) @ np.array([1, 0.3, 0.8, 0.8]) + d[
                :3, 3
            ] @ np.array([0.085, 0.025, 0.065])
            rows.append((merit, value, d))
        for threshold in (0.35, 0.8, 1.4, 2.2, 3.2):
            applied = [r for r in rows if r[0] >= threshold]
            scores[cutoff, threshold] = dict(
                n=len(applied),
                utility=float(sum(r[1] for r in applied)),
                delta=sum((r[2] for r in applied), np.zeros((5, 5))).tolist(),
            )
    return scores


def missing_crest_policy(heads, parent):
    groups = {"fit": [], "calibration": []}
    for job, _ in fit.jobs():
        for row in saved(fit.cache(job))["rows"]:
            opts = row["options"]
            base = opts[0]
            if base["faces"][1] < 3 or any(k in (0, 1, 3) for k in base["t"]):
                continue
            choices = [
                (q["name"], q["graph"], np.asarray(q["x"]), np.array(q["t"], int)) for q in opts
            ]
            ps = [model.probabilities(x, t, heads) for _, _, x, t in choices]
            groups["calibration" if job[0] == "calibration" else "fit"].append((row, choices, ps))

    def score(t):
        # Emphasise recovery of the missing crest classes. Precision, whole-roof
        # face agreement and any lost valley still contribute to selection.
        f = 3 * t[:, 0] / np.maximum(1, t[:, 1] + 2 * t[:, 2])
        span = t[:, 3] / np.maximum(1, t[:, 4])
        return float((0.72 * f + 0.28 * span) @ [0.35, 0.06, 0.19, 0.34, 0.06])

    records = []
    for strength in (0.0, 0.32, 0.62, 0.9):
        for threshold in (
            [0.11, 0.17, 0.15, 0.14],
            [0.17, 0.24, 0.17, 0.19],
            [0.23, 0.30, 0.20, 0.23],
        ):
            for margin in (0.12, 0.65):
                policy = dict(
                    **{**parent, "wingSupport": strength, "thresholds": threshold, "margin": margin}
                )
                metrics = {}
                for group, roofs in groups.items():
                    acc = np.zeros((5, 5))
                    for r, o, ps in roofs:
                        i, keep = model.release(o, ps, policy, r["g"])
                        acc += fit.measurements(r["options"][i], keep)
                    metrics[group] = acc
                merit = 0.32 * score(metrics["fit"]) + 0.68 * score(metrics["calibration"])
                records.append(
                    (
                        merit,
                        dict(wingSupport=strength, thresholds=threshold, margin=margin),
                        metrics,
                    )
                )
    _, winner, measure = max(records, key=lambda r: r[0])
    return winner, dict(
        roofs={k: len(v) for k, v in groups.items()},
        metrics={k: r.tolist() for k, r in measure.items()},
    )


def main():
    record = json.loads((fit.OUT / "training.json").read_bytes())
    card = json.loads(model.CARD.read_bytes())
    if (
        card["sha256"]["weights"] != model.DIGEST(model.WEIGHTS)
        or set(record["trainingIds"]) != fit.ids()[0]
    ):
        raise ValueError("Unexpected head weights or training roster")
    with np.load(model.WEIGHTS, allow_pickle=False) as f:
        heads = [
            {n.split("_", 1)[1]: f[n] for n in f if n.startswith(k + "_")} for k in model.KINDS
        ]
    groups = samples(heads)
    train = operating_points(groups["fit"])
    val = operating_points(groups["calibration"])
    viable = [
        k
        for k in train
        if train[k]["utility"] > 0 and val[k]["utility"] > 0 and train[k]["n"] and val[k]["n"]
    ]
    if viable:
        # Retain train-positive settings and give both geographically separate
        # cohorts equal per-roof weight when selecting the operating point.
        cutoff, margin = max(
            viable,
            key=lambda k: (
                train[k]["utility"] / len(groups["fit"])
                + val[k]["utility"] / len(groups["calibration"])
            ),
        )
        card["policy"]["photographedReturns"] = dict(cutoff=cutoff, minimumSupport=margin)
    else:
        card["policy"].pop("photographedReturns", None)
    key = (cutoff, margin) if viable else None
    record["photographedReturns"] = dict(
        policy=card["policy"].get("photographedReturns"),
        trainingRoofsWithMixedWings=len(groups["fit"]),
        calibrationRoofsWithMixedWings=len(groups["calibration"]),
        actualCrestlessCalibration=sum(
            not opts[0][1]["apexes"]
            and not any(q["kind"] in ("ridge", "hip") for q in opts[0][1]["lines"])
            for _, opts, _, _ in groups["calibration"]
        ),
        simulatedTraining=train.get(key),
        simulatedCalibration=val.get(key),
        fitter=model.DIGEST(__file__),
    )
    card["policy"]["crestlessPolicy"], record["missingCrestCalibration"] = missing_crest_policy(
        heads, card["policy"]
    )
    card["sha256"] = model.identity()
    atomic_json(model.CARD, card)
    atomic_json(fit.OUT / "training.json", record)
    print(json.dumps(record["photographedReturns"]), flush=True)


if __name__ == "__main__":
    main()
