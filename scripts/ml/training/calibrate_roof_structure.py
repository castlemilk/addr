"""Choose draw and peak thresholds on separate development tiles, then freeze the model."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from .. import roof_automatic_structure as model
from ..scene_training import atomic_json
from . import train_roof_structure as fit
from .evaluate_roof_crests import point_distances

panel, ev = fit.panel, fit.ev
OUT = panel.OUT
BASE = dict(
    acceptMove=1.01,
    acceptAdd=1.01,
    move=1.01,
    split=1.01,
    margin=0.05,
    newPeak=0.48,
    keepPeak=0.22,
    placementBlend=0.0,
    bridge=1.01,
    opticalGain=1.01,
    opticalPenalty=0.0,
)


def run(job):
    prior = fit.data.baseline.first.cal
    with np.load(fit.sample_path("validation", job), allow_pickle=False) as f:
        recs = json.loads(f["meta"].tobytes())
        vx = np.array(f["x"])
        ax = np.array(f["ax"])
    v, a = (
        fit.probabilities(x, np.load(fit.WEIGHTS[k], allow_pickle=False)) if len(x) else np.empty(0)
        for x, k in ((vx, "valley"), (ax, "apex"))
    )
    nz = not job[1].endswith("bern")
    judges = {uid: judge for uid, _, _, _, _, judge in fit.cases.fit.old.cases(job)} if nz else {}

    def valley_grid():
        # Separate the parent review scorer from the new within-valley position model.
        yield BASE
        # A correction already accepted by the paired image verifier shares an existing
        # line ID. Calibrate the novel branch budget separately and allow one per roof.
        for add in (0.50, 0.68, 0.82, 0.95):
            yield {**BASE, "acceptMove": 0.0, "acceptAdd": add}
        for blend, margin, minimum in product((0.0, 0.48, 0.78), (0.045, 0.11, 0.19), (0.26, 0.46)):
            yield {
                **BASE,
                "move": minimum,
                "margin": margin,
                "split": minimum + 0.05,
                "placementBlend": blend,
            }
        for threshold in (0.28, 0.48, 0.68, 0.82):
            yield {**BASE, "bridge": threshold}

        for gain, penalty in product((0.10, 0.22, 0.40, 0.65), (0.0, 0.25, 0.40)):
            yield {**BASE, "opticalGain": gain, "opticalPenalty": penalty}

    policies = list(valley_grid())
    peaks = [
        {**BASE, "newPeak": new, "keepPeak": old}
        for new, old in product((0.22, 0.32, 0.42, 0.52, 0.65), (0.08, 0.18, 0.30, 0.42))
    ]
    totals = {}
    summits = {}
    ix = axpos = 0
    placement = np.load(fit.WEIGHTS["placement"], allow_pickle=False)
    for r in recs:
        layer = r["layers"]["automatic"]
        g = r["g"]
        groups = []
        scores = []
        relative = []
        for gg in r["groups"]:
            n = gg["n"]
            groups.append(ev.Group(gg["parent"], np.array(gg["pts"]), gg["kinds"], vx[ix : ix + n]))
            scores.append(v[ix : ix + n])
            rel = fit.probabilities(ev.relative_features(vx[ix : ix + n], vx[ix]), placement)
            rel[0] = 0.50
            relative.append(
                v[ix : ix + n] if gg["parent"].get("source") == "candidateValleyBridge" else rel
            )
            ix += n
        judge = prior.memoized_labels(judges.get(r["id"]))
        measurements = {}

        def score(lines, measurements=measurements, r=r, g=g, judge=judge):
            key = tuple(
                (row["id"], *np.asarray(row["points"]).flat)
                for row in lines
                if row["kind"] == "valley"
            )
            if key not in measurements:
                measurements[key] = prior.measure(r["refs"], lines, g, judge)
            return measurements[key]

        for j, policy in enumerate(policies):
            blend = policy["placementBlend"]
            prob = [(1 - blend) * x + blend * y for x, y in zip(scores, relative, strict=True)]
            ln, _ = model.correct_valleys(r["layers"], groups, prob, g, policy)
            totals[j] = totals.get(j, 0) + score(ln)
        n = len(r["points"])
        if r["apex"] is not None:
            ref = np.array(r["apex"]) * g
            old_d = point_distances(ref, np.asarray([p["point"] for p in layer["apexes"]]) * g)
            summits[-1] = summits.get(-1, 0) + np.array(
                [len(ref) - len(old_d), len(layer["apexes"]) - len(old_d), len(old_d), sum(old_d)]
            )
            for j, pol in enumerate(peaks):
                result = model.select_apexes(
                    layer,
                    np.array(r["points"]),
                    ax[axpos : axpos + n],
                    a[axpos : axpos + n],
                    g,
                    pol,
                )
                coordinates = np.asarray([row["point"] for row in result]) * g
                match = point_distances(ref, coordinates)
                measure = np.array(
                    [len(ref) - len(match), len(coordinates) - len(match), len(match), sum(match)]
                )
                summits[j] = summits.get(j, 0) + measure
        axpos += n
    return (
        policies,
        peaks,
        {j: v.tolist() for j, v in totals.items()},
        {j: v.tolist() for j, v in summits.items()},
    )


def calibrate():
    fitcard = fit.data.baseline.read(fit.FIT)
    if fitcard["parent"] != fit.cases.digest(model.parent.REGISTRATION) or fitcard[
        "extractor"
    ] != fit.cases.digest(ev.__file__):
        raise ValueError("A different parent or photo extractor was fitted")
    totals = {}
    points = {}
    with ProcessPoolExecutor(10) as ex:
        for batch in ex.map(run, sorted(fit.cases.fit.old.jobs("validation"))):
            policies, peaks, tm, pm = batch
            for dest, part in ((totals, tm), (points, pm)):
                for i, val in part.items():
                    dest[i] = dest.get(i, 0) + np.array(val)

    # Weight missed valleys twice a confirmed extra for the automatic recovery trial.
    # A metre of newly covered reference breaks ties; unknown laser cases remain separate.
    def loss(i):
        marked, miss, fp, cov, unk, other, dup, total = totals[i]
        return 2 * miss + fp + 0.06 * unk + 0.25 * dup - 0.12 * cov

    # The requested mode prioritises recovering verified review branches. Among
    # equally complete policies, prefer fewer false lines and greater coverage.
    review = min(
        range(1, 5), key=lambda i: (totals[i][1], totals[i][2], -totals[i][3], totals[i][4])
    )
    align = min([0, *range(5, len(policies) - 16)], key=loss)
    bridge = min([0, *range(len(policies) - 16, len(policies) - 12)], key=loss)
    # Resolve ties in favour of a corroborated image correction when the registered
    # validation marks and false-line counts are at least as good as the parent.
    allowed = [
        i
        for i in range(len(policies) - 12, len(policies))
        if totals[i][1] <= totals[0][1] and totals[i][2] <= totals[0][2]
    ]
    optics = min(allowed or [0], key=loss)
    # Retain validation recall on surveyed peaks while reducing extras and position error.
    eligible = [i for i in range(len(peaks)) if points[i][0] <= points[-1][0]]
    apex = min(
        eligible or range(len(peaks)),
        key=lambda i: 1.6 * points[i][0] + points[i][1] + 0.18 * points[i][3],
    )
    policy = {
        **policies[align],
        **{k: policies[review][k] for k in ("acceptAdd", "acceptMove")},
        "bridge": policies[bridge]["bridge"],
        **{k: policies[optics][k] for k in ("opticalGain", "opticalPenalty")},
        **{k: peaks[apex][k] for k in ("keepPeak", "newPeak")},
    }
    atomic_json(
        OUT / "calibration.json",
        dict(
            policy=policy,
            roofs=len(fitcard["roster"]["validation"]),
            automatic={
                str(i): dict(policy=p, metrics=totals[i].tolist()) for i, p in enumerate(policies)
            },
            baselineApex=points[-1].tolist(),
            apex={
                str(i): dict(new=p["newPeak"], keep=p["keepPeak"], metrics=points[i].tolist())
                for i, p in enumerate(peaks)
            },
        ),
    )
    for k, path in model.WEIGHTS.items():
        src = fit.WEIGHTS[k]
        if fitcard["counts"][k]["weights"] != fit.cases.digest(src):
            raise ValueError("Fitted weights changed")
        if path.is_file() and fit.cases.digest(path) != fit.cases.digest(src):
            raise ValueError("Weights already registered")
        if not path.exists():
            path.write_bytes(src.read_bytes())
    card = dict(
        version=model.VERSION,
        policy=policy,
        code=model.digest(model.__file__),
        extractor=model.digest(ev.__file__),
        parent=model.digest(model.parent.REGISTRATION),
        training=model.digest(fit.FIT),
        calibration=model.digest(OUT / "calibration.json"),
        **{k: model.digest(v) for k, v in model.WEIGHTS.items()},
    )
    if model.REGISTRATION.exists() and fit.data.baseline.read(model.REGISTRATION) != card:
        raise ValueError("Version already registered")
    atomic_json(model.REGISTRATION, card)
    print(
        "Frozen",
        policy,
        "valley comparisons",
        totals[0],
        totals[review],
        totals[align],
        "apex",
        points[apex],
        flush=True,
    )


if __name__ == "__main__":
    calibrate()
