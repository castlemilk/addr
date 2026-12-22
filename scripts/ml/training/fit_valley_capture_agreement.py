"""Calibrate a second-capture decision on disjoint roofs with a known, possibly partial crease."""

from itertools import product

import numpy as np

from .. import valley_colour_spans as model
from .small_eave_returns import read, write
from .train_valley_colour_spans import WORK
from .valley_span_metrics import measure


def events(geometries):
    x = np.array([r["agreement"] for r in geometries])
    for angle, offset, tips in product(
        (2, 4, 8, 14, 24), (0.15, 0.35, 0.65), (0.35, 0.75, 1.25, 1.9)
    ):
        yield (
            dict(degrees=angle, normalM=offset, tipM=tips),
            (x[:, 0] <= angle) & (x[:, 1] <= offset) & (x[:, 2] <= tips),
        )


def fit():
    roster = read(WORK / "photo-roster.json")
    options = (1, 2, 3, 4, 5)
    caps = (0.0, 0.12, 0.25, 0.5, 1.0, 3.0)
    natural = read(WORK / "drawn-development.json")
    observations = []
    for row in natural:
        if row["capture"] != "multiple" or row["action"] == "refit":
            continue
        xx = np.asarray(row["x"])
        pp = np.asarray(row["p"])
        m = measure(row["ref"], row["other"])
        score = []
        for k in options:
            for cap in caps:
                q = model.bounded_stops(pp[0], pp[k], cap)
                after = measure(row["ref"], [*row["other"], q.tolist()])
                score.append(
                    [
                        len(after["matches"]) - len(m["matches"]),
                        after["coveredM"] - m["coveredM"],
                        after["unsupportedM"] - m["unsupportedM"],
                    ]
                )
        observations.append(
            dict(
                agreement=xx[0, -9:-6],
                area=row["region"],
                grade=score,
                valid=np.repeat(np.asarray(row["valid"])[list(options)], len(caps)),
            )
        )
    grades = np.asarray([r["grade"] for r in observations])
    valid = np.asarray([r["valid"] for r in observations])
    # Select the decision on real previously drawn branches. A strong retention comparison
    # must protect the majority of previously aligned ground length, including partial creases.
    # Assess independent photo agreement before frequency-calibrating the best line direction.
    # Both captures must resolve the same physical span within the benchmark's 10-degree
    # directional and 0.5-m positional tolerance. The recorded disagreements are distances
    # from their common axis. Apply the retention target to this observable population.
    agreement = np.asarray([r["agreement"] for r in observations])
    observed = (agreement[:, 0] <= 5) & (agreement[:, 1] <= 0.25) & (agreement[:, 2] <= 0.5)
    marked_m = grades[observed, 0, 1].sum()
    previous_hits = grades[observed, 0, 0].sum()
    eligible = []
    for gate, sel in events(observations):
        for index, (k, cap) in enumerate(product(options, caps)):
            accepted = observed & sel & valid[:, index]
            hit, length, extra = grades[accepted, index].sum(0)
            false = accepted.sum() - hit
            if length >= 0.85 * marked_m and hit >= 0.80 * previous_hits:
                merit = length - 0.18 * extra + hit - 2.0 * false
                eligible.append(
                    (
                        merit,
                        {**gate, "maxMoveM": cap},
                        k,
                        [
                            int(accepted.sum()),
                            int(hit),
                            int(false),
                            round(length, 3),
                            round(extra, 3),
                        ],
                    )
                )
    recovery = max(eligible, key=lambda d: d[0]) if eligible else (0, None, 0, [0] * 5)
    samples = []
    for row in roster["calibration"]:
        with np.load(WORK / "photo-calibration" / (row["id"] + ".npz")) as f:
            x, y, v = f["x"], f["y"], f["valid"]
        for xx, yy, ok in zip(x, y, v, strict=True):
            if xx[0, -6] < 2 or yy[0, 4] < 0.2:
                continue
            samples.append(dict(agreement=xx[0, -9:-6], area=row["region"], grade=yy, valid=ok))
    y = np.asarray([r["grade"] for r in samples])
    valid = np.asarray([r["valid"] for r in samples])
    regions = np.array([r["area"] for r in samples])
    trials = []
    for gate, sel in events(samples):
        for j in options:
            use = sel & valid[:, j]
            dy = y[:, j] - y[:, 0]
            by = {r: dy[use & (regions == r)].sum(0) for r in np.unique(regions)}
            d = dy[use].sum(0)
            # Changing bearing must also preserve matched branches and covered length in development.
            # The coverage target here is a continuous proximity score per reference. Allow
            # at most two percent of a reference per accepted action; the sealed replay uses
            # the exact survey-buffer length. Require net improvements at the ends and bearing.
            if (
                use.any()
                and d[0] >= 0
                and d[1] >= -0.02 * use.sum()
                and d[2] >= 0
                and d[3] > 0
                and all(v[0] >= -2 for v in by.values())
            ):
                merit = 2 * d[0] + d[1] + d[2] + 2 * d[3]
                trials.append((float(merit), gate, j, [int(use.sum()), *d.round(3).tolist()]))
    rotation = max(trials, key=lambda d: d[0]) if trials else (0, None, 0, [0])
    card = dict(
        weights=model.photo_model()[0]["weights"],
        selection="native colour agreement in independent registered captures",
        observed=dict(degrees=5.0, normalM=0.25, tipM=0.5),
        recover=recovery[1],
        recoverFit=recovery[2],
        rotate=rotation[1],
        rotateFit=rotation[2],
        development=dict(
            automaticCases=len(observations),
            observable=int(observed.sum()),
            roofs=len(
                {r["id"] for r in natural if r["capture"] == "multiple" and r["action"] != "refit"}
            ),
            possiblePreviousM=round(marked_m, 3),
            possiblePreviousHits=int(previous_hits),
            recover=recovery[3],
            junctionCases=len(samples),
            rotate=rotation[3],
            retentionTarget=0.85,
            matchRetentionTarget=0.80,
        ),
    )
    write(model.MODEL.with_name(model.MODEL.name + "-agreement.json"), card)
    print(card, flush=True)


if __name__ == "__main__":
    fit()
