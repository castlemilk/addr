"""Learn when the same stretch of a crease is visible in both registered captures."""

import numpy as np

from .. import valley_colour_spans as model
from .small_eave_returns import read, write
from .train_valley_colour_spans import WORK
from .valley_span_metrics import measure


def full_extension(rows, core_policy):
    """Measure the extra calls where the photos agree on the ends without a supported interior."""
    gate = model.agreement_policy()
    results = []
    for r in rows:
        if r["action"] == "refit" or r["capture"] != "multiple":
            continue
        p, x, valid = np.asarray(r["p"]), np.asarray(r["x"]), r["valid"]
        if model.shared_section(p, x, valid, core_policy):
            continue
        if not (model.witnessed(x, gate["recover"]) and model.witnessed(x, gate["observed"])):
            continue
        index = gate["recoverFit"]
        if not valid[index]:
            continue
        q = model.bounded_stops(p[0], p[index], gate["recover"]["maxMoveM"])
        before = measure(r["ref"], r["other"])
        after = measure(r["ref"], [*r["other"], q.tolist()])
        results.append(
            (
                r["region"],
                x[0, -11],
                len(after["matches"]) - len(before["matches"]),
                after["coveredM"] - before["coveredM"],
                after["unsupportedM"] - before["unsupportedM"],
            )
        )
    trials = []
    for confidence in (0.0, 0.18, 0.35, 0.5, 0.65, 0.8, 0.9):
        use = [r for r in results if r[1] >= confidence]
        hits = sum(r[2] for r in use)
        false = len(use) - hits
        covered = sum(r[3] for r in use)
        extra = sum(r[4] for r in use)
        trials.append(
            dict(
                confidence=confidence,
                cases=len(use),
                areas=len({r[0] for r in use}),
                hits=hits,
                false=false,
                coveredM=round(covered, 3),
                unsupportedM=round(extra, 3),
            )
        )
    # Before extending beyond the jointly visible section require at least as many correct extra
    # calls and as many supported extra metres as false calls and unsupported metres.
    supported = [
        t
        for t in trials
        if t["areas"] >= 2
        and t["hits"] > 0
        and t["hits"] >= t["false"]
        and t["coveredM"] >= t["unsupportedM"]
    ]
    best = (
        max(supported, key=lambda t: t["hits"] + t["coveredM"] - t["false"]) if supported else None
    )
    return dict(confidence=best["confidence"] if best else None, trials=trials)


def train():
    examples = []
    rows = read(WORK / "drawn-development.json")
    for r in rows:
        if r["capture"] != "multiple" or r["action"] == "refit":
            continue
        p = np.asarray(r["p"])
        xx = np.asarray(r["x"])
        # The intersected interval is measured afresh in each photograph before any truth is read.
        path = p[8]
        size = np.linalg.norm(path[1] - path[0])
        prior = np.linalg.norm(p[0, 1] - p[0, 0])
        share = min(1, size / prior)
        if not r["valid"][8] or share < 0.60:
            continue
        geom = xx[0, -9:-6]
        if geom[0] > 5 or geom[1] > 0.25:
            continue
        ref = r["ref"]
        other = r["other"]
        none = measure(ref, other)
        candidate = measure(ref, [*other, path.tolist()])
        m = measure(ref, [*other, p[0].tolist()])
        cases = [
            len(candidate["matches"]) - len(none["matches"]),
            candidate["coveredM"] - none["coveredM"],
            candidate["unsupportedM"] - none["unsupportedM"],
        ]
        examples.append(
            dict(
                id=r["id"],
                region=r["region"],
                share=share,
                frac=xx[8, 3],
                confidence=xx[0, -11],
                new=cases,
                old=m["coveredM"] - none["coveredM"],
            )
        )
    # A coverage-oriented option compares to the ground length a shared, photographed span
    # can actually represent. Select the fewest false calls while retaining 85% of that length.
    data = np.array([r["new"] for r in examples])
    base = data[:, 1].sum()
    opts = []
    for overlap in (0.60, 0.68, 0.76, 0.84, 0.90):
        for frac in (0.0, 0.35, 0.55, 0.75):
            for prob in (0.0, 0.18, 0.35, 0.5, 0.70):
                sel = np.array(
                    [
                        r["frac"] >= frac and r["share"] >= overlap and r["confidence"] >= prob
                        for r in examples
                    ]
                )
                hits, covered, unsupported = data[sel].sum(0)
                false = sel.sum() - hits
                if covered >= 0.85 * base and hits >= 0.80 * data[:, 0].sum():
                    opts.append(
                        (
                            covered - 1.5 * false - 0.25 * unsupported + 1.5 * hits,
                            dict(overlap=overlap, visible=frac, confidence=prob),
                            [
                                int(sel.sum()),
                                int(hits),
                                int(false),
                                round(covered, 2),
                                round(unsupported, 2),
                            ],
                        )
                    )
    best = max(opts, key=lambda q: q[0]) if opts else (0, None, [])
    card = dict(
        weights=model.photo_model()[0]["weights"],
        policy=best[1],
        fullExtension=full_extension(rows, best[1]),
        cohort=len(examples),
        roofs=len({r["id"] for r in examples}),
        availableCoveredM=round(base, 3),
        previousCoveredM=round(sum(r["old"] for r in examples), 3),
        metrics=best[2],
        areas=sorted({r["region"] for r in examples}),
    )
    write(model.MODEL.with_name(model.MODEL.name + "-shared.json"), card)
    print(card, flush=True)


if __name__ == "__main__":
    train()
