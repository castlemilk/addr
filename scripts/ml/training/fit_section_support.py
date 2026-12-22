"""Fit a physical size prior on real connected sections, using one vote per roof."""

from pathlib import Path

import numpy as np
from shapely import from_wkt

from .. import roof_section_support as check
from . import replay_section_choice as replay
from .predict_shadow_eaves import write
from .section_rank_data import OUT, TESTS, bank, digest, read, tables


def train():
    # Co-visible wider views must not double weight the same building.
    sizes = []
    items = read(bank.SOURCE / "train.json")["items"]
    for _, rs, _, y, _ in tables("train", judge=True):
        i = 0
        for r in rs:
            n = r["count"]
            hit = y[i : i + n].min(1) >= 0.65
            i += n
            if hit.any():
                p = from_wkt(items[int(r["key"])]["start"])
                q = np.asarray(r["q"])[hit]
                sizes.append(
                    np.median(np.column_stack((check.scale(p, q, 0.125), check.spans(q, 0.125))), 0)
                )
    return np.array(sizes)


def fit():
    policy = read(OUT / "model.json")["policy"]
    sizes = train()
    examples = {}
    for g in ("calibration", "wide-calibration"):
        for r, others, a, y in replay.inputs(g, cal=True):
            p = from_wkt(r["p"])
            decision = replay.select.choose(
                p, r["edges"], r["q"], a, 0.125, policy, neighbours=others
            )
            result = decision["accepted"]
            if result and np.min(y[result["index"]]) >= 0.65:
                if np.allclose(result["part"][:4], r["q"][result["index"]]):
                    examples.setdefault(r["uid"], []).append(
                        check.scale(p, [result["part"][:4]], 0.125)[0]
                    )
    # Measure only unadjusted examples with independent evidence at each end.
    # A strip narrowed to avoid a neighbour is outside that population.
    matches = [np.median(x, axis=0) for x in examples.values()]
    # Calibration is small. Report every held-out loss in the audit.
    candidates = np.arange(0, 0.501, 0.01)
    thresholds = np.quantile(sizes[:, :2], candidates, axis=0)
    if not matches:
        raise RuntimeError("No verified calibration matches")
    k = (thresholds <= np.min(matches, axis=0)).sum(axis=0) - 1
    if min(k) < 0:
        raise ValueError("Insufficient training range")
    policy.update(
        supported=thresholds[k, [0, 1]].tolist(),
        small=np.quantile(sizes[:, :2], 0.25, axis=0).tolist(),
        large=np.median(sizes[:, 2:], axis=0).tolist(),
    )
    print("scale", len(sizes), len(matches), policy)
    write(
        OUT / "scale.json",
        dict(
            policy=policy,
            train=len(sizes),
            calibrated=len(matches),
            quantiles=candidates[k].tolist(),
            code=digest(Path(__file__)),
            support=digest(Path(check.__file__)),
            trial=digest(OUT / "frozen.json"),
        ),
    )
    return policy


def run():
    trial = read(OUT / "frozen.json")
    assert trial["model"] == digest(OUT / "model.json")
    assert read(OUT / "model.json")["choice"] == digest(Path(replay.select.__file__))
    policy = fit()
    for g in (*TESTS, "wide"):
        rows = trial["groups"][g]
        for i, (r, others, a, _) in enumerate(replay.inputs(g)):
            assert rows[i]["key"] == r["key"] and rows[i]["uid"] == r["uid"]
            rows[i] = check.review(from_wkt(r["p"]), rows[i], a, others, 0.125, policy)
        print(g, sum(bool(r["accepted"]) for r in rows))
    # All local inputs were protected or abstained. No additional sections for the filter.
    assert not any(c["accepted"] for c in read(OUT / "predictions.json")["checks"].values())
    trial["scale"] = digest(OUT / "scale.json")
    write(OUT / "checked.json", trial)


if __name__ == "__main__":
    run()
