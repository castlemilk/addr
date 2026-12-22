"""Select a geometric duplicate tolerance using separate roof IDs and one-to-one survey checks."""

from itertools import product

import numpy as np

from .. import roof_fold_release as model
from ..scene_training import atomic_json
from . import calibrate_roof_gable_recovery as dev
from .prepare_parallel_folds import saved

OUT = dev.OUT / "aerial-release"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [
        r
        for p in sorted(dev.WORK.glob("release-*.json.gz"))
        for r in saved(p)
        if r["mode"] == "aerial"
    ]
    assert len(rows) == len({r["id"] for r in rows})
    # Fit against the exact released v46 predecessor. It enables geometry only in
    # the RGB mode; verify that intact before reusing the calibration face packets.
    rules, _ = model.previous.registered()
    if any(rules["aerial"][k] != 2.0 for k in ("add", "change", "drop", "pair", "gable")):
        raise ValueError("Rebuild calibration predictions for the new upstream release")
    cache = {}
    best = None
    for sep, end, ratio, score in product(
        (0.10, 0.14, 0.18, 0.22, 0.28, 0.35),
        (0.03, 0.08, 0.14),
        (0.82, 0.88, 0.94),
        (0.45, 0.65, 0.8, 0.9, 0.97, 2.0),
    ):
        policy = dict(separation=sep, extension=end, minRatio=ratio, score=score)
        delta = np.zeros(4)
        count = 0
        for r in rows:
            offers = model.supported(r["graph"], r["offers"], r["g"], policy)
            if not offers:
                continue
            ids = tuple(q[-1]["id"] for q in offers)
            key = (r["id"], ids)
            if key not in cache:
                graph, _, _ = model.previous.assign_roles(
                    r["graph"], offers, dict(pair=0.0, margin=0.0)
                )
                cache[key] = dev.cal.metrics(graph, r["ref"], r["g"]) - r["base"]
            delta += cache[key]
            count += len(ids)
        matches, fp, length, full = delta
        # Preserve every matched and complete fold and cap the calibration loss
        # in marked length at two native-pixel widths across the entire panel.
        okay = matches >= 0 and full >= 0 and fp <= 0 and length >= -0.20
        order = (okay, -fp, length, score, -sep, -end, ratio)
        if best is None or order > best[0]:
            best = order, policy, delta, count
    _, policy, delta, count = best
    packet = dict(
        calibrationRoofs=len(rows),
        removed=count,
        delta=dict(zip(("matches", "false", "coveredM", "full"), delta.tolist(), strict=True)),
        policy=policy,
        training=model.DIGEST(dev.OUT / "pair-training.json"),
        calibrationIds=sorted(r["id"] for r in rows),
    )
    atomic_json(OUT / "calibration.json", packet)
    atomic_json(
        model.CARD,
        dict(
            version=model.VERSION,
            sha256=model.signature(),
            aerial=policy,
            fit=model.DIGEST(OUT / "calibration.json"),
        ),
    )
    print(policy, packet["delta"], flush=True)


if __name__ == "__main__":
    main()
