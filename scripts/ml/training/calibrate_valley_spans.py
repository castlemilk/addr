"""Calibrate paired valley axes against separate survey roofs and displaced-line controls."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import LineString

from .. import valley_span_agreement as model
from ..scene_training import atomic_json
from .continuity_cases import cases
from .evaluate_roof_crests import read
from .fit_valley_network import WORK, case_keys, validation_counts
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs

CUTS = [0.05, 0.10, 0.20, 0.30, 0.45, 0.65, 1.0]


def controls(frame, refs, cycle):
    rows = []
    for p in refs:
        p = np.asarray(p, float)
        u, length = model.continuity.unit(p)
        if length * frame.g < 3:
            continue
        n = model.continuity.perpendicular(u)
        for sign in (-1, 1):
            # The unshifted and shifted copies cover the same part of the footprint.
            shifted = model.optical.direct.bound_line(
                p + sign * n * 0.75 / frame.g, frame.roof, frame.g
            )
            if shifted is None or not frame.safe.covers(LineString(shifted)):
                continue
            for j, (reference, detected) in enumerate(((shifted, p), (p, shifted))):
                short = detected[0] + np.array([0.24, 0.72])[:, None] * (detected[1] - detected[0])
                observed = dict(points=short.tolist())
                result = model.align(frame, observed, dict(points=reference.tolist()), [])
                for k, t in enumerate(CUTS):
                    eligible = result is not None and result[1] >= t
                    cycle[k, 2 * j + 1] += 1
                    if eligible:
                        # Count a recovery only if both ends are closer to the surveyed axis in aggregate.
                        if j or LineString(result[0]).hausdorff_distance(
                            LineString(p)
                        ) < LineString(reference).hausdorff_distance(LineString(p)):
                            cycle[k, 2 * j] += 1
            rows.append(1)
        if len(rows) >= 2:
            break


def area(job):
    cv2.setNumThreads(1)
    values = np.zeros((2, len(CUTS), 4))
    cycle = np.zeros((len(CUTS), 4))
    ids = []
    for uid, photo, roof, g, refs, classify in cases(job):
        ids.append(uid)
        if not roof.is_valid or roof.is_empty:
            continue
        native = model.optical.predict(photo, roof, g)
        frame = model.optical.parent.Aerial(photo, roof, g)
        if classify is None and refs["valley"]:
            controls(frame, refs["valley"], cycle)
        for i, layer in enumerate((native, native["reviewCrests"])):
            if not any(r.get("source") == "opticalValleyNet" for r in layer["lines"]):
                continue
            cache = {}
            old = validation_counts(layer["lines"], refs, g, classify, cache)
            for j, t in enumerate(CUTS):
                new = model.resolve(frame, layer, t)
                if new is not layer:
                    values[i, j] += validation_counts(new["lines"], refs, g, classify, cache) - old
    print(job[0], len(ids), flush=True)
    return values, cycle, case_keys(job, ids)


def main():
    with ProcessPoolExecutor(6) as pool:
        a = list(pool.map(area, jobs("validation")))
    ids = [u for _, _, keys in a for u in keys]
    dev = read(WORK / "dev-ids.json")
    if (
        len(ids) != len(set(ids))
        or set(ids) != set(map(tuple, dev["validation"]))
        or set(ids) & set(map(tuple, dev["train"]))
    ):
        raise ValueError("Mismatched span calibration roofs")
    observed = sum(r[0] for r in a)
    control = sum(r[1] for r in a)
    margins = []
    # Automatic corrections protect at least 97% of intact controls; a reviewer can
    # inspect a wider alternative, capped at one lost strict match on validation.
    for tier, (max_damage, benefit_ratio, penalty, allow_miss) in enumerate(
        ((0.03, 3, 3, 0), (0.10, 2.8, 2, 1))
    ):
        eligible = []
        for j, (recovered, _, damaged, n) in enumerate(control):
            if (
                recovered >= 3
                and damaged <= max_damage * n
                and recovered >= benefit_ratio * max(damaged, 1)
                and observed[tier, j, 0] >= -allow_miss
                and observed[tier, j, 1] <= 0
                and observed[tier, j, 3] >= -0.05
                and (not tier or CUTS[j] <= margins[0])
            ):
                eligible.append((recovered - penalty * damaged, -damaged, CUTS[j]))
        margins.append(max(eligible)[-1] if eligible else (margins[0] if tier else 1.01))
    margin, review_margin = margins
    atomic_json(
        model.REGISTRATION,
        dict(
            parentRegistrationSha256=digest(model.optical.REGISTRATION),
            sourceSha256=digest(model.__file__),
            margin=margin,
            reviewMargin=review_margin,
            validation=dict(
                roofs=len(ids),
                areas=jobs("validation"),
                cuts=CUTS,
                deltaFields=["matched", "wrong", "drawn", "coveredM"],
                observed=observed.round(5).tolist(),
                controlFields=["correctedShift", "shifted", "movedCorrectAxis", "intact"],
                controls=control.astype(int).tolist(),
            ),
        ),
    )
    for tier, selected in enumerate(margins):
        if selected in CUTS:
            index = CUTS.index(selected)
            print(
                "Chosen",
                tier,
                selected,
                "controls",
                control[index].tolist(),
                "natural",
                observed[tier, index].tolist(),
            )
        else:
            print("Disabled", tier)


if __name__ == "__main__":
    main()
