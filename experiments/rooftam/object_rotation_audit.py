"""Offline shadow audit for Addr's existing rooftop-object proposals.

Exact CCW rotations of one orthorectified raster, not different camera poses
or times. Measures instance consistency, not confidence or correctness. Never
writes objects, updates labels, or runs training. See the module demo.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

KINDS = ("solar_panel", "skylight")
PROMPTS = tuple(zip(KINDS, ("solar panel", "skylight")))


@dataclass(frozen=True)
class Instance:
    kind: str
    mask: np.ndarray
    score: float


def _check_mask(mask: np.ndarray, shape: tuple[int, ...]) -> None:
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != shape:
        raise ValueError("expected a same-frame two-dimensional boolean mask")


def sam3_proposals(segmenter, image) -> list[Instance]:
    """Read-only adapter matching roof_objects.py's prompts and score threshold.

    Invoke separately once per view; keep roof assignment and labels unchanged.
    The caller supplies an already authorized image and SAM3 instance.
    """
    features = segmenter.encode_image(image)
    rows = []
    for kind, prompt in PROMPTS:
        for p in segmenter.proposals(features, prompt, image.size, threshold=.45):
            mask = np.asarray(p.mask, dtype=bool)
            _check_mask(mask, (image.height, image.width))
            if mask.any():
                rows.append(Instance(kind, mask, float(p.score)))
    return rows


def _partition(rows, overlap, min_support):
    usable, withheld = [], []
    for row in rows:
        _check_mask(row.mask, overlap.shape)
        if row.kind not in KINDS or not 0 <= row.score <= 1:
            raise ValueError("unexpected Addr rooftop class or confidence")
        area = np.count_nonzero(row.mask)
        if area == 0:
            raise ValueError("empty instance masks are invalid; omit absent instances")
        valid = row.mask & overlap
        if np.count_nonzero(valid) / area >= min_support:
            usable.append(Instance(row.kind, valid, row.score))
        else:
            withheld.append(row)
    return usable, withheld


def _pair(left, right, min_iou, kinds=KINDS):
    matched = []
    by_kind = {}
    for kind in kinds:
        a = [i for i, r in enumerate(left) if r.kind == kind]
        b = [i for i, r in enumerate(right) if r.kind == kind]
        row = by_kind[kind] = {
            "left_count": len(a), "right_count": len(b), "matches": 0,
            "unmatched_left": len(a), "unmatched_right": len(b), "mean_match_iou": None,
        }
        if not a or not b:
            continue
        mat = np.array([
            [np.count_nonzero(left[i].mask & right[j].mask)
             / np.count_nonzero(left[i].mask | right[j].mask) for j in b]
            for i in a
        ])
        qualifies = mat >= min_iou
        # Prioritize number of qualified one-to-one matches, then total IoU.
        weight = np.where(qualifies, min(len(a), len(b)) + 1 + mat, 0)
        ra, rb = linear_sum_assignment(-weight)
        pairs = [(a[i], b[j], float(mat[i, j])) for i, j in zip(ra, rb) if qualifies[i, j]]
        matched.extend(pairs)
        row.update({
            "matches": len(pairs), "unmatched_left": len(a) - len(pairs),
            "unmatched_right": len(b) - len(pairs),
            "mean_match_iou": float(np.mean([v for _, _, v in pairs])) if pairs else None,
        })
    return {
        "matches": [{"left_supported_index": a, "right_supported_index": b, "iou": i}
                    for a, b, i in matched],
        "mean_match_iou": float(np.mean([i for _, _, i in matched])) if matched else None,
        "unmatched_canonical": len(left) - len(matched),
        "unmatched_comparison": len(right) - len(matched),
        "by_kind": by_kind,
    }


def _score_against_reference(truth, rows, min_iou, eligible):
    left = [r for r in truth if r.kind in eligible]
    right = [r for r in rows if r.kind in eligible]
    result = _pair(left, right, min_iou, eligible)
    return {
        "status": "scored" if eligible else "not_scored",
        "reference_count": len(left), "prediction_count": len(right),
        "matched_count": len(result["matches"]),
        "mean_match_iou": result["mean_match_iou"],
        "unmatched_reference": result["unmatched_canonical"],
        "unmatched_predictions": result["unmatched_comparison"],
        "by_kind": {
            k: {"reference_count": v["left_count"], "prediction_count": v["right_count"],
                "matched_count": v["matches"], "mean_match_iou": v["mean_match_iou"],
                "unmatched_reference": v["unmatched_left"],
                "unmatched_predictions": v["unmatched_right"]}
            for k, v in result["by_kind"].items()
        },
    }


def compare_views(canonical, transformed, *, canonical_valid, transformed_valid,
                  ccw_quarter_turns, min_support=.8, min_iou=.5, reference=None,
                  reference_reviewed_kinds=None):
    """Compare independent detector outputs in their native view frames.

    Valid masks exclude only explicitly unobserved pixels. Optional reference
    instances are independent labels in the canonical frame (never used for
    matching predictions with each other). Supply class-complete reviewed kinds
    explicitly; the code cannot verify approval or infer it from labels alone.
    Withhold truth scoring for a kind when reference support is insufficient.
    Input frames must be the same raster
    with this exact rotation; use run_same_raster to enforce the same input image.
    """
    if type(ccw_quarter_turns) is not int or ccw_quarter_turns not in (1, 2, 3):
        raise ValueError("quarter-turn comparison must be 1, 2 or 3")
    if not 0 < min_support <= 1 or not 0 < min_iou <= 1:
        raise ValueError("thresholds must be in (0, 1]")
    if not isinstance(canonical_valid, np.ndarray) or canonical_valid.ndim != 2 or not canonical_valid.size:
        raise ValueError("empty/invalid canonical validity raster")
    _check_mask(canonical_valid, canonical_valid.shape)
    view_shape = np.rot90(canonical_valid, ccw_quarter_turns).shape
    _check_mask(transformed_valid, view_shape)
    inverse = -ccw_quarter_turns
    overlap = canonical_valid & np.rot90(transformed_valid, inverse)
    mapped = []
    for r in transformed:
        _check_mask(r.mask, view_shape)
        mapped.append(Instance(r.kind, np.rot90(r.mask, inverse), r.score))
    left, withheld_left = _partition(canonical, overlap, min_support)
    right, withheld_right = _partition(mapped, overlap, min_support)
    verdict = _pair(left, right, min_iou)
    verdict.update({
        "status": "insufficient_support" if not left and not right and (withheld_left or withheld_right or not overlap.any())
                  else "no_detection_evidence" if not left and not right else "measured",
        "canonical_withheld_low_support": len(withheld_left),
        "transformed_withheld_low_support": len(withheld_right),
        "common_valid_fraction": float(overlap.mean()),
        "detector_score_medians": [float(np.median([r.score for r in rows])) if rows else None
                          for rows in (left, right)],
    })
    if reference is not None:
        reviewed = tuple(reference_reviewed_kinds or ())
        if not reviewed or len(set(reviewed)) != len(reviewed) or any(k not in KINDS for k in reviewed):
            raise ValueError("supply explicit class-complete reviewed kinds with a reference")
        labels = list(reference)
        if any(r.kind not in reviewed for r in labels):
            raise ValueError("reference contains a kind not marked reviewed")
        truth, ignored = _partition(labels, overlap, min_support)
        excluded = {k: "not_reviewed" for k in KINDS if k not in reviewed}
        excluded.update({r.kind: "insufficient_reference_support" for r in ignored})
        if not overlap.any():
            excluded.update({k: "no_common_valid_area" for k in reviewed})
        eligible = tuple(k for k in KINDS if k not in excluded)
        # Separate scores can expose confident agreement on the wrong pixels.
        verdict["independent_reference"] = {
            "canonical": _score_against_reference(truth, left, min_iou, eligible),
            "transformed": _score_against_reference(truth, right, min_iou, eligible),
            "reference_reviewed_kinds": list(reviewed),
            "not_scored": excluded,
            "reference_withheld_low_support": len(ignored),
        }
    elif reference_reviewed_kinds is not None:
        raise ValueError("reviewed kinds require an explicit reference list; use [] for a reviewed negative")
    return verdict


def run_same_raster(image, infer: Callable, valid, *, turns=(1, 2, 3), reference=None,
                    reference_reviewed_kinds=None):
    """Compare new inference calls on a single authorized image in shadow mode."""
    from PIL import Image

    rgb = np.asarray(image.convert("RGB"))
    _check_mask(valid, rgb.shape[:2])
    steps = tuple(turns)
    if any(type(k) is not int or k not in (1, 2, 3) for k in steps) or not steps or len(set(steps)) != len(steps):
        raise ValueError("use unique CCW turns 1, 2 or 3")
    # A generator represents the same reviewed reference for every view.
    reference = None if reference is None else tuple(reference)
    reference_reviewed_kinds = None if reference_reviewed_kinds is None else tuple(reference_reviewed_kinds)
    left = list(infer(image.convert("RGB")))
    return {
        k: compare_views(
            left, list(infer(Image.fromarray(np.rot90(rgb, k).copy()))),
            canonical_valid=valid, transformed_valid=np.rot90(valid, k),
            ccw_quarter_turns=k, reference=reference,
            reference_reviewed_kinds=reference_reviewed_kinds,
        )
        for k in steps
    }


def demo():
    """Two masks, one perturbation and an agreeing-but-false fixture; no ML."""
    shape = (17, 25)
    ok = np.ones(shape, dtype=bool)
    truth = np.zeros(shape, dtype=bool)
    truth[4:8, 3:12] = True
    shifted = np.roll(truth, 1, axis=1)
    background = np.zeros(shape, dtype=bool)
    background[10:14, 12:21] = True
    put = lambda m: Instance("solar_panel", m, .93)
    comparisons = {
        "exact": (truth, truth),
        "one_pixel_drift": (truth, shifted),
        "stable_but_wrong": (background, background),
    }
    results = {
        name: compare_views(
            [put(a)], [put(np.rot90(b))], canonical_valid=ok,
            transformed_valid=np.rot90(ok), ccw_quarter_turns=1,
            reference=[put(truth)], reference_reviewed_kinds=["solar_panel"],
        )
        for name, (a, b) in comparisons.items()
    }
    covered = ok.copy()
    covered[:, 3:10] = False
    results["partial_support"] = compare_views(
        [put(truth)], [put(np.rot90(truth))], canonical_valid=ok,
        transformed_valid=np.rot90(covered), ccw_quarter_turns=1,
        reference=[put(truth)], reference_reviewed_kinds=["solar_panel"],
    )
    return {"experimental": "synthetic geometry only; no roof accuracy or JEPA training claim",
            "cases": results}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
