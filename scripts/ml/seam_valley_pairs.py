"""Pairwise image and endpoint evidence for two alternative placements of one drainage crease."""

import numpy as np

from . import seam_valley_evidence as ev

SLOTS = (
    "native_span",
    "native_valley",
    "native_hip",
    "native_ridge",
    "line_support",
    "first_half",
    "second_half",
    "outlet_alignment",
    "near_eave",
    "far_eave",
    "corner_distance",
    "native_centre_error",
    "face_phase",
    "phase_consistency",
    "symmetric_darkness",
    "hip_field",
    "ridge_field",
    "length",
    "other_arm",
    "valley_junction",
)
COLUMNS = [ev.NAMES.index(s) for s in SLOTS]
NAMES = (
    *("change_" + s for s in SLOTS),
    *("candidate_" + s for s in SLOTS),
    "near_end_move",
    "far_end_move",
    "lateral_move",
    "angle",
    "size_ratio",
    "same_native",
    "incumbent_support",
    "candidate_score",
    "original_score",
)


def nearby(pool, j, g):
    """Same physical crease corridor as the final one-to-one drawing guard."""
    p = pool.points * g
    u, length = ev.previous.unit(p)
    q = p[j]
    span = length[j]
    delta = q[None] - p[:, :1]
    along = np.einsum("ipk,ik->ip", delta, u)
    low = np.maximum(0, along.min(1))
    high = np.minimum(length, along.max(1))
    middle = p[:, 0] + ((low + high) / 2)[:, None] * u
    offset = np.abs((middle - q[0]) @ ev.previous.normal(u[j]))
    return np.flatnonzero(
        (np.abs(u @ u[j]) >= 0.93)
        & (high - low >= 0.42 * np.minimum(length, span))
        & (offset <= 0.78)
    )


def features(pool, scores, j, indices, g):
    q = pool.points[j] * g
    p = pool.points[indices] * g
    v, length = ev.previous.unit(p)
    u, span = ev.previous.unit(q)
    angle = v @ u
    oriented = np.where((angle >= 0)[:, None, None], p, p[:, ::-1])
    movement = np.linalg.norm(oriented - q, axis=2)
    shift = np.abs((oriented - q) @ ev.previous.normal(u)).mean(axis=1)
    a = pool.features[indices][:, COLUMNS]
    b = pool.features[j, COLUMNS]
    return np.column_stack(
        (
            a - b,
            a,
            movement.min(1),
            movement.max(1),
            shift,
            np.abs(angle),
            length / max(span, 0.01),
            np.minimum(a[:, 0], b[0]),
            np.full(len(p), b[4]),
            scores[indices],
            np.full(len(p), scores[j]),
        )
    ).astype(np.float32)
