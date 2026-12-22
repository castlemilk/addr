"""Challenge gabled wing ends against visible fold lines while preserving the fitted eaves."""

from __future__ import annotations

import numpy as np

from ...roof_line_fit import image_segments
from ...roof_structure import _parts_from_faces, audit_roof
from ...roof_topology import optical_support, support_envelopes
from ...roof_wings import wing_candidates
from ..address_surface import closed_mesh


def evaluate(roof, support, baseline, image, frame, eave, peak):
    observations = image_segments(image, roof, frame)

    def measure(parts):
        evidence = optical_support(parts, roof, observations, image, frame)
        return {
            k: evidence[k]
            for k in ("combined_supported_share", "explained_line_share", "unsupported_creases")
        } | {
            "supported_hips": sum(
                c["kind"] == "hip" and c["evidence"] in ("line", "both")
                for c in evidence["per_crease"]
            )
        }

    original = measure(baseline)
    trials = []
    best = None
    for envelope, _ in support_envelopes(support):
        for parts, construction in wing_candidates(roof, eave, peak - eave, support=envelope):
            if not construction.get("hip_ends"):
                continue
            rise = max(max(p["ring_z"]) for p in parts) - eave
            if rise <= 0:
                continue
            fitted = _parts_from_faces(
                [
                    (
                        p["coords"],
                        (eave + (np.asarray(p["ring_z"]) - eave) * (peak - eave) / rise).tolist(),
                    )
                    for p in parts
                ],
                eave,
                "mixed",
            )
            check = audit_roof(fitted, roof, eave)
            if not check["passed"] or not check.get("drainage", {}).get("passed"):
                continue
            try:
                closed_mesh(fitted, roof)
            except ValueError:
                continue
            evidence = measure(fitted)
            trials.append({**construction, **evidence})
            accepted = (
                evidence["supported_hips"] >= 1
                and evidence["explained_line_share"] > original["explained_line_share"]
                and evidence["combined_supported_share"] >= original["combined_supported_share"]
            )
            if accepted:
                rank = (
                    evidence["explained_line_share"],
                    evidence["combined_supported_share"],
                    -evidence["unsupported_creases"],
                )
                if best is None or rank > best[0]:
                    best = rank, fitted, trials[-1]
    return {
        "original": original,
        "physically_valid_candidates": len(trials),
        "trials": trials,
        "selected": best[2] if best else None,
    }, best[1] if best else None
