"""Compare two frozen roof reviews in the same original photo crop and route discrepancies."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, box


def load_bound(folder, entry):
    raw = (folder / entry["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"Frozen review changed: {entry['file']}")
    return json.loads(raw)["sites"]


def polygon(row, width, height):
    if not row or not row.get("ring"):
        return None
    geometry = Polygon(row["ring"], row.get("holes", []))
    if geometry.is_empty or not geometry.is_valid or not box(0, 0, width, height).covers(geometry):
        raise ValueError("Invalid roof or coordinates outside the original crop")
    return geometry


def sampled_distances(source, target):
    """Sample every ring, including holes, at intervals of at most one native pixel."""
    boundary = target.boundary
    for ring in (source.exterior, *source.interiors):
        count = max(1, math.ceil(ring.length))
        for index in range(count):
            yield ring.interpolate(index / count, normalized=True).distance(boundary)


def compare(first, second, *, width, height, meters_per_pixel, evidence_flags, min_iou=0.90, max_p95_px=3):
    if not math.isfinite(meters_per_pixel) or meters_per_pixel <= 0:
        raise ValueError("Invalid pixel spacing")
    if not 0 <= min_iou <= 1 or not math.isfinite(max_p95_px) or max_p95_px < 0:
        raise ValueError("Invalid escalation thresholds")
    reasons = list(evidence_flags)
    a, b = (polygon(row, width, height) for row in (first, second))
    if a is None or b is None:
        return {"iou": None, "p95Px": None, "p95M": None, "routeToAstra": True,
                "reasons": [*reasons, "Missing independent outline"]}
    iou = a.intersection(b).area / a.union(b).area
    distances = [*sampled_distances(a, b), *sampled_distances(b, a)]
    p95 = float(np.percentile(distances, 95))
    if iou < min_iou:
        reasons.append(f"Whole-roof overlap below {min_iou:.0%}")
    if p95 > max_p95_px:
        reasons.append(f"95th-percentile boundary distance exceeds {max_p95_px:g} native pixels")
    if len(a.interiors) != len(b.interiors):
        reasons.append("Reviewers disagree on a roof opening")
    # Outlines may use the crop extent or the centre of its last image pixel.
    frame = box(0, 0, width, height).boundary
    if min(width, height) > 1:
        frame = frame.union(box(0, 0, width - 1, height - 1).boundary)
    if any(roof.exterior.intersection(frame).length >= 2 for roof in (a, b)):
        reasons.append("Outline follows the image edge. Inspect a wider view to distinguish adjoining roofs.")
    return {"iou": iou, "p95Px": p95, "p95M": p95 * meters_per_pixel,
            "routeToAstra": bool(reasons), "reasons": reasons}


def review(manifest):
    doc = json.loads(manifest.read_bytes())
    first, second = (load_bound(manifest.parent, doc[key]) for key in ("first", "second"))
    cases = doc["cases"]
    thresholds = doc.get("thresholds", {})
    if set(first) - cases.keys() or set(second) - cases.keys():
        raise ValueError("Unexpected site in frozen review")
    result = {}
    for key, case in cases.items():
        digest = case["cropSha256"]
        if (len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest)
                or any(doc[side]["cropSha256"].get(key) != digest for side in ("first", "second"))):
            raise ValueError(f"Reviewers did not receive the same original crop at {key}")
        for record in (first.get(key) or {}, second.get(key) or {}):
            if record.get("cropSha", digest) != digest:
                raise ValueError(f"Submitted outline points to a different crop at {key}")
        result[key] = compare(first.get(key), second.get(key), width=case["width"],
                              height=case["height"], meters_per_pixel=case["metersPerPixel"],
                              evidence_flags=case["evidenceFlags"], min_iou=thresholds.get("minIoU", 0.90),
                              max_p95_px=thresholds.get("maxP95Px", 3))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(json.dumps(review(parser.parse_args().manifest), indent=2, allow_nan=False))
