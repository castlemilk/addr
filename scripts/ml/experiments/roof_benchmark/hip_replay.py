"""Run a label-free hip proposal and freeze its earlier graph, new graph and source receipts."""

import argparse
import json
from pathlib import Path

from PIL import Image
from shapely.geometry import Polygon

from ...scene_experiment import digest
from . import hip_detector, hip_end_caps, roof_graph_review, roof_network_fit
from .pilot_line_replay import freeze


def predict(baseline, image, out, version="v2", evidence=None):
    doc = json.loads(baseline.read_bytes())
    if digest(image) != doc["sourceSha256"]:
        raise ValueError("Original photograph differs from the frozen graph")
    eave = Polygon(doc["eave"]["ring"], doc["eave"].get("holes", []))
    algorithm = {"v1": hip_detector, "v2": hip_end_caps, "v3": roof_graph_review}[version]
    with Image.open(image) as photo:
        review = algorithm.propose(photo, eave, doc["lines"], doc["gsd"])
        if version == "v3":
            fitted = roof_network_fit.fit(photo, eave, doc["lines"], doc["gsd"])
    if evidence is not None:
        if version != "v3":
            raise ValueError("Cross-view evidence requires v3")
        packet = json.loads(evidence.read_bytes())
        review = roof_graph_review.apply_gable_observation(review, packet, doc["sourceSha256"])
    result = {
        "sourceSha256": doc["sourceSha256"],
        "sourceFullSha256": doc["sourceFullSha256"],
        "sourceCrop": doc["sourceCrop"],
        "frame": doc["frame"],
        "gsd": doc["gsd"],
        "frozenInputSha256": digest(baseline),
        "detectorSha256": digest(Path(algorithm.__file__)),
        "version": review["version"],
        "eligibleCorners": review["eligibleCorners"],
        "status": review["status"],
        "baseline": {"eave": doc["eave"], "lines": doc["lines"]},
        "candidate": {"eave": doc["eave"], "lines": doc["lines"] + review["candidates"]},
        "addedHips": review["candidates"],
    }
    if version in ("v2", "v3"):
        alternatives = review["reviewAlternatives"]
        result.update(
            cornerDetectorSha256=digest(Path(hip_detector.__file__)),
            reviewAlternatives=alternatives,
            ends=review["ends"],
            withheldCorners=review["withheldCorners"],
            candidateWithReviewAlternatives={
                "eave": doc["eave"],
                "lines": result["candidate"]["lines"] + alternatives,
            },
        )
    if version == "v3":
        result.update(
            reviewNetwork=fitted,
            networkFitSha256=digest(Path(roof_network_fit.__file__)),
            junctions=review["junctions"],
            networkConflicts=review["networkConflicts"],
            endDetectorSha256=digest(Path(hip_end_caps.__file__)),
            contextDecisions=review["contextDecisions"],
            evidenceSha256=digest(evidence) if evidence is not None else None,
        )
    return freeze(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=("v1", "v2", "v3"), default="v2")
    parser.add_argument(
        "--evidence", type=Path, help="Address-bound plan OCR and an inspected exterior end"
    )
    args = parser.parse_args()
    print(predict(args.baseline, args.image, args.out, args.version, args.evidence))
