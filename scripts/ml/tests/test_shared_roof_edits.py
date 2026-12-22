import json

import pytest
from shapely.geometry import box, mapping

from scripts.ml import fieldwork_review as fw
from scripts.ml.experiments.roof_benchmark.shared_roof_edits import compare


def test_only_a_source_bound_human_redraw_counts_towards_whole_roof_accuracy(tmp_path):
    project, origin = fw.DEFAULT_PROJECT, "http://localhost:8080"
    meta = {
        "kind": "review-proposal", "family": fw.COMMERCIAL_PHYSICAL_FAMILY, "set": "batch",
        "unitPfis": [1, 2], "trainingEligible": False, "scope": "whole roof", "roofGroup": "g",
        "sceneId": "scene", "proposalId": "proposal", "targetIds": ["roof"],
        "base": {"imageSha256": "image", "modelSignature": "frame"},
        "crop": {"x0": 10, "y0": 20, "width": 100, "height": 100, "sourceWidth": 200, "sourceHeight": 200},
    }
    doc = {
        "id": "site", "projectId": project, "revision": 1, "adapter": "addr-scene",
        "metadata": {"addr": meta}, "tags": ["commercial-roof", "physical-roof"],
        "annotations": [{"id": "roof", "geometry": mapping(box(0, 0, 0.4, 0.4))}],
    }
    receipt = {"document": doc, "itemId": "site", "origin": origin, "projectId": project,
               "revision": 1, "family": meta["family"]}
    (tmp_path / "site.json").write_text(json.dumps(receipt))
    published = {"ring": list(box(10, 20, 50, 60).exterior.coords)}
    redraw = list(box(10, 20, 40, 60).exterior.coords)
    case = {"item": "site", "address": "address", "proposalId": "proposal", "sourceImage": "image",
            "sourceModel": "frame", "metresPerPixel": 0.25,
            "sourcePixelTraces": {"published": published, "withheldByTerra": {"ring": []}}}
    batch = {"project": project, "origin": origin, "wholeRoofs": [case]}
    base = {"origin": origin, "projectId": project, "cursor": "8"}
    inv = {**base, "physicalRoofItems": [{"itemId": "site", "proposalId": "proposal",
                                          "revision": 4, "receiptRevision": 1}]}
    decisions = {**base, "decisions": []}
    assert compare(batch, decisions, inv, tmp_path)["meanOnEditedRoofs"] is None
    event = {"source": "human:fieldwork", "origin": origin, "projectId": project, "pullCursor": "8",
             "actor": "workspace", "changeActors": ["workspace"], "humanRevision": 3, "revision": 4,
             "itemId": "site"}
    feedback = {"itemId": "site", "family": meta["family"], "fieldwork": event,
                "checkedTargetIds": ["roof"], "allTargetGeometryChecked": True, "itemStatus": "in_review",
                "targetFeedback": {"roof": {"status": "confirmed"}},
                **{k: meta[k] for k in ("sceneId", "scope", "roofGroup", "proposalId", "unitPfis")}}
    decisions["decisions"].append(feedback)
    result = compare(batch, decisions, inv, tmp_path)
    assert result["humanEdited"] == 0
    assert result["sites"][0]["status"] == "human confirmed the existing outline"
    feedback["targetFeedback"]["roof"].update(geometry=True, editedRingFrame=[redraw])
    result = compare(batch, decisions, inv, tmp_path)
    assert result["humanEdited"] == 1
    assert result["meanOnEditedRoofs"]["published"]["iou"] == pytest.approx(0.75)
    assert result["meanOnEditedRoofs"]["withheldByTerra"] == {"iou": 0.0, "boundary_f": 0.0}
    event["actor"] = "agent:fieldwork:codex"
    assert compare(batch, decisions, inv, tmp_path)["humanEdited"] == 0
    case["sourceImage"] = "another-image"
    with pytest.raises(ValueError, match="source mismatch"):
        compare(batch, decisions, inv, tmp_path)
