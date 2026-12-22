"""A published successor, changed human status or new image must exclude a stale correction."""

from copy import deepcopy

import pytest
from PIL import Image
from scripts.ml import commercial_outline_corrections as co
from scripts.ml import fieldwork_review as fw


def flagged():
    item = {
        "id": "original",
        "title": "Test shop",
        "status": "unreviewed",
        "annotations": [],
        "adapter": "addr-scene",
        "source": {"image": {"sha256": "original-crop"}},
        "revision": 2,
        "projectId": fw.DEFAULT_PROJECT,
        "metadata": {
            "addr": {
                "family": fw.COMMERCIAL_FAMILY,
                "pfi": 17,
                "trainingEligible": False,
                "base": {"imageSha256": "original-frame", "modelSignature": "original-model"},
                "crop": {"x0": 3, "y0": 4, "width": 7, "height": 8},
            }
        },
    }
    item["agentReviews"] = [
        {
            "id": "flag",
            "reviewer": "codex",
            "source": "agent:fieldwork",
            "decision": "needs_adjustment",
            "subject": deepcopy(fw.agent_review_subject(item)),
            "humanApproval": False,
            "trainingEligible": False,
        }
    ]
    return item


def test_flag_must_be_current_and_have_no_published_child():
    parent = flagged()
    assert co.pending_flags([parent], "codex", {}) == [parent]
    assert co.pending_flags([parent], "codex", {"original": {"child"}}) == []
    changed = deepcopy(parent)
    changed["source"]["image"]["sha256"] = "new-crop"
    assert co.pending_flags([changed], "codex", {}) == []
    parent["status"] = "approved"
    assert co.pending_flags([parent], "codex", {}) == []


def test_scoped_assessments_do_not_replace_the_overall_flag():
    parent = flagged()
    ann = dict(parent["agentReviews"][0], id="mark", annotationId="one", decision="approved")
    parent["agentReviews"].append(ann)
    assert co.decision(parent, "codex")["id"] == "flag"
    spec = {
        "assessmentId": "flag",
        "parentRevision": 2,
        "pfi": 17,
        "imageSha256": "original-frame",
        "modelSignature": "original-model",
        "cropSha256": "original-crop",
    }
    assert co.source_review(parent, spec)["pfi"] == 17
    parent["agentReviews"].append(dict(parent["agentReviews"][0], id="newer", decision="uncertain"))
    with pytest.raises(ValueError, match="flag no longer applies"):
        co.source_review(parent, spec)


def test_detail_is_bound_to_pixel_frame_and_alignment(tmp_path):
    item = flagged()
    photo = tmp_path / "fine.png"
    Image.new("RGB", (14, 16)).save(photo)
    data = {
        "coverage": 1,
        "accepted": True,
        "alignment": {"local": {"accepted": True}, "k": 2},
        "file": photo.name,
        "sha256": fw.sha_file(photo),
        "grid_m": 0.118,
    }
    entry = {
        "pfi": 17,
        "source": "original-frame",
        "crop": [3, 4, 10, 12],
        "sources": {"fine": data},
    }
    image, scale, _ = co.detail_crop(tmp_path, item, entry, "fine")
    assert (image.size, scale) == ((14, 16), 2)
    data["alignment"]["local"]["accepted"] = False
    assert co.detail_crop(tmp_path, item, entry, "fine") is None
    data["alignment"]["local"]["accepted"] = True
    entry["crop"][2] += 1
    with pytest.raises(ValueError, match="another source or crop"):
        co.detail_crop(tmp_path, item, entry, "fine")
