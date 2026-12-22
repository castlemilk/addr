import copy
import json

import pytest
from scripts.ml import fieldwork_review as fw
from scripts.ml.mooroolbark_pilot_audit import reviewed_eave, score
from shapely.geometry import box, mapping

PROJECT = fw.DEFAULT_PROJECT


def audited_site(pfi, word=None):
    key = f"residential-roof-{pfi}"
    case = {
        "pfi": pfi,
        "batch": 1,
        "scene": "s",
        "property": f"VIC:{pfi}",
        "crop": [0, 0, 100, 100],
        "frame": "full",
        "crop_sha256": "crop",
        "pixel_axes_m": [[0.2, 0], [0, -0.2]],
        "earlier": None,
        "matcher": None,
    }
    meta = {
        "pfi": pfi,
        "propertyId": case["property"],
        "sceneId": "s",
        "worklist": "independent-roof-audit",
        "targetIds": [],
        "crop": dict(x0=0, y0=0, width=100, height=100, sourceImageSha256="full"),
    }
    doc = {
        "id": key,
        "projectId": PROJECT,
        "source": {"image": {"sha256": "crop"}},
        "metadata": {"addr": meta},
        "annotations": [],
        "status": "approved",
        "notes": "Roof audit = " + word if word else "",
    }
    event = {
        "source": "human:fieldwork",
        "origin": fw.DEFAULT_REMOTE_URL,
        "projectId": PROJECT,
        "revision": 3,
        "humanRevision": 2,
        "actor": "user:abc",
        "changeActors": ["user:abc"],
        "itemId": key,
    }
    entry = {
        "itemId": key,
        "originalRoofs": [],
        "originalItemNotes": "Review the site.",
        "receiptRevision": 1,
        "lastEventMatches": True,
        "document": doc,
        "fieldwork": event,
    }
    return key, case, entry


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("no dwelling on open land", "confirmed_no_individual_dwelling"),
        ("no dwelling on reserve", "confirmed_no_individual_dwelling"),
        ("common access only", "confirmed_no_individual_dwelling"),
        ("shared allocation unresolved", "human_unresolved"),
        ("insufficient evidence", "human_unresolved"),
        ("unrecognised", "scope_check"),
    ],
)
def test_negative_audit_requires_explicit_human_outcome(word, expected):
    _, case, item = audited_site(1, word)
    assert reviewed_eave(case, item, PROJECT) == (expected, None)
    item["document"]["notes"] = "Common property is a possibility for this reserve."
    assert reviewed_eave(case, item, PROJECT) == ("scope_check", None)


def test_negative_audit_requires_current_human_authorship_and_resolution():
    _, case, item = audited_site(1, "common access only")
    for field, value in [
        ("actor", "agent:fieldwork:a"),
        ("changeActors", ["imported:machine", "user:abc"]),
        ("humanRevision", 1),
    ]:
        altered = copy.deepcopy(item)
        altered["fieldwork"][field] = value
        assert reviewed_eave(case, altered, PROJECT)[0] not in (
            "confirmed_no_individual_dwelling",
            "confirmed_main_roof",
        )
    for revision in (None, 0, "1"):
        altered = dict(item, receiptRevision=revision)
        assert reviewed_eave(case, altered, PROJECT)[0] == "outcome_provenance_check"
    item["originalItemNotes"] = item["document"]["notes"]
    assert reviewed_eave(case, item, PROJECT)[0] == "outcome_provenance_check"
    item["originalItemNotes"] = "Neutral original"
    item["document"]["status"] = "unreviewed"
    assert reviewed_eave(case, item, PROJECT)[0] == "awaiting_confirmation"
    item["document"]["status"] = "approved"
    item["document"]["annotations"] = [{"labelId": PROJECT + "-proposed"}]
    assert reviewed_eave(case, item, PROJECT)[0] == "scope_check"
    item["document"]["annotations"] = []
    item["document"]["notes"] += "\nRoof audit = insufficient evidence"
    assert reviewed_eave(case, item, PROJECT)[0] == "scope_check"


def test_false_assignments_and_confirmed_positives_use_distinct_denominators(tmp_path):
    records = [
        audited_site(1, "common access only"),
        audited_site(2),
        audited_site(3, "insufficient evidence"),
    ]
    _, negative, _ = records[0]
    negative["earlier"] = mapping(box(10, 10, 20, 20))
    _, positive, entry = records[1]
    positive["earlier"] = mapping(box(70, 70, 90, 90))
    positive["matcher"] = mapping(box(10, 10, 30, 30))
    entry["document"]["annotations"] = [
        {
            "labelId": PROJECT + "-proposed",
            "geometry": mapping(box(0.1, 0.1, 0.3, 0.3)),
            "properties": {"addr": {"geometry_reviewed": True, "status": "confirmed"}},
        }
    ]
    ledger = {"version": 1, "cases": {k: c for k, c, _ in records}}
    raw = fw.canonical(ledger)
    path = tmp_path / ("audit-" + fw.sha256(raw) + ".json")
    path.write_bytes(raw)
    pull = tmp_path / "pull.json"
    pull.write_text(
        json.dumps(
            {
                "projectId": PROJECT,
                "origin": fw.DEFAULT_REMOTE_URL,
                "cursor": "9",
                "roofs": [d for _, _, d in records],
            }
        )
    )
    result = score(path, pull, tmp_path / "result.json")
    assert result["mean_iou"] == {"earlier": 0, "matcher": 1}
    old = result["assignment_evaluation"]["earlier"]
    new = result["assignment_evaluation"]["matcher"]
    assert old["counts"] == {"assigned_on_no_dwelling": 1, "disjoint_from_dwelling": 1}
    assert new["counts"] == {"correctly_withheld": 1, "matched_dwelling_at_50": 1}
    assert new["adjudicated"] == 2 and new["correct_or_withheld_at_50"] == 1
    assert (
        old["false_assignment_rate_on_no_dwelling"] == 1
        and result["states"]["human_unresolved"] == 1
    )
