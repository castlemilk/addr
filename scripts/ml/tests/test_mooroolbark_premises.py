import copy

from scripts.ml import fieldwork_review as fw
from scripts.ml.mooroolbark_premises import Premise, dominant_pair, members
from shapely.geometry import MultiPolygon, box


def test_shared_members_follow_substantial_distinct_ground_titles():
    roof = box(0, 0, 20, 12)
    left, right = box(0, 0, 10, 12), box(10, 0, 20, 12)
    frame = roof.buffer(100)
    sites = [
        Premise(11, 1, left, True),
        Premise(12, 2, right, True),
        Premise(13, 3, box(19.8, 0, 30, 12), True),
    ]
    assert {p for p, _, _ in members(roof, roof, sites[:2], frame, 1, lambda *_: False)} == {11, 12}
    # The sliver is insufficient to make its own address a member.
    assert 13 not in {p for p, _, _ in members(roof, roof, sites, frame, 1, lambda *_: False)}
    stacked = [*sites[:2], Premise(14, 1, left, False)]
    assert {p for p, _, _ in members(roof, roof, stacked, frame, 1, lambda *_: False)} == {12}
    parent = [*sites[:2], Premise(15, 9, roof.buffer(1), False)]
    assert not members(roof, roof, parent, frame, 1, lambda *_: False)
    assert {
        p for p, _, _ in members(roof, roof, parent, frame, 1, lambda child, owner: owner == 9)
    } == {11, 12}
    assert not members(
        MultiPolygon([left, box(30, 0, 40, 12)]), roof, sites, frame, 1, lambda *_: False
    )


def test_selects_source_pair_by_covered_area_and_abstains_on_competing_sections():
    part = box(0, 0, 10, 10)
    one = [("whole", part)]
    sliver = [("edge", box(9.9, 0, 15, 10)), *one]
    assert dominant_pair(part, sliver, one) == ("whole", "whole")
    assert dominant_pair(part, one, sliver) == ("whole", "whole")
    assert (
        dominant_pair(part, [("half", box(0, 0, 5, 10)), ("other", box(5, 0, 10, 10))], one) is None
    )


def test_commercial_review_keeps_human_property_verdict_and_edited_geometry_separate():
    meta = {
        "kind": "review-proposal",
        "set": fw.COMMERCIAL_SET,
        "family": fw.COMMERCIAL_FAMILY,
        "targetIds": ["new-1"],
        "pfi": 1,
        "propertyId": "VIC:11",
        "sceneId": "scene",
        "roofGroup": "group",
        "proposalId": "frozen",
        "scope": "roof-covered portion of the property",
        "crop": {"x0": 2, "y0": 5, "width": 100, "height": 100},
    }
    mark = {
        "id": "new-1",
        "geometry": {"coordinates": [[[0, 0], [0.5, 0], [0.5, 0.5], [0, 0]]]},
        "properties": {"addr": {}},
    }
    item = {
        "id": "one",
        "revision": 1,
        "metadata": {"addr": meta},
        "status": "unreviewed",
        "annotations": [mark],
        "notes": "",
    }
    reviewed = copy.deepcopy(item)
    reviewed.update(status="approved", revision=2)

    def result():
        return fw.read_item(reviewed, {"document": item}, {"changeActors": ["workspace"]})[0]

    assert result()["word"] == "right" and result()["pfi"] == 1 and not result()["trainingEligible"]
    assert not result()["allTargetGeometryChecked"]
    reviewed["annotations"][0]["properties"]["addr"]["overrides"] = {"status": "confirmed", "geometry_reviewed": True}
    assert result()["allTargetGeometryChecked"] and result()["checkedTargetIds"] == ["new-1"]
    assert not result()["trainingEligible"]
    base_second = dict(copy.deepcopy(mark), id="new-2")
    item["annotations"].append(base_second)
    reviewed["annotations"].append(copy.deepcopy(base_second))
    item["metadata"]["addr"]["targetIds"].append("new-2")
    reviewed["metadata"]["addr"]["targetIds"].append("new-2")
    assert not result()["allTargetGeometryChecked"] and result()["checkedTargetIds"] == ["new-1"]
    reviewed["annotations"][1]["properties"]["addr"]["overrides"] = {"status": "confirmed", "geometry_reviewed": True}
    assert result()["allTargetGeometryChecked"]
    reviewed["annotations"][1]["properties"]["addr"]["overrides"]["review_issues"] = ["occluded"]
    assert not result()["allTargetGeometryChecked"]
    reviewed["annotations"][0]["geometry"]["coordinates"][0][1][0] = 0.6
    assert result()["word"] is None and result()["conflict"]
    assert result()["targetFeedback"]["new-1"]["editedRingFrame"][0][1] == [62, 5]
    reviewed["metadata"]["addr"]["propertyId"] = "different"
    assert "unread" in result() and "word" in result() and result()["word"] is None
    assert "unread" in fw.read_item(reviewed, {"document": item}, {"changeActors": ["agent:fieldwork:ai"]})[0]
