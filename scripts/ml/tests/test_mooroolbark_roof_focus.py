import io

import numpy as np
import pytest
from PIL import Image
from scripts.ml import fieldwork_review as fw
from scripts.ml.mooroolbark_roof_focus import (
    larger_nearer_roof,
    prepare,
    select_focus,
    withdraw_collisions,
)
from scripts.ml.mooroolbark_roof_matcher import Mask
from scripts.ml.roof_review_priority import image_features
from shapely.geometry import Point, box, mapping


def votes(g, prefix, house=0.85, roof=0.82):
    return [Mask(g, house, "house", prefix + "h"), Mask(g, roof, "building roof", prefix + "r")]


def test_unresolved_roof_needs_independent_scale_map_or_strong_local_point():
    land = box(0, 0, 100, 100)
    g = box(20, 20, 50, 50)
    distant = Point(2, 2)
    on = Point(25, 25)
    chosen, ev = select_focus(land, distant, votes(g, "close"), votes(g, "full"), [], 0.25)
    assert chosen.geometry.equals(g) and ev["full_scene_iou"] == 1
    assert select_focus(land, distant, votes(g, "close"), [], [], 0.25)[0] is None
    assert select_focus(land, on, votes(g, "close"), [], [], 0.25)[0] is not None
    assert select_focus(land, on, votes(g, "close", house=0.68, roof=0.7), [], [], 0.25)[0] is None


def test_crop_cannot_claim_one_side_of_a_wider_shared_roof():
    lot = box(0, 0, 55, 100)
    part = box(10, 10, 50, 60)
    shared = box(10, 10, 90, 60)
    chosen, ev = select_focus(
        lot, Point(35, 35), votes(part, "part"), votes(shared, "whole"), [part], 0.25
    )
    assert chosen is None and ev["reason"] == "wider_shared_envelope"


def test_competing_dwelling_at_point_holds_and_separate_one_needs_wider_support():
    g = box(10, 10, 40, 40)
    rival = box(42, 10, 63, 35)
    lot = box(0, 0, 100, 100)
    pairs = votes(g, "h") + votes(rival, "b")
    assert select_focus(lot, Point(40, 22), pairs, pairs, [], 1)[0] is None
    assert select_focus(lot, Point(18, 25), pairs, pairs, [], 1)[0].geometry.equals(g)
    assert select_focus(lot, Point(18, 25), pairs, [], [], 1)[0] is None


def test_duplicate_across_images_preserves_existing_custody_and_withdraws_new_conflicts():
    def row(pfi, g, decision):
        return {
            "address_pfi": pfi,
            "decision": decision,
            "geometry": mapping(g),
            "source": "sam",
            "physical_roof_id": str(pfi),
            "focus": {"prior_decision": "crosses_lot"},
        }

    g = box(1, 1, 10, 10)
    h = box(25, 25, 36, 36)
    old = row(1, g, "retain_two_source")
    rows = [
        old,
        row(2, g, "native_focus_draft"),
        row(3, h, "native_focus_draft"),
        row(4, h, "native_focus_draft"),
    ]
    withdraw_collisions(rows)
    assert old["geometry"] == mapping(g) and old["decision"] == "retain_two_source"
    assert all(r["geometry"] is None and r["decision"] == "crosses_lot" for r in rows[1:])
    assert rows[2]["focus"]["overlapping_address_pfis"] == [4]


def test_review_guard_requires_two_votes_on_a_larger_nearer_same_lot_roof():
    lot = box(0, 0, 100, 35)
    small = box(50, 10, 66, 25)
    front = box(8, 4, 34, 30)
    pin = Point(0, 20)
    pair = votes(front, "front", house=0.61, roof=0.51)
    alt, ev = larger_nearer_roof(small, lot, pin, pair, [], 1.0)
    assert alt.geometry.equals(front) and ev["alternative_distance_m"] < ev["selected_distance_m"]
    assert larger_nearer_roof(small, lot, pin, pair[:1], [], 1.0) is None
    assert larger_nearer_roof(small, lot, pin, pair, [small], 1.0) is None
    assert larger_nearer_roof(small, box(27, 0, 100, 35), pin, pair, [], 1.0) is None


def test_blank_source_and_rings_at_the_border_produce_finite_priority_features():
    def mark(label, g):
        return {"labelId": fw.DEFAULT_PROJECT + "-" + label, "geometry": mapping(g)}

    doc = {
        "source": {"width": 24, "height": 24},
        "annotations": [
            mark("proposed", box(0, 0, 1, 1)),
            mark("current", box(0.1, 0.1, 0.9, 0.9)),
        ],
    }
    data = io.BytesIO()
    Image.new("RGB", (24, 24)).save(data, format="PNG")
    assert np.allclose(image_features(doc, data.getvalue(), 0.2), [2.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="resolution"):
        image_features(doc, data.getvalue(), 0)


def test_prepare_does_not_accept_a_padded_crop_or_a_missing_original(tmp_path):
    src = tmp_path / "photo.png"
    Image.new("RGB", (60, 60)).save(src)
    sha = fw.sha_file(src)
    row = {
        "address_pfi": "42",
        "original_photo": str(src),
        "original_sha256": sha,
        "crop_x": "1",
        "crop_y": "0",
        "crop_width": "60",
        "crop_height": "60",
    }
    earlier = {
        "decision": "crosses_lot",
        "relation": "individual_lot",
        "geometry": None,
        "photo": sha,
    }
    with pytest.raises(ValueError, match="native crop"):
        prepare([(row, earlier)], tmp_path / "run")
    assert not (tmp_path / "run/frames.json").exists()
    assert prepare([(row, {**earlier, "relation": "common_access"})], tmp_path / "run") == {}
