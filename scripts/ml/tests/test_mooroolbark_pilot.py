from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scripts.ml import fieldwork_review as fw
from scripts.ml.mooroolbark_pilot_audit import boundary_agreement, reviewed_eave, score
from scripts.ml.mooroolbark_roof_inference import infer
from scripts.ml.mooroolbark_roof_matcher import Cadastre, Mask, choose, resolve_shared
from scripts.ml.roof_match_ranker import FEATURES, VERSION, candidate_rows, predict, train
from shapely.geometry import Point, box, mapping, shape


def parcel(pid, spi, extent, *, accessory=False, level="G"):
    return {
        "geometry": mapping(extent),
        "properties": {
            "parcel_pfi": pid,
            "parcel_spi": spi,
            "parcel_status": "A",
            "parv_z_level": level,
            "parcel_road": "N",
            "parcel_accessory_lot": "Y" if accessory else "N",
        },
    }


def site(pid, geom, group=False):
    return {
        "geometry": mapping(geom),
        "properties": {
            "prop_pfi": pid,
            "propv_z_level": "G",
            "prop_property_type": "G" if group else "O",
        },
    }


def test_ground_lots_separate_parent_access_unit_and_accessory_with_same_display_address():
    ground, access, garage = box(0, 0, 10, 10), box(10, 0, 12, 10), box(15, 0, 21, 4)
    snap = {
        "properties": [site(1, ground, True), site(2, access), site(3, ground.union(garage))],
        "parcels": [
            parcel(11, "4\\RP1", ground),
            parcel(12, "CM1\\RP1", access),
            parcel(13, "8\\RP1", garage, accessory=True),
        ],
        "links": [(1, 11), (2, 12), (3, 11), (3, 13)],
    }
    c = Cadastre(snap, {1: {101}, 2: {102}, 3: {103}})
    assert c.site(1)[0] == "group_property"
    assert c.site(2)[0] == "common_access"
    relation, permitted, lots = c.site(3)
    assert relation == "individual_lot" and permitted.equals(ground) and len(lots) == 2
    snap["contextProperties"] = [site(4, ground)]
    snap["links"].append((4, 11))
    assert (
        Cadastre(snap, {1: {101}, 2: {102}, 3: {103}, 4: {104}}).site(3)[0]
        == "shared_address_identity"
    )


def test_two_lots_levels_and_public_park_need_review():
    g = box(0, 0, 10, 10)
    snap = {
        "properties": [site(1, g)],
        "parcels": [parcel(1, "1\\LP1", g)],
        "links": [(1, 1)],
        "openSpace": [{"geometry": mapping(g)}],
    }
    assert Cadastre(snap, {1: {1}}).site(1)[0] == "public_open_space_check"
    snap["openSpace"] = []
    snap["parcels"].append(parcel(2, "2\\LP1", g))
    snap["links"].append((1, 2))
    assert Cadastre(snap, {1: {1}}).site(1)[0] == "multiple_lots"
    snap["parcels"][0]["properties"]["parv_z_level"] = "1"
    assert Cadastre(snap, {1: {1}}).site(1)[0] == "parcel_unresolved"


def test_one_embedding_for_both_prompts_and_preserve_courtyard():
    calls = []
    mask = np.zeros((90, 90), dtype=bool)
    mask[10:80, 10:80] = True
    mask[25:60, 25:60] = False

    class Segmenter:
        def encode_image(self, image):
            calls.append("encode")
            return 123

        def proposals(self, features, prompt, size, **kwargs):
            assert features == 123 and size == (90, 90)
            calls.append(prompt)
            return [SimpleNamespace(mask=mask, score=0.8)]

    result = infer(Image.new("RGB", (90, 90)), Segmenter())
    assert calls == ["encode", "house", "building roof"]
    assert len(result) == 2
    assert all(len(shape(row["geometry"]).interiors) == 1 and not row["cut"] for row in result)


def roof(g, key, prompt="house", cut=False):
    return Mask(g, 0.9, prompt, key, cut)


def test_contained_house_wins_but_clipped_crossing_and_competing_roofs_abstain():
    ground, main, second = box(0, 0, 40, 30), box(5, 5, 18, 18), box(24, 5, 33, 15)
    same = [roof(main, "h"), roof(main, "r", "building roof")]
    route, pick, votes = choose(ground, same, [], [], 1.0)
    assert route == "corroborated_draft" and pick.key == "h" and votes["prompt_agreement"] == 1
    assert (
        choose(
            ground, same + [roof(second, "s"), roof(second, "rs", "building roof")], [], [], 1.0
        )[0]
        == "competing_roofs"
    )
    assert choose(ground, [roof(main, "h", cut=True)], [], [], 1.0)[0] == "no_supported_mask"
    crossing = box(34, 10, 47, 20)
    assert (
        choose(ground, [roof(crossing, "h"), roof(crossing, "r", "building roof")], [], [], 1.0)[0]
        == "crosses_lot"
    )


def test_shared_footprint_cannot_be_claimed_exclusively_on_two_captures():
    rows = [
        {"address_pfi": i, "geometry": mapping(g), "physical_roof_id": "capture/" + str(i)}
        for i, g in [(1, box(0, 0, 10, 10)), (2, box(0.5, 0, 10.5, 10)), (3, box(20, 20, 30, 30))]
    ]
    resolve_shared(rows)
    assert rows[0]["overlapping_address_pfis"] == [2] and rows[1]["overlapping_address_pfis"] == [1]
    assert rows[0]["geometry"] is None and rows[0]["shared_candidate_id"] == "capture/1"
    assert rows[2]["geometry"] is not None


def test_candidate_head_uses_real_point_ignores_cut_masks_and_blocks_test_labels():
    m = roof(box(0, 0, 10, 10), "near")
    rows = candidate_rows(
        [m, roof(box(200, 200, 210, 210), "far"), roof(box(1, 1, 10, 10), "cut", cut=True)],
        Point(12, 5),
        0.5,
    )
    assert len(rows) == 1 and rows[0][1][2] == 1
    weights = {
        "version": VERSION,
        "features": list(FEATURES),
        "mean": [0] * 8,
        "scale": [1] * 8,
        "coef": [1] + [0] * 7,
        "intercept": 0.1,
    }
    assert predict(rows[0][1], weights) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Only development"):
        train([{"split": "test"}], None, {}, {})


def test_blind_scoring_accepts_only_bound_reviewed_new_geometry_and_holes(tmp_path):
    case = {
        "pfi": 1,
        "property": "VIC:1",
        "scene": "image",
        "frame": "full",
        "crop": [20, 30, 100, 50],
        "crop_sha256": "crop",
    }
    project = fw.DEFAULT_PROJECT
    dims = {"x0": 20, "y0": 30, "width": 100, "height": 50, "sourceImageSha256": "full"}
    meta = {
        "pfi": 1,
        "propertyId": "VIC:1",
        "sceneId": "image",
        "crop": dims,
        "worklist": "independent-roof-audit",
        "targetIds": [],
    }
    g = box(0.2, 0.2, 0.8, 0.8).difference(box(0.4, 0.4, 0.6, 0.6))
    mark = {
        "labelId": project + "-proposed",
        "geometry": mapping(g),
        "properties": {"addr": {"geometry_reviewed": True, "status": "confirmed"}},
    }
    entry = {
        "document": {
            "projectId": project,
            "metadata": {"addr": meta},
            "source": {"image": {"sha256": "crop"}},
            "annotations": [mark],
        },
        "fieldwork": {"humanRevision": 3, "actor": "human:fieldwork:test"},
        "originalRoofs": [],
        "lastEventMatches": True,
    }
    state, geometry = reviewed_eave(case, entry, project)
    assert (
        state == "confirmed_main_roof"
        and geometry.area == pytest.approx(1600)
        and len(geometry.interiors) == 1
    )
    entry["fieldwork"]["actor"] = "agent:fieldwork:astra"
    assert reviewed_eave(case, entry, project)[1] is None
    entry["document"]["source"]["image"]["sha256"] = "other"
    assert reviewed_eave(case, entry, project)[0] == "different_source_or_task"
    path = tmp_path / "audit-wrong.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        score(path, tmp_path / "pull.json", tmp_path / "out.json")


def test_eave_score_uses_both_pixel_axes_and_counts_abstention_and_extra_area():
    reference = box(0, 0, 10, 10).difference(box(2, 2, 4, 4))
    axes = [[0, 0.2], [-0.4, 0]]
    exact = boundary_agreement(reference, reference, axes)
    assert exact["f1_within_0_5m"] == 1 and exact["p90_error_m"] == pytest.approx(0)
    absent = boundary_agreement(None, reference, axes)
    assert absent["missed_m2"] == pytest.approx(96 * 0.08)
    assert absent["mean_error_m"] is None and absent["f1_within_0_5m"] == 0
    extra = boundary_agreement(reference.union(box(12, 12, 14, 14)), reference, axes)
    assert extra["extra_m2"] == pytest.approx(4 * 0.08) and 0 < extra["f1_within_0_5m"] < 1
