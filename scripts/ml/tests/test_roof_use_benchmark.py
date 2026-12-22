import json
from collections import Counter
from itertools import combinations
from math import dist

import numpy as np
import pytest
from scripts.ml.experiments.roof_benchmark import cases, city_context, surface
from scripts.ml.experiments.roof_benchmark.detect import dual_prompt
from scripts.ml.experiments.roof_benchmark.use import predict, prepare_head
from shapely.geometry import Point, Polygon, box, shape


def test_frozen_sites_are_disjoint_and_geographically_held_out():
    manifest = json.loads(cases.MANIFEST.read_text())
    rows = manifest["cases"]
    ids = {r["property_id"] for r in rows}
    assert len(rows) == len(ids) == 44
    assert Counter(r["use"] for r in rows if r["split"] == "test") == dict.fromkeys(
        cases.CLASSES, 4
    )
    assert min(dist(a["anchor_mga55"], b["anchor_mga55"]) for a, b in combinations(rows, 2)) >= 205
    assert not {r["group"] for r in rows if r["split"] == "test"} & {
        r["group"] for r in rows if r["split"] == "development"
    }
    context = json.loads(city_context.CONTEXT.read_text())
    assert set(context["excluded_groups"]) == {r["group"] for r in rows}
    assert context["cases"].keys() == {r["id"] for r in rows}


@pytest.mark.parametrize(("sign", "expected"), [(-1, "ridge"), (1, "valley")])
def test_height_folds_and_withheld_blocks(sign, expected):
    gsd = 0.2
    x, y = surface.grid(100, gsd)
    roof = box(-7, -6, 7, 6)
    heights = 14 + sign * 0.4 * abs(x)
    output = surface.extract(heights, roof, gsd)
    kinds = Counter(f["kind"] for f in output["features"])
    assert kinds["face"] == 2 and kinds[expected] >= 1
    assert kinds["valley" if expected == "ridge" else "ridge"] == 0
    assert bool(kinds["apex"]) == (expected == "ridge")
    for f in output["features"]:
        if f["kind"] == expected:
            assert max(abs(p[0]) for p in shape(f["geometry"]).coords) < 0.08
    changed = heights.copy()
    changed[surface.check_blocks(100, gsd)] += 20
    assert surface.extract(changed, roof, gsd) == output
    scores = surface.compared_heights(output, output, heights, roof, gsd)
    assert scores["dsm_mae_m"] < 0.03 and scores["paired_pixels"] > 0


def test_flat_roof_and_courtyard_do_not_invent_a_crest():
    roof = Polygon([(-9, -9), (-9, 9), (9, 9), (9, -9)], [[(-2, -2), (-2, 2), (2, 2), (2, -2)]])
    output = surface.extract(np.full((100, 100), 12.0), roof, 0.2)
    assert [f["kind"] for f in output["features"]] == ["face"]
    assert not shape(output["features"][0]["geometry"]).covers(Point(0, 0))


def test_only_close_independent_school_point_overrides():
    rng = np.random.default_rng(20)
    features = [
        {
            "shape": [i, i + 1],
            "roof": rng.normal(size=6).tolist(),
            "context": rng.normal(size=6).tolist(),
        }
        for i in range(10)
    ]
    head = prepare_head(features, list(cases.CLASSES) * 2)
    near = predict(head, features[0], box(-2, -2, 2, 2), [Point(5, 0)])
    far = predict(head, features[0], box(-2, -2, 2, 2), [Point(80, 0)])
    assert near["mapped"] == near["combined"] == "school"
    assert far["mapped"] == far["visual"] == far["combined"]
    assert all(v is None for v in predict(head, None, None, [Point(0, 0)]).values())


def test_building_prompt_can_recover_missing_roof():
    candidate = {"clipped": False, "distance_m": 0}
    assert dual_prompt(None, candidate) == (candidate, "building_fallback")
    assert dual_prompt(None, None)[0] is None


def test_a_subdivision_midway_along_a_level_ridge_is_not_an_apex():
    from shapely.geometry import LineString

    lines = [
        surface.feature("ridge", LineString([(-6, 0), (0, 0)]), heights_m=[7, 7]),
        surface.feature("ridge", LineString([(0, 0), (6, 0)]), heights_m=[7, 7]),
    ]
    assert {tuple(f["geometry"]["coordinates"]) for f in surface.apices(lines)} == {
        (-6.0, 0.0),
        (6.0, 0.0),
    }


def test_a_short_fold_or_a_duplicate_cannot_claim_a_whole_ridge_twice():
    from scripts.ml.experiments.roof_benchmark.reviews import unique_line_matches

    whole = [[0, 0], [12, 0]]
    half = [[0, 0], [6, 0]]
    assert unique_line_matches([whole], [[[0, 0], [1, 0]]]) == 0
    assert unique_line_matches([half, half], [whole]) == 1
    assert unique_line_matches([whole], []) == 0


def test_review_sampling_excludes_the_full_frame_of_older_validation_captures(tmp_path):
    from scripts.ml.experiments.roof_benchmark.fieldwork_batch import isolated_images

    def record(sid, version, lon, tile, split, capture=None):
        im = {
            "scene_id": sid,
            "sha256": capture or version,
            "model_signature": version,
            "width": 80,
            "height": 80,
            "tile_group": tile,
            "split": split,
            "test_tiles_ignored": 0,
        }
        frame = {
            "image_sha256": capture or version,
            "image_width": 80,
            "image_height": 80,
            "centroid": {"lat": -37.8, "lon": lon},
            "pixel_to_meters": [[1, 0], [0, -1], [-40, 40]],
        }
        path = tmp_path / "scenes" / sid / "models" / (version + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(frame))
        return im

    old = record("held", "old", 145.001, "A", "val")
    new = record("held", "new", 145.02, "B", "val")
    moved = record("held", "reprojected", 145.04, "F", "val", capture="old")
    overlapping = record("training", "first", 145.0013, "C", "train")
    overlapping_reprojection = record("overlap-moved", "third", 145.04, "E", "train")
    separate = record("distant", "second", 145.05, "D", "train")
    for ver, records in (("dataset-v1", [old]), ("dataset-v2", [new, moved])):
        path = tmp_path / ver
        path.mkdir()
        (path / "val.json").write_text(json.dumps({"images": records}))
        (path / "test.json").write_text(json.dumps({"images": []}))
    _, frames, reserved = isolated_images(
        {"images": [overlapping, overlapping_reprojection, separate], "annotations": []}, tmp_path, tmp_path / "scenes"
    )
    assert set(frames) == {"distant"}
    assert reserved == 2


def test_review_links_preserve_holes_and_skip_existing_human_geometry():
    from scripts.ml.experiments.roof_benchmark.fieldwork_batch import bound_annotation
    from shapely.geometry import mapping

    ring = [[0, 0], [1, 0], [1, 1], [0, 1]]
    hole = [[0.2, 0.2], [0.2, 0.4], [0.4, 0.4], [0.4, 0.2]]
    g = mapping(Polygon(ring, [hole]))
    data = {
        "id": "roof",
        "properties": {"addr": {"objectId": "roof", "status": "candidate"}},
        "labelId": "mooroolbark-kind-building",
        "geometry": g,
    }
    im = {"scene_id": "s", "sha256": "image", "width": 100, "height": 100}
    doc = {
        "adapter": "addr-scene",
        "projectId": "mooroolbark",
        "status": "in_review",
        "source": {"sceneId": "s", "imageSha256": "image", "width": 100, "height": 100},
        "annotations": [data],
    }
    a = {
        "object_id": "roof",
        "segmentation": [(np.array(ring) * 100).ravel().tolist()],
        "holes": [(np.array(hole) * 100).ravel().tolist()],
    }
    assert bound_annotation(doc, im, a) == g
    data["properties"]["addr"]["geometry_reviewed"] = True
    assert bound_annotation(doc, im, a) is None


def test_edited_fold_and_eave_imply_two_faces_but_dangling_line_does_not():
    from scripts.ml.experiments.roof_benchmark.reviews import face_agreement

    roof = box(-6, -4, 6, 4)
    faces = [box(-6, -4, 0, 4), box(0, -4, 6, 4)]
    score = face_agreement([([[0, -3.9], [0, 3.9]], "ridge")], roof, faces)
    assert score["closed_regions"] == score["matched_at_half_overlap"] == 2
    assert face_agreement([([[0, -2], [0, 2]], "ridge")], roof, faces)["closed_regions"] == 0


def test_cross_scale_needs_a_complete_second_view():
    from scripts.ml.experiments.roof_benchmark.crop import select
    from shapely.geometry import mapping

    roof = {
        "geometry": mapping(box(0, 0, 10, 10)),
        "clipped": False,
        "score": 0.8,
        "distance_m": 0.0,
    }
    building = {**roof, "geometry": mapping(box(0, 0, 20, 20)), "score": 0.9}
    zoom = {**roof, "score": 0.95}
    selected, reason = select(
        {"building": building, "roof": roof, "dual_prompt": roof},
        {"building": {**building, "clipped": True}, "roof": zoom},
    )
    assert reason == "crop_roof" and selected == zoom
