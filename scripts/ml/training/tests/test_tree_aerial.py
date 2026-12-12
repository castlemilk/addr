"""The aerial evaluation must not know its held-out locations while training."""

import json

import numpy as np
import pytest
from scripts.ml.tiles import tile_xy_to_lonlat
from scripts.ml.training import check_tree_aerial as check
from scripts.ml.training import tree_aerial as model
from scripts.ml.training import tree_height_data as data


def test_inputs_exclude_the_entire_new_northern_area(tmp_path):
    assert model.north("z17:118441:80402")
    assert model.north("z17:118448:80407")
    assert not model.north("z17:118449:80407")
    assert not model.north("z17:118448:80408")
    with pytest.raises(ValueError, match="Forbidden"):
        model.inputs(None, None, None, None, "east")
    # Even an older native training cell cannot leak into this new fit.
    record = {"ufi": "held", "cell": "z17:118442:80406"}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            data, "part", lambda folder, manifest, split: [record] if split == "train" else []
        )
        path = tmp_path / "train.jsonl"
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="leak"):
            check.targets(tmp_path, {}, tmp_path, {"inputs": {"train": {"sha256": data.sha(path)}}})


def test_image_is_centred_on_outline_and_never_on_historical_match():
    centre = dict(zip(("lon", "lat"), tile_xy_to_lonlat(118442.5, 80406.5, 17), strict=True))

    class Archive:
        def window(self, lon, lat):
            assert lon == centre["lon"] and lat == centre["lat"]
            return np.full((65, 65, 3), 80, np.uint8)

    row = {
        "scene": "scene",
        "id": "1",
        "prior": 8,
        "centre": centre,
        "referenceId": "test",
        "others": 6,
        "scale": 0.8,
        "inputs": {"radius": 5, "neighbours": 4, "sum_r2": 32},
    }
    report = {"radiusRange": [1, 9], "columns": {"geometry": 3, "aerial": 51}}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model, "infer", lambda pack, x: x[:, 0] + pack)
        rows = [
            row,
            {**row, "id": "2", "referenceId": "ignored"},
            {**row, "id": "3", "scale": None, "referenceId": None},
        ]
        pred = check.application(Archive(), report, {"geometry": 1, "aerial": 2}, rows)
    assert pred[0]["aerial"] == pred[1]["aerial"] == 6
    assert "aerial" not in pred[2] and pred[2]["prior"] == 8
    assert "referenceId" not in pred[0]
    held = {"test": ("north", {"height": 6, "cell": "z17:118442:80406"})}
    assert check.score(held, rows, pred)["north"]["aerial"]["mae"] == 0
    with pytest.raises(ValueError, match="repeated"):
        check.score(held, [row, row], [pred[0], pred[0]])
    with pytest.raises(ValueError, match="boundary"):
        check.score(held, [{**row, "centre": {"lon": 145.309, "lat": -37.79}}], pred[:1])


def test_same_fallback_for_geometry_and_image_control():
    rows = [{"cell": "one", "prior": 8, "height": 10, "fallback": "incomplete imagery"}]
    result = check.compare(rows)
    assert result["aerial"] == result["prior"] == result["geometry"] == result["scaleOnly"]
    assert not result["supported"]


def test_repeatability_counts_a_point_once_and_includes_unchanged_views():
    outlines = [
        {"scene": "a", "id": "1"},
        {"scene": "b", "id": "1", "referenceId": "point"},
        {"scene": "c", "id": "1"},
        {"scene": "c", "id": "2"},
        {"scene": "d", "id": "2", "referenceId": "other"},
    ]
    estimates = [
        {**outlines[0], "prior": 12.1, "aerial": 11.1},
        {**outlines[1], "prior": 8.1, "aerial": 10.1},
        {**outlines[2], "prior": 9.1, "fallback": "insufficient context"},
        {**outlines[3], "prior": 3.0, "aerial": 9.2},
        {**outlines[4], "prior": 12.0, "aerial": 11.1},
    ]
    triple = [["c", "1"], ["b", "1"], ["a", "1"]]
    report = check.repeatability(outlines, estimates[::-1], [triple], 1)
    assert report["points"] == 1 and report["views"] == 3
    assert report["estimatedUnmatched"] == 1
    assert report["rangeMetres"]["prior"]["mean"] == 4
    assert report["rangeMetres"]["aerial"] == {"mean": 2, "median": 2, "p90": 2, "over2m": 0}
    for groups in ([], [triple, triple], [triple + [["d", "2"]]], [triple + [["c", "2"]]]):
        with pytest.raises(ValueError, match="repeated-view"):
            check.repeatability(outlines, estimates, groups, 1)
