"""A neighbourhood can provide scale, never the target's own radius or height."""

import math
import sqlite3
from contextlib import closing

import pytest
from scripts.ml.tiles import WORLD_SPAN_M, tile_xy_to_lonlat
from scripts.ml.training import check_tree_context as check


def at(x=118442.5, y=80406.5):
    return dict(zip(("lon", "lat"), tile_xy_to_lonlat(x, y, 17), strict=True))


def view(i, centre):
    return {
        "referenceId": str(i),
        "scene": "frame-" + str(i),
        "id": "tree",
        "prior": 10,
        "inputs": {"radius": 5},
        "centre": centre,
    }


def test_nearby_anchors_apply_across_frames_excluding_self_and_distant_points():
    scale = math.cos(math.radians(at()["lat"])) * WORLD_SPAN_M / 2**17
    distances = [0, 7, 10, 20, 40, 75, 119, 121]
    radii = [7, 6, 4, 4, 4.5, 5, 5, 7]
    rows = [view(i, at(118442.5 + d / scale)) for i, d in enumerate(distances)]
    positions = {str(i): (*r["centre"].values(), radii[i]) for i, r in enumerate(rows)}
    extra = {**rows[0], "scene": "unmatched", "referenceId": None}
    result = check.scales([*rows, extra], positions)
    assert result[0] == result[-1] == (0.9, 5)
    positions["0"] = (*at().values(), 3.5)
    assert check.scales(rows, positions)[0] == (0.9, 5)
    assert check.scales(rows[:-2], positions)[0] == (None, 4)
    with pytest.raises(ValueError, match="Duplicate"):
        check.scales([*rows, rows[0]], positions)


def fixture_db(path, centres):
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE tree(ufi,lon,lat,radius,height)")
        for i, c in enumerate(centres):
            db.execute("INSERT INTO tree VALUES (?,?,?,5,9)", (str(i), *c.values()))
        db.commit()


def test_repeated_view_cannot_introduce_the_targets_reference(tmp_path):
    path = tmp_path / "points.sqlite"
    fixture_db(path, [at()])
    primary = view(0, at())
    second = {**view(1, at(118442.55)), "referenceId": None}
    data = {
        "outlines": [primary, second],
        "repeats": [[["frame-0", "tree"], ["frame-1", "tree"]]],
    }
    with pytest.raises(ValueError, match="own context"):
        check.spatial_rows(data, path)
    second["centre"] = at(118442.501)
    assert all(r["scale"] is None for r in check.spatial_rows(data, path))


def test_edge_holds_out_used_labels_shared_positions_and_nearby_image_tiles(tmp_path):
    path = tmp_path / "points.sqlite"
    centres = [
        at(118442.99),  # eligible northern edge
        at(),  # interior
        at(118442.03),  # previously used
        at(118442.95),  # two at same position
        at(118442.95),
        at(118450.01),  # eligible eastern edge
        at(118439.02),  # outside both check regions
    ]
    fixture_db(path, centres)
    rows = [view(i, c) for i, c in enumerate(centres)]
    assert set(check.edge_references(rows, path, {"2"}, {})) == {"0", "5"}
    # The adjoining tile matters even though the centre is on the other side.
    used_tiles = {"AERIAL_WM_256/19/473772/321626.png"}
    assert not check.unused_window(centres[0], used_tiles)
    refs = check.edge_references(rows, path, {"2"}, used_tiles)
    assert refs == {"5": {"height": 9, "cell": "z17:118450:80406"}}
    with pytest.raises(ValueError, match="Repeated"):
        check.edge_references([*rows, rows[5]], path, {"2"}, used_tiles)


def test_same_pairs_include_fallback_in_neighbourhood_score():
    r = view(1, at())
    original = [{**r, "aerial": 12, "scaleOnly": 14}]
    refs = {"1": {"height": 11, "cell": "z17:118450:80406"}}
    result = check.compare([r], refs, original, [{**r, "fallback": "insufficient context"}])
    assert result["scores"]["localAerial"] == result["scores"]["prior"]
    assert result["scores"]["frameSize"]["mae"] == 3
    assert result["gain95"]["overPrior"] is None
    with pytest.raises(ValueError, match="Unbound"):
        check.compare([r], refs, original, [{**r, "scene": "wrong"}])
