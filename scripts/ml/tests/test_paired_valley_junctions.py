import numpy as np
import pytest
from PIL import Image
from scripts.ml import paired_valley_junctions as model
from scripts.ml.roof_terrace_evidence import RoofImage
from shapely.geometry import Polygon


def photograph():
    roof = Polygon([[12, 12], [90, 12], [90, 75], [60, 75], [60, 98], [12, 98]])
    y, x = np.indices((112, 112))
    shade = (80 + 26 * (x > y) + 54 * ((x + y) > 102)).astype("uint8")
    rgb = np.stack([shade, shade - 10, shade], axis=2)
    g = 0.15
    view = RoofImage(Image.fromarray(rgb), roof, g)
    return roof, g, [view]


def test_outlet_context_is_independent_of_storage_direction():
    roof, g, views = photograph()
    ctx = model.JunctionImage(roof, g, views)
    paths = (
        np.array(
            [
                [[12.0, 40.0], [90.0, 52.0]],
                [[30.0, 25.0], [71.0, 54.0]],
                [[12.0, 20.0], [12.0, 72.0]],
                [[22.0, 22.0], [80.0, 22.0]],
            ]
        )
        * g
    )
    np.testing.assert_allclose(
        ctx.outlet_features(paths), ctx.outlet_features(paths[:, ::-1]), atol=1e-4
    )


def test_a_second_arm_is_straight_contained_and_distinct():
    roof, g, views = photograph()
    ctx = model.JunctionImage(roof, g, views)
    seeds = np.array([[[50.0, 55.0], [18.0, 48.0]]]) * g
    blocked = np.array([[[50, 55], [60, 75]]]) * g
    paths, x, groups = model.pool(ctx, seeds, model.EMPTY, blocked)
    assert len(paths) and len(x) == len(groups) == len(paths)
    assert np.isfinite(x).all()
    assert all(ctx.inside.covers(line) for line in model.linestrings(paths))
    assert all(
        not model.folds.same_branch(p, np.concatenate([seeds, blocked])).any() for p in paths
    )


def test_one_proposal_per_head_and_no_repeated_strokes():
    paths = np.array([[[0, 0], [2, 3]], [[0, 0], [2.1, 3.1]], [[0, 0], [1, -3]], [[0, 0], [-2, 2]]])
    assert model.select(paths, np.array([0.8, 0.7, 0.6, 0.5]), np.array([0, 1, 0, 2]), 0.4) == [
        0,
        3,
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("heightSource", "survey"),
        ("roof_line_edits", True),
        ("geometry_reviewed", True),
        ("roofAttachments", [{"form": "likely-single-plane"}]),
        ("roofForm", {"family": "low-slope"}),
    ],
)
def test_preserve_edited_and_flat_surfaces(field, value):
    graph = {"lines": [dict(id="seed", kind="valley", points=[[1, 2], [3, 4]])], field: value}
    assert model.apply(graph, None, 0.10, [None]) is graph


def test_existing_human_fold_protects_whole_roof():
    graph = {"lines": [dict(id="survey", kind="valley", source="human", points=[[1, 2], [3, 4]])]}
    assert not model.eligible(graph)
