"""Check physical end placement and guard the two photographed counterexamples."""

import json

import numpy as np
import pytest
from PIL import Image
from scripts.ml import joined_gable as model
from shapely.geometry import Polygon, box


def test_first_eave_and_hole_bound_the_roof_faces():
    shell = Polygon(
        [(0, 0), (20, 0), (20, 12), (0, 12)], holes=[[(4, 7), (14, 7), (14, 9), (4, 9)]]
    )
    widths = model.hip_ends.sections(
        shell, np.array([[8.0, 5.0], [18.0, 5.0]]), np.array([1.0, 0.0])
    )
    np.testing.assert_allclose(widths, [[5.0, 2.0], [5.0, 7.0]])


def test_disjoint_roofs_never_get_a_crossing():
    image = Image.new("RGB", (140, 80))
    item = dict(
        id="other", eave=dict(ring=list(box(61, 5, 115, 65).exterior.coords)), independentRidges=[]
    )
    assert model.enumerate_paths(image, box(5, 5, 55, 65), 0.1, [], item) is None


def test_low_confidence_alternative_does_not_introduce_a_join():
    old = np.array([[[0.0, 4.0], [4.0, 4.0]], [[4.0, 4.0], [8.0, 4.0]]])
    refined = old + 0.3
    policy = dict(newJoin=0.25, placement=0.43, gain=0.05, restore=0.35, reserve=0.65)
    assert model.hip_ends.resolve(old, None, (refined, 0.61, 0.25), policy, True) is None
    assert model.hip_ends.resolve(old, None, (refined, 0.71, 0.25), policy, True) is refined
    assert model.hip_ends.resolve(old, None, (refined, 0.51, 0.02), policy) is old


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("chimney", [False, True])
def test_original_photographs_and_connected_endpoints(dual, chimney):
    folder = model.geo.base.OUT if chimney else model.geo.OUT
    name = "chimney-blind-input.json" if chimney else "height-step-input.json"
    record = json.loads((folder / name).read_bytes())
    shell = model.geo.previous.footprint(record["eave"])
    g = record["metresPerPixel"]
    with Image.open(
        folder / ("chimney-native.png" if chimney else "height-step-original.png")
    ) as image:
        lines = (
            model.geo.base.trace(image, shell, g, record["lines"])[0]
            if chimney
            else record["independentSourceRidges"]
        )
        source, joins = model.find(
            image, shell, g, lines, record["adjoiningRoofs"], second=image if dual else None
        )
    if not chimney:
        assert joins == [] and source == lines
        return
    assert len(joins) == 1
    q = joins[0]
    end = np.asarray(source[q["incomingSlot"]]["points"][q["incomingEnd"]])
    np.testing.assert_allclose(end, q["points"][0], atol=0.25 / g)
    mark = np.array(json.loads((folder / "chimney-check.json").read_bytes())["farSide"][0]["mark"])
    assert np.max(np.linalg.norm(np.array(q["points"]) - mark, axis=1)) * g < 0.50
