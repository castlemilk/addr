import io
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_valley_weights as model
from shapely.geometry import box


def test_registered_weights_edit_the_neural_output_and_reproduce_the_parent_when_restored():
    card, w = model.release_weights(model.REGISTRATION)
    parent, sha = model.specialist.checkpoint()
    assert card["baseHead"] == sha
    assert np.count_nonzero(w["w2"][:, 1] != parent["w2"][:, 1]) == 32
    assert w["b2"][1] != parent["b2"][1]
    for key in ("w2", "b2"):
        np.testing.assert_array_equal(w[key][..., [0, 2]], parent[key][..., [0, 2]])
    rng = np.random.default_rng(14)
    x = rng.normal(parent["mean"], parent["scale"], (9, len(parent["mean"])))
    photo = rng.normal(size=(len(x), len(model.PHOTO)))
    laser = np.zeros((len(x), len(model.HEIGHT)))
    old = dict(w, w2=parent["w2"], b2=parent["b2"], photo_w=np.zeros_like(w["photo_w"]))
    h = model.hidden(x, parent)
    np.testing.assert_allclose(
        model.probabilities(h, photo, laser, old), model.optical.probabilities(x, parent)[:, 1]
    )
    assert (
        np.max(
            abs(model.probabilities(h, photo, laser, w) - model.probabilities(h, photo, laser, old))
        )
        > 0.01
    )
    corrupt = {**w, "w2": w["w2"].copy()}
    corrupt["w2"][0, 0] += 0.5
    stream = io.BytesIO()
    np.savez(stream, **corrupt)
    with pytest.raises(ValueError, match="rival outputs"):
        model.load_weights(stream.getvalue())


def draw(layer, geoms, probabilities, **overrides):
    roof = box(0, 0, 100, 100)
    geoms = np.asarray(geoms, float).reshape(-1, 2, 2)
    return model.proposals(
        layer,
        geoms,
        geoms,
        np.array(probabilities),
        np.zeros((len(geoms), len(model.HEIGHT))),
        0.1,
        dict(add=0.9, relabel=1.01, limit=3, complete=0.3, retain=0.06) | overrides,
        image=np.zeros((len(geoms), len(model.PHOTO))),
        matches=model.comparisons(layer, geoms, geoms, roof, 0.1),
    )


def test_extends_to_the_visible_eave_and_preserves_a_joined_end():
    valley = dict(
        id="v", kind="valley", source="directValleyNet", points=[[12.0, 50.0], [60.0, 50.0]]
    )
    ridge = dict(
        id="r", kind="ridge", source="directRoofCrests", points=[[60.0, 50.0], [60.0, 85.0]]
    )
    layer = dict(lines=[valley, ridge], apexes=[])
    original = deepcopy(layer)
    photo_line = [[0.0, 50.0], [66.0, 50.0]]
    out = draw(layer, [photo_line], [0.99])
    assert out["lines"][0]["points"] == [[0.0, 50.0], [60.0, 50.0]]
    assert out["lines"][1] == ridge
    assert [e["method"] for e in out["valleyWeightEdits"]] == ["complete"]
    assert layer == original
    assert draw(layer, [photo_line], [0.02])["lines"] == layer["lines"]


@pytest.mark.parametrize("protection", ("human", "disputed", "type-verified", None))
def test_only_an_isolated_unverified_machine_line_can_be_withdrawn(protection):
    pts = [[13.0, 50.0], [58.0, 50.0]]
    v = dict(
        id="v",
        kind="valley",
        source="human" if protection == "human" else "directValleyNet",
        points=pts,
    )
    layer = dict(lines=[v])
    if protection == "disputed":
        layer["parallelChecks"] = [dict(lines=["v", "other"])]
    if protection == "type-verified":
        v["typeSource"] = "earlierFlight"
    out = draw(layer, [pts], [0.01])
    assert out["lines"] == ([v] if protection else [])
    if not protection:
        assert out["valleyWeightEdits"] == [dict(method="withdraw", before=v, after=None)]


def test_parallel_proposals_and_a_through_crossing_do_not_add_double_lines():
    ridge = dict(id="r", kind="ridge", points=[[10.0, 55.0], [90.0, 55.0]])
    rows = dict(lines=[ridge])
    joint = [[45.0, 10.0], [45.0, 55.0]]
    twin = [[45.7, 12.0], [45.7, 55.0]]
    crossing = [[70.0, 15.0], [70.0, 90.0]]
    out = draw(rows, [joint, twin, crossing], [0.99, 0.98, 0.97])
    assert len(out["lines"]) == 2
    assert out["lines"][1]["kind"] == "valley" and out["lines"][1]["points"] == joint
    assert draw(rows, [joint], [0.99], surveyCheck=True)["lines"] == [ridge]


def test_featureless_photo_returns_a_valid_empty_drawing():
    photo = Image.new("RGB", (110, 110), "#9a9a9a")
    result = model.predict(photo, box(15, 15, 95, 95), 0.1)
    assert result["version"] == model.VERSION
    assert all(not layer["lines"] for layer in (result, result["reviewCrests"]))
