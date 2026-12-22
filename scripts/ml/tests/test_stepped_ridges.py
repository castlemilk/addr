import json
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_stepped_ridges as model
from scripts.ml.experiments.roof_benchmark.fold_coverage import coverage
from scripts.ml.experiments.roof_benchmark.reviews import line_match_pairs
from scripts.ml.query_scene_folds import query
from shapely import affinity
from shapely.geometry import LineString, Polygon, box

FIXTURES = Path(__file__).parent / "fixtures/stepped-ridges"


def replay(name, *, protect=None):
    data = json.loads((FIXTURES / "cases.json").read_bytes())[name]
    lines = data["ridges"]
    if protect:
        next(r for r in lines if r["id"] == protect)["source"] = "human"
    before = dict(lines=data["automatic"], apexes=[], reviewCrests=dict(lines=lines, apexes=[]))
    original = deepcopy(before)
    roof = Polygon(data["ring"])
    card = model.release(model.REGISTRATION.read_bytes(), model.model.REGISTRATION.read_bytes())
    with Image.open(FIXTURES / (name + ".png")) as im:
        net = model.refine(im, roof, data["gsd"], before, card)
    assert before == original
    return data, roof, net


@pytest.mark.parametrize(
    ("name", "before_matches", "method"),
    [("bern-gables", 1, "gable"), ("christchurch-wings", 2, "seam")],
)
@pytest.mark.parametrize("review", [True, False])
def test_full_measured_wings_are_restored_once_on_original_pixels(
    name, before_matches, method, review
):
    data, roof, net = replay(name)
    drawing = net["reviewCrests"] if review else net
    g = data["gsd"]
    refs = (np.array(data["references"]) * g).tolist()
    old = (np.array([r["points"] for r in data["ridges" if review else "automatic"]]) * g).tolist()
    new = (np.array([r["points"] for r in drawing["lines"]]) * g).tolist()
    assert len(line_match_pairs(refs, old)) == before_matches
    assert len(line_match_pairs(refs, new)) == len(refs)
    for ref in refs:
        length = coverage([ref], new)["human"]
        assert length["matchedM"] == pytest.approx(length["totalM"], abs=0.001)
    (edit,) = drawing["wingRidgeEdits"]
    assert edit["method"] == method
    outputs = [np.array(r["points"]) for r in edit["outputs"]]
    assert len(outputs) == len(refs)
    assert all(roof.buffer(0.001).covers(LineString(p)) for p in outputs)
    assert not any(model.duplicate(p, q, g) for p, q in combinations(outputs, 2))


def test_an_oblique_branch_with_two_independent_photographed_ends_keeps_its_drawing():
    data, _, net = replay("christchurch-return")
    assert net["reviewCrests"]["lines"] == data["ridges"]
    assert net["lines"] == data["automatic"]
    assert net["wingRidgeEdits"] == net["reviewCrests"]["wingRidgeEdits"] == []


def test_a_signed_ridge_is_never_replaced_even_at_a_supported_step():
    data, _, net = replay("bern-gables", protect="crest-ridge-1")
    assert net["reviewCrests"]["lines"] == data["ridges"]
    assert net["lines"] == data["automatic"]
    assert net["wingRidgeEdits"] == net["reviewCrests"]["wingRidgeEdits"] == []


def test_two_opposing_eave_steps_survive_rotation_but_a_porch_or_courtyard_cannot_supply_them():
    roof = Polygon(
        [(0, 0), (10, 0), (10, -1.2), (20, -1.2), (20, 6.8), (10.8, 6.8), (10.8, 8), (0, 8)]
    )
    for outline in (roof, Polygon(roof.exterior.coords[::-1]), affinity.rotate(roof, 71)):
        assert [len(group) for group in model.eave_groups(outline, 1.0)] == [2]
    porch = Polygon([(0, 0), (10, 0), (10, -1.2), (20, -1.2), (20, 8), (0, 8)])
    assert model.eave_groups(porch, 1) == []
    assert model.eave_groups(roof.difference(box(2, 2, 4, 4)), 1) == []


def test_scene_model_keeps_the_vigano_single_ridge_and_matches_the_registered_release():
    root = Path("data")
    scene = "mooroolbark-50011498-17-118448-80407"
    source = json.loads((root / "scenes" / scene / "latest.json").read_bytes())
    response = query(
        root, scene, "9122f6d4c3e21beb", source["model_signature"], stepped_ridges=True
    )
    graph = response["modelRetrace"]
    assert graph["version"] == model.VERSION
    assert graph["checkpointSha256"] == model.model.pair_model.sha(model.REGISTRATION.read_bytes())
    ids = {line["id"] for line in graph["reviewCrests"]["lines"]}
    assert "crest-ridge-1" in ids and "detail-ridge-8" not in ids
