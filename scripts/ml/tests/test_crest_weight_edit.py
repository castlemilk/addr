"""Verify the numerical edit, its portable serving path and roof/point coordinate registration."""

import hashlib
import json

import numpy as np
import torch
from PIL import Image
from scripts.ml import direct_roof_crests as v9
from scripts.ml import roof_crest_detail as model
from shapely import covers, linestrings
from shapely.geometry import Polygon


def test_exactly_three_image_filters_changed_and_the_viewer_reads_the_edited_coefficients():
    parent = json.loads(v9.REGISTRATION.read_bytes())
    engine, weights, card = model.deployed(model.REGISTRATION.read_bytes())
    old = torch.load(
        v9.REGISTRATION.with_name(parent["trainingFile"]), weights_only=True, map_location="cpu"
    )["state"]
    path = model.REGISTRATION.with_name(card["trainingFile"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == card["trainingFileSha256"]
    release = torch.load(path, weights_only=True, map_location="cpu")
    new = release["state"]
    for k, x in old.items():
        if k.startswith("head."):
            diff = (new[k] != x).reshape(19, -1)
            assert torch.nonzero(diff.any(dim=1)).flatten().tolist() == list(model.ROWS)
        else:
            assert torch.equal(x, new[k])
    np.testing.assert_array_equal(
        new["head.weight"].numpy()[list(model.ROWS), :, 0, 0], weights["head"]
    )
    np.testing.assert_array_equal(new["head.bias"].numpy()[list(model.ROWS)], weights["bias"])
    np.testing.assert_array_equal(release["nativeContext"], weights["context"])
    np.testing.assert_array_equal(release["positionWeights"], weights["position"])
    # Pooling the archived encoder in eight orientations must reconstruct the parent heat fields.
    chip = np.random.default_rng(5504).integers(0, 256, (96, 96, 4), dtype=np.uint8)
    embed = model.hidden(chip, engine)
    _, parent_fields = v9.aligned_fields(chip, v9.registered(v9.REGISTRATION.read_bytes())[0])
    for j in model.ROWS:
        probs = model.sigmoid(
            np.einsum("c,chw->hw", old["head.weight"][j, :, 0, 0].numpy(), embed)
            + float(old["head.bias"][j])
        )
        np.testing.assert_allclose(probs, parent_fields[j], rtol=1e-5, atol=1e-5)


def test_candidate_lines_stay_inside_the_original_outline_and_its_courtyard():
    roof = Polygon(
        [(10, 12), (120, 12), (120, 100), (10, 100)], [[(42, 36), (75, 36), (75, 70), (42, 70)]]
    )
    image = Image.new("RGB", (140, 120), (90, 100, 110))
    lines, sources = model.proposals(image, roof, 0.2)
    assert len(lines) == len(sources) > 0
    assert covers(roof.buffer(0.045 / 0.2), linestrings(lines)).all()


def test_point_edit_moves_one_summit_and_preserves_nearby_distinct_marks_and_holes():
    start = [dict(id="old", point=[0, 0], score=0.95)]
    nearby = dict(id="new", point=[1.2, 0], score=0.85)
    distant = dict(id="other", point=[4, 4], score=0.7)
    result = model.correct_apex_positions(start, start + [nearby, distant], 1, 1.75, [0.55, 0.45])
    assert len(result) == 2 and result[0]["id"] == "old" and result[1] == distant
    np.testing.assert_allclose(result[0]["point"], [0.54, 0])
    crowded = start + [dict(id="second", point=[2.4, 0])]
    assert model.correct_apex_positions(
        crowded, crowded + [nearby], 1, 1.75, [0.55, 0.45]
    ) == crowded + [nearby]
    roof = Polygon(
        [(-1, -1), (3, -1), (3, 2), (-1, 2)], [[(0.3, -0.5), (0.7, -0.5), (0.7, 0.5), (0.3, 0.5)]]
    )
    assert model.correct_apex_positions(
        start, start + [nearby], 1, 1.75, [0.55, 0.45], roof
    ) == start + [nearby]
