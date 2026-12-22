"""Compatibility between the pitch-junction viewer and the image-based valley detector."""

import json
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import pitch_junction_evidence as junctions
from scripts.ml import wing_valley_spans as wing
from shapely.geometry import LineString, Polygon, box


def test_returning_rays_use_the_original_pixel_frame_with_either_winding():
    outline = [(5, 5), (80, 5), (80, 40), (55, 40), (55, 75), (5, 75)]
    gap = [(38, 37), (45, 37), (45, 44), (38, 44)]
    prior = [dict(kind="ridge", points=[[23, 17], [29, 50]])]
    for exterior in (outline, outline[::-1]):
        roof = Polygon(exterior, [gap])
        paths, family = wing.candidates(roof, 0.2, prior)
        assert len(paths) and len(paths) == len(family)
        assert np.allclose(paths[:, 0], [55, 40])
        assert np.all(family == 5)
        assert all(roof.buffer(1e-6).covers(LineString(line)) for line in paths)
        # Metric inference still accepts the scene API and returns just the paths.
        scene = wing.scene_geometry(roof, 0.2, [])
        assert wing.candidates(scene).shape == (0, 2, 2)


def test_legacy_junction_proposals_stay_in_the_review_lane(monkeypatch):
    outline = Polygon(
        [(0, 0), (96, 0), (96, 96), (0, 96)],
        holes=[[(30, 30), (50, 30), (50, 50), (30, 50)]],
    )
    im = Image.new("RGB", (96, 96), (150, 120, 90))
    other = im.copy()
    other.putpixel((12, 3), (155, 120, 90))
    prior = [dict(kind="ridge", points=[[80, 12], [80, 65]])]
    before = deepcopy(prior)
    readers = []

    def prepare(graph, roof, g, captures, *args):
        readers.append(len(captures))
        assert graph["lines"][0]["id"] == "prior-0"
        offers = [
            # A paired score can exceed one. Only the individual probability
            # belongs to the old selector.
            dict(points=[[0, 10], [22, 21]], solo=0.89, score=1.15),
            dict(points=[[0, 0], [72, 72]], solo=0.93, score=1.19),
            dict(points=[[0, 30], [12, 38]], solo=0.10, score=0.14),
        ]
        return roof, None, offers, {}

    monkeypatch.setattr(wing, "prepare", prepare)
    policy = dict(single={"add": 0.5}, multiple={"add": 0.4})
    monkeypatch.setattr(wing, "registered", lambda: (dict(policy=policy), {}))
    monkeypatch.setattr(wing, "field_models", lambda: (None, {}))
    card = json.loads(junctions.CARD.read_bytes())
    for photos in ([im.copy()], [im, other]):
        branches = wing.offers(im, photos, outline, 0.15, prior)
        assert len(branches) == 1
        assert branches[0]["reviewOnly"] and branches[0]["source"] == wing.VERSION
        assert branches[0]["score"] == 0.89
        assert junctions.complete(prior, [], [], branches, 0.15, card, review=False) == ([], [], [])
        _, automatic, review = junctions.complete(prior, [], [], branches, 0.15, card, review=True)
        assert not automatic and review == branches
    assert readers == [1, 2] and prior == before
    assert not wing.offers(im, [], outline, 0.15, [dict(prior[0], source="human")])
    assert not wing.offers(im, [], box(0, 0, 4, 4), 0.15, [])
    assert readers == [1, 2]


def test_no_cross_generation_automatic_edits(monkeypatch, tmp_path):
    card = tmp_path / "policy.json"
    card.write_text(json.dumps({"wingFloor": 0.7, "swapThreshold": 1.000001}))
    monkeypatch.setattr(junctions, "CARD", card)
    with pytest.raises(ValueError, match="original valley detector"):
        wing.offers(Image.new("RGB", (80, 80)), [], box(0, 0, 80, 80), 0.1, [])
