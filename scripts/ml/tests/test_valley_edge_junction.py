import numpy as np
from scripts.ml import valley_edge_field as field
from scripts.ml import valley_edge_junction as model
from shapely.geometry import LineString, Polygon, box


def test_decoded_endpoints_do_not_depend_on_the_direction_of_a_valley():
    a = np.array([6.0, 14.0])
    b = np.array([28.0, 55.0])
    pixels = np.array([[7.0, 15.0], [16.0, 28.0], [23.0, 38.0]])
    for start, end in ((a, b), (b, a)):
        delta = end - start
        unit = delta / np.linalg.norm(delta)
        v = np.zeros((len(pixels), 9))
        v[:, 5:7] = ((start + end) / 2 - pixels) / field.VECTOR_SCALE
        v[:, 7:9] = (np.linalg.norm(delta) / (2 * field.VECTOR_SCALE)) * np.array(
            [unit[0] ** 2 - unit[1] ** 2, 2 * unit[0] * unit[1]]
        )
        drawn = field.endpoints(pixels, v)
        assert np.allclose(drawn[:, 0], a * 2 + 0.5)
        assert np.allclose(drawn[:, 1], b * 2 + 0.5)


def test_two_separate_returns_can_be_drawn_but_a_duplicate_or_crossing_cannot():
    opts = [
        dict(points=pts, old=None)
        for pts in (
            [[0, 0], [5, 0]],
            [[4.8, 0.05], [0.2, 0.05]],
            [[2, -3], [2, 3]],
            [[0, 3.5], [5, 3.5]],
        )
    ]
    assert model.choose(
        opts, np.array([0.95, 0.93, 0.92, 0.8]), dict(add=0.7, replace=0.7, limit=3), 1
    ) == [0, 3]


def test_route_bank_rejects_a_chord_through_an_open_courtyard(monkeypatch):
    roof = Polygon(
        [(0, 0), (95, 0), (95, 95), (0, 95)], holes=[[(42, 15), (52, 15), (52, 75), (42, 75)]]
    )
    nodes = np.array([[10, 45], [85, 45], [10, 80], [85, 80]], dtype=float)
    monkeypatch.setattr(
        model,
        "stop_nodes",
        lambda *args: (
            nodes,
            np.zeros(4, int),
            np.zeros((4, 2)),
            np.empty((0, 2, 2)),
            np.empty((0, 2, 2)),
        ),
    )
    # Even a filled raster mask must defer to the exact vector courtyard.
    chip = np.full((96, 96, 4), 255, np.uint8)
    opts, _ = model.bank(chip, roof, 0.2, [], [], np.full((9, 48, 48), 0.56))
    assert any(np.allclose(z["points"], nodes[[2, 3]]) for z in opts)
    assert all(roof.covers(LineString(z["points"])) for z in opts)


def test_an_added_valley_keeps_the_frozen_crease_ids_and_existing_faces():
    roof = box(0, 0, 20, 20)
    ring = list(roof.exterior.coords)[:-1]
    old = dict(id="full-valley-1", kind="valley", points=[[0, 0], [5, 5]], faces=[])
    prior = dict(
        lines=[old],
        roofFaces=[dict(id="face-1", ring=ring, holes=[], areaM2=400)],
        apexes=[dict(id="a", point=[5, 5])],
        faceAudit={},
        visibleSeams=[],
    )
    after = model.apply(prior, roof, 1, [dict(old=None, points=[[20, 0], [5, 5]], score=0.8)])
    assert [q["id"] for q in after["lines"]] == ["full-valley-1", "edge-valley-1"]
    assert after["apexes"] == prior["apexes"]
    assert after["valleyEdgeChanges"][0]["previous"] is None
    assert prior["lines"] == [old]


def test_section_verifier_sees_the_same_source_pixels_from_either_direction():
    y, x = np.mgrid[:96, :96]
    chip = np.stack([2 * x, 2 * y, (x + y) % 256, np.full_like(y, 255)], axis=2).astype(np.uint8)
    line = np.array([[20, 62], [70, 29]])
    patches = model.valley_section_verifier.patches(chip, [line, line[::-1]], 0.23)
    assert np.max(abs(patches[0].astype(int) - patches[1, ::-1, ::-1].astype(int))) <= 1
    assert patches[0, 12, 0, 0] < chip[62, 20, 0] and patches[0, 12, -1, 0] > chip[29, 70, 0]


def test_a_shorter_replacement_and_an_unsupported_internal_crossing_stay_out_of_the_drawing():
    opts = [
        dict(points=[[3, 0], [8, 0]], old="v", preserves=False),
        dict(points=[[0, 0], [0, 5]], old=None, crosses=True),
        dict(points=[[0, 3], [5, 8]], old=None, anchored=False),
    ]
    assert (
        model.choose(
            opts,
            np.array([0.99, 0.98, 0.97]),
            dict(replace=0.5, add=0.5, anchored=True, limit=2),
            1,
        )
        == []
    )


def test_nearby_stroke_is_compared_with_incumbent_and_separate_return_survives(monkeypatch):
    chip = np.zeros((96, 96, 4), np.uint8)
    roof = box(0, 0, 95, 95)
    original = [dict(id="old", kind="valley", points=[[20, 41], [60, 41]])]
    opts = [
        dict(old=None, points=[[20, 44], [60, 44]]),
        dict(old=None, points=[[65, 48], [85, 68]]),
    ]
    monkeypatch.setattr(
        model.valley_section_verifier,
        "probabilities",
        lambda *args: np.array([[0.8, 0.7], [0.9, 0.9], [0.8, 0.8]]),
    )
    resolved, s = model.reviewed_scores(chip, opts, 0.12, np.ones(2) * 0.8, original, roof)
    assert resolved[0]["old"] == "old" and not resolved[0]["preserves"]
    assert resolved[1]["old"] is None and opts[0]["old"] is None
    assert model.choose(resolved, s, dict(add=0.4, replace=0.4, limit=2), 0.12) == [1]


def test_saved_scene_drawing_rechecks_the_snapshot_checkpoint_and_geometry(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.ml import scene_valley_cache as cache

    for part in (
        cache.baseline,
        cache.baseline.parent,
        cache.baseline.parent.field,
        cache.baseline.parent.field.parent,
    ):
        monkeypatch.setattr(part, "registered", lambda: None)
    card = tmp_path / "trial.json"
    card.write_text("first")
    calls = []
    engine = SimpleNamespace(CARD=card, VERSION="test", registered=lambda: None)

    def render(*args):
        calls.append(True)
        return dict(
            version="test", checkpointSha256=model.digest(card), lines=[], marker=len(calls)
        )

    engine.predict = render

    def draw(raw):
        return cache.predict(tmp_path / "cache", "one", "roof", raw, None, None, 0.25, engine)

    assert draw(b"roof one")["marker"] == draw(b"roof one")["marker"] == 1
    assert draw(b"new outline")["marker"] == 2
    card.write_text("second")
    assert draw(b"new outline")["marker"] == 3
    path = tmp_path / "cache" / "one" / "roof-test.json"
    path.write_text(path.read_text().replace('"marker": 3', '"marker": 8'))
    assert draw(b"new outline")["marker"] == 4
