"""Local level changes on mixed buildings, repeated parapets and height-free fallback."""

from types import SimpleNamespace

import numpy as np
from scripts.ml import roof_local_terraces as local
from scripts.ml.roof_terrace_extents import same_wall
from scripts.ml.roof_terrace_relief import usable
from shapely.geometry import box


def test_parallel_edges_of_one_upstand_cannot_close_a_second_terrace():
    def sample(xy):
        return 3 / (1 + np.exp(-(xy[..., 1] - 10.45) / 0.10))

    grid = SimpleNamespace(sample=sample, g=1)
    declared = [[0, 10], [15, 10]]
    assert same_wall(np.array([[0, 10.8], [15, 10.8]]), declared, grid)
    assert not same_wall(np.array([[0, 4], [15, 4]]), declared, grid)


def test_two_distinct_steps_with_an_intervening_level_are_kept():
    def sample(xy):
        y = xy[..., 1]
        return 2 / (1 + np.exp(-(y - 10) / 0.10)) + 1.8 / (1 + np.exp(-(y - 11.2) / 0.10))

    assert not same_wall(
        np.array([[0, 10.0], [15, 10.0]]),
        [[0, 11.2], [15, 11.2]],
        SimpleNamespace(g=1, sample=sample),
    )


def test_low_section_on_mixed_roof_retains_existing_folds_and_faces(monkeypatch):
    roof = box(0, 0, 40, 30)
    folds = [dict(kind="ridge", points=[[22, 10], [32, 10]])]
    graph = dict(lines=folds, roofFaces=[dict(id="pitched-face")], apexes=[dict(point=[22, 10])])
    paths = np.array([[[0, 8], [13, 8]], [[22, 10], [32, 10]]], float)
    monkeypatch.setattr(
        local, "registered", lambda: ({"cuts": [0.7, 0.7, 0.7], "weightsSha256": "example"}, {})
    )
    monkeypatch.setattr(local, "observations", lambda *a: (paths, np.ones(2, int), np.ones((2, 1))))
    monkeypatch.setattr(local, "scores", lambda *a: (np.array([0.95, 0.98]), np.ones(2)))
    out = local.revise(graph, "mixed", [], roof, 0.2)
    assert (
        out["lines"] == folds
        and out["roofFaces"] == graph["roofFaces"]
        and out["apexes"] == graph["apexes"]
    )
    assert [mark["points"] for mark in out["terraceSteps"]] == [paths[0].tolist()]
    assert out["faceAudit"]["openTerraceSteps"] == 1
    assert out["terraceModel"]["evidence"] == "aerial"


def test_insufficient_surface_coverage_uses_the_aerial_path():
    roof = box(10, 10, 60, 70)
    assert not usable(None, roof, 0.25)
    assert not usable(
        (np.zeros((10, 10)), np.zeros(2), 0.5, {"heightSha256": "s", "source": "laser"}), roof, 0.25
    )
