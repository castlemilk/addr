from types import SimpleNamespace

import numpy as np
from scripts.ml import vicmap_fold_support as support
from scripts.ml import vicmap_junction_folds as model
from scripts.ml.training.evaluate_vicmap_junction_folds import FILL_POLICIES, apply_policy
from scripts.ml.training.train_vicmap_junction_folds import examples
from shapely.geometry import LineString, Polygon, box


def test_one_visible_end_can_reach_a_macro_junction_without_crossing_the_patio(monkeypatch):
    roof = box(0, 0, 16, 10)
    corners = support.Corners(roof, 1.0)
    # A photographic seam stops 2 metres before the middle hip joint at (5, 5).
    view = SimpleNamespace(
        segments=np.array([[[1.0, 1.0], [3.4, 3.4]]]), scale=1.0, origin=np.zeros(2)
    )
    monkeypatch.setattr(model.field, "_junctions", lambda *args: [])
    args = (roof, 1.0, np.zeros((6, 128, 128)), np.zeros(2), 1.0, view, corners, [])
    pool = model.proposal_paths(*args, [])
    expected = LineString([[1.0, 1.0], [5.0, 5.0]])
    assert any(LineString(p).equals(expected) for p in pool)
    patio = Polygon([(2, 2), (4, 2), (4, 4), (2, 4)])
    masked = model.proposal_paths(*args, [dict(ring=list(patio.exterior.coords))])
    assert all(not patio.buffer(-0.09).intersects(LineString(p)) for p in masked)


def test_fill_preserves_the_graph_and_abstains_on_an_empty_flat_roof():
    prior = [dict(kind="ridge", points=[[0.0, 4.0], [7.0, 4.0]])]
    paths = np.array([prior[0]["points"], [[0.0, 4.1], [7.0, 4.1]], [[7.0, 4.0], [10.0, 7.0]]])
    # A wrong label for the inherited ridge and a high-scoring duplicate are both ignored.
    p = np.array([[0.0, 0.001, 0.999, 0.0], [0.01, 0.99, 0.0, 0.0], [0.01, 0.0, 0.99, 0.0]])
    policy = FILL_POLICIES["fill-strict"]
    assert apply_policy([], paths[1:], p[1:], 1.0, "low-slope", policy) == []
    out = apply_policy(prior, paths, p, 1.0, "pitched", policy)
    assert out[:1] == prior and len(out) == 2
    assert out[1]["kind"] == "hip" and out[1]["points"] == paths[2].tolist()


def test_partial_fieldwork_trace_never_trains_unmarked_pixels_as_negatives(tmp_path):
    path = tmp_path / "weak" / "roof.npz"
    path.parent.mkdir()
    np.savez(
        path,
        x=np.array([[1.0], [2.0], [3.0]]),
        y=[0, 3, 0],
        mark=[-1, 0, -1],
        truth=np.array([[[1.0, 1.0], [4.0, 3.0]]]),
    )
    x, y, w, counts = examples([path], True)
    assert x.ravel().tolist() == [2.0] and y.tolist() == [3]
    assert len(w) == 1 and counts["weakMarks"] == 1
