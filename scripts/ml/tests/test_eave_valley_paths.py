import numpy as np
from PIL import Image
from scripts.ml import eave_valley_paths as paths
from shapely.geometry import LineString, box


def test_visible_collinear_pieces_reach_the_outlet_and_stay_inside(monkeypatch):
    roof = box(10, 10, 110, 95)
    source = Image.new("RGB", (128, 110))
    # The detector works in a cropped aerial with its origin at pixel (8, 8).
    segments = np.array(
        [
            [[14, 50], [42, 50]],
            [[44, 50], [64, 50]],
            [[70, 50], [85, 70]],
            [[12, 10.2], [75, 10.2]],
        ],
        dtype=np.float32,
    )

    class Detector:
        def detect(self, gray):
            return ((segments - [8, 8]).reshape(-1, 1, 4),)

    monkeypatch.setattr(paths.cv2, "createLineSegmentDetector", Detector)
    result = paths.optical_paths(source, roof, 0.2)
    assert any(np.allclose(p, [[10, 50], [64, 50]]) for p, *rest in result)
    assert all(roof.buffer(0.00001).covers(LineString(p)) for p, *rest in result)
    assert all(np.max(p[:, 1]) > 11 for p, *rest in result)


def test_missing_paths_have_one_review_slot_per_outlet_and_separate_geometry():
    options = [
        {"anchor": 0, "points": [[0, 0], [5, 5]]},
        {"anchor": 0, "points": [[0, 0], [6, 6]]},
        {"anchor": 2, "points": [[15, 3], [18, 7]]},
        {"anchor": 5, "points": [[21, 8], [24, 2]]},
    ]
    scores = np.array([0.94, 0.93, 0.91, 0.50])
    ids = paths.selected(options, scores, 0.88, 1)
    assert ids == [0, 2]
    suggestions = paths.review_lines(options, scores, ids)
    assert [q["points"] for q in suggestions] == [options[i]["points"] for i in ids]
    assert all(q["possibleKind"] == "valley" and "kind" not in q for q in suggestions)
