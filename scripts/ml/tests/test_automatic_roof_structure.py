import numpy as np
from scripts.ml import roof_automatic_structure as model


def valley(uid, pts, source="directValleyNet"):
    return dict(id=uid, kind="valley", points=pts, source=source, score=0.87)


def test_winning_review_branch_is_drawn_once_and_a_signed_line_keeps_its_geometry():
    old = {**valley("signed", [[1, 1], [5, 1]]), "checked": True}
    shift = {**old, "points": [[1, 1.7], [5, 1.7]]}
    winner = valley("new-a", [[2, 3], [6, 7]], "scoredPhotoSeam")
    other = valley("new-b", [[8, 10], [11, 10]], "scoredPhotoSeam")
    automatic = dict(lines=[old], apexes=[])
    review = dict(
        lines=[shift, other, winner],
        apexes=[],
        seamValleyEdits=[
            dict(id=old["id"], method="replace", score=0.99, guide="native"),
            dict(id=other["id"], method="add", score=0.65, guide="linked"),
            dict(id=winner["id"], method="add", score=0.91, guide="linked"),
        ],
    )
    layers = dict(automatic=automatic, review=review)
    lines, edits = model.correct_valleys(
        layers, [], [], 1, dict(acceptMove=0, acceptAdd=0.5, opticalGain=1.01)
    )
    assert {r["id"] for r in lines} == {"signed", "new-a"}
    assert lines[0] == old and len(edits) == 1
    assert layers["automatic"] == {"lines": [old], "apexes": []}


def test_no_parallel_copy_and_no_duplicate_or_displaced_signed_apex():
    a = valley("a", [[0, 0], [10, 0]])
    b = valley("review", [[1, 0.1], [9, 0.1]])
    assert not model.compatible(None, b, [a], 1)
    peak = dict(id="kept", point=[4.0, 4.0], source="human", score=0.1)
    layer = dict(apexes=[peak])
    p = np.array([[4.0, 4.0], [4.1, 4.1], [9.0, 9.0]])
    features = np.zeros((3, len(model.ev.APEX_FEATURES)))
    result = model.select_apexes(
        layer, p, features, np.array([0.1, 0.95, 0.9]), 1, dict(newPeak=0.5, keepPeak=0.3)
    )
    assert result[0] == peak
    assert [r["point"] for r in result] == [[4, 4], [9, 9]]
