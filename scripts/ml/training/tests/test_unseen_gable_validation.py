import json
from pathlib import Path

import numpy as np
from scripts.ml.training.gable_survey_checks import blind_join, on_join
from scripts.ml.training.survey_valley_continuity import continuous_trough


def test_second_flight_recognises_a_known_gable_join_and_rejects_a_continuous_plane():
    fixture = Path(__file__).parents[2] / "tests/fixtures/gable-abutments/1957307"
    g = json.loads(fixture.with_suffix(".json").read_text())["metresPerPixel"]
    first = np.array([[94, 35], [96, 103]]) * g
    second = np.array([[113, 103], [115, 158]]) * g
    with np.load(fixture.with_suffix(".npz"), allow_pickle=False) as data:
        cloud = data["later"].copy()
    assert blind_join(first, second, cloud)["verified"]
    cloud[:, 2] = 0.24 * cloud[:, 0] + 0.06 * cloud[:, 1] + 21
    assert not blind_join(first, second, cloud)["verified"]


def test_a_valley_elsewhere_on_the_same_roof_is_separate_from_the_join():
    join = [[4.0, 0.0], [6.5, 0.0]]
    assert on_join([[3.9, -0.4], [6.6, 0.4]], join, 1.0)
    assert not on_join([[4.0, 1.5], [7.2, 1.5]], join, 1.0)
    assert not on_join([[5.0, -2.0], [5.0, 2.0]], join, 1.0)


def test_two_slopes_have_to_meet_to_form_a_valley():
    s, d = np.meshgrid(np.arange(-2.5, 2.51, 0.16), np.arange(-1.6, 1.61, 0.15))
    z = 10 + 0.22 * s + 0.31 * abs(d)
    points = np.column_stack((s.ravel(), d.ravel(), z.ravel()))
    line = np.array([[-2.5, 0], [2.5, 0]])
    assert continuous_trough(points, line)["maxGapM"] < 0.01
    points[:, 2] += (points[:, 1] > 0) * 1.2
    assert continuous_trough(points, line) is None
