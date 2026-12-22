"""Analytic survey shapes exercise the exact teacher used to edit the network weights."""

import unittest

import numpy as np

from ..evaluate_roof_crests import point_distances
from ..prepare_roof_crests import surveyed_crests
from ..train_roof_crests import point_target


def gable():
    ridge = np.array([[0, 0, 5], [12, 0, 5]], dtype=float)
    faces = []
    for y in (-4, 4):
        a, b = [0, y, 2], [12, y, 2]
        faces.extend([[ridge[0], ridge[1], b], [b, a, ridge[0]]])
    return np.asarray(faces)


class SurveyTests(unittest.TestCase):
    def test_gable_with_two_summits(self):
        labels = surveyed_crests(gable())
        self.assertEqual(labels["hip"], [])
        self.assertEqual(len(labels["ridge"]), 1)
        np.testing.assert_allclose(sorted(labels["ridge"][0]), [[0, 0], [12, 0]])
        np.testing.assert_allclose(sorted(labels["apex"]), [[0, 0], [12, 0]])

    def test_pyramid_has_one_summit(self):
        corners = [[0, 0, 1], [10, 0, 1], [10, 10, 1], [0, 10, 1]]
        labels = surveyed_crests(
            np.array(
                [[a, corners[(i + 1) % 4], [5, 5, 5]] for i, a in enumerate(corners)], dtype=float
            )
        )
        self.assertEqual(len(labels["hip"]), 4)
        self.assertEqual(labels["ridge"], [])
        np.testing.assert_allclose(labels["apex"], [[5, 5]])

    def test_hidden_crease_below_flat_roof(self):
        flat = np.array(
            [[[-1, -5, 8], [13, -5, 8], [13, 5, 8]], [[-1, -5, 8], [13, 5, 8], [-1, 5, 8]]]
        )
        self.assertEqual(
            surveyed_crests(np.vstack((gable(), flat))), {"hip": [], "ridge": [], "apex": []}
        )

    def test_unknown_summits_are_excluded(self):
        mask = np.full((96, 96), 255, np.uint8)
        self.assertEqual(point_target(None, mask).sum(), 0)
        self.assertGreater(point_target([], mask)[4].sum(), 0)

    def test_duplicate_points_count_once(self):
        d = point_distances([[0, 0], [3, 0]], [[0.1, 0], [0.2, 0], [3.55, 0]])
        np.testing.assert_allclose(d, [0.1])
        self.assertEqual(
            len(point_distances([[0, 0], [3, 0]], [[0.1, 0], [0.2, 0], [3.55, 0]], 1.0)), 2
        )


if __name__ == "__main__":
    unittest.main()
