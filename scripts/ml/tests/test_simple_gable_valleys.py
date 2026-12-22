import unittest

import numpy as np
from scripts.ml import roof_cross_gable as wing
from scripts.ml import roof_gable_length as length_model
from scripts.ml import roof_gable_profiles as geometry
from scripts.ml import roof_measured_seams as seams
from shapely.geometry import LineString, Polygon


def line(name, points, faces, kind="valley"):
    return dict(id=name, points=points, kind=kind, faces=faces)


class SimpleGableGeometryTest(unittest.TestCase):
    def test_continuation_ends_when_one_side_turns_down(self):
        x = np.linspace(0, 6, 31)
        h = (3.2 - x) * 0.25
        run = geometry.certified_run(np.full_like(x, 0.8), h, 6, 0.2)
        self.assertAlmostEqual(run[0], 0)
        self.assertAlmostEqual(run[1], 3.2, places=2)
        self.assertIsNone(geometry.certified_run(np.full_like(x, 0.8), -np.ones_like(x), 6, 0.2))

    def test_projecting_gable_stops_at_its_own_eave(self):
        roof = Polygon([(-5, -5), (3, -5), (3, -2), (8, -2), (8, 2), (3, 2), (3, 5), (-5, 5)])
        # The first arm crosses two face patches. Its continuation reaches the side eave.
        a = line("inner", [[0, 0], [1, -1]], ["host", "north"])
        b = line("south", [[0, 0], [2, 2]], ["host", "south"])
        c = line("outer", [[1, -1], [4, -4]], ["host", "attachment"])
        length = wing.eave_stop(roof, c, 0, a, {"lines": [a, b]}, 1)
        self.assertAlmostEqual(length, 2**0.5, places=5)
        self.assertIsNone(wing.eave_stop(roof, c, 0, a, {"lines": [a]}, 1))

    def test_measured_subspan_does_not_draw_the_partition_as_a_valley(self):
        roof = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        graph = {
            "lines": [],
            "roofFaces": [dict(id="f", ring=list(roof.exterior.coords)[:-1], holes=[])],
            "visibleSeams": [],
            "apexes": [],
        }
        points = np.array([[2.0, 3.0], [7.0, 8.0]])
        out = seams.install(graph, roof, points, 1, 0.95)
        self.assertIsNotNone(out)
        self.assertEqual(len(out["roofFaces"]), 2)
        self.assertTrue(np.allclose(out["lines"][0]["points"], points))
        cut = out["lines"][0]
        self.assertEqual(set(cut["faces"]), {face["id"] for face in out["roofFaces"]})
        for face in out["roofFaces"]:
            self.assertTrue(
                Polygon(face["ring"]).boundary.buffer(0.001).covers(LineString(cut["points"]))
            )
        self.assertIsNone(seams.install(out, roof, points[::-1], 1, 0.95))

    def test_gable_ridge_replaces_only_unclassified_internal_seams(self):
        shapes = [[(0, 0), (5, 0), (5, 10), (0, 10)], [(5, 0), (10, 0), (10, 10), (5, 10)]]
        graph = dict(
            roofFaces=[
                dict(id=k, ring=r, holes=[]) for k, r in zip(("left", "right"), shapes, strict=True)
            ],
            lines=[],
            visibleSeams=[],
            apexes=[],
        )
        joint, end = np.array([0.0, 5.0]), np.array([10.0, 5.0])
        output = wing.install(graph, joint, end, 1, "new-ridge")
        self.assertEqual(len(output["roofFaces"]), 2)
        self.assertEqual(output["lines"][0]["kind"], "ridge")
        self.assertEqual(set(output["lines"][0]["faces"]), {q["id"] for q in output["roofFaces"]})
        protected = {
            **graph,
            "lines": [line("established", [[5, 0], [5, 10]], ["left", "right"], "ridge")],
        }
        self.assertIsNone(wing.install(protected, joint, end, 1, "new-ridge"))

    def test_length_restoration_requires_two_faces_and_a_free_straight_edge(self):
        upper = Polygon([(0, 5), (10, 5), (10, 10), (0, 10)])
        lower = Polygon([(0, 0), (10, 0), (10, 5), (0, 5)])
        faces = {k: p.boundary.buffer(0.024) for k, p in (("upper", upper), ("lower", lower))}
        q = line("candidate", [[1, 5], [9, 5]], ["old", "faces"])
        restored = length_model.attach(q, {"lines": []}, faces, 1)
        self.assertEqual(set(restored["faces"]), set(faces))
        self.assertIsNone(length_model.attach(q, {"lines": [restored]}, faces, 1))
        self.assertIsNone(
            length_model.attach({**q, "points": [[1, 4], [9, 4]]}, {"lines": []}, faces, 1)
        )
