"""Regression checks for hidden corners, true returns and offset estimation."""

from unittest import TestCase

import numpy as np
from scripts.ml import eave_bearings as geom
from scripts.ml.training import predict_eave_bearings as pred
from scripts.ml.training import train_eave_bearings as train
from scripts.ml.training.offer_run_offsets import safety
from scripts.ml.training.predict_run_offsets import resolve
from shapely import Polygon
from shapely.affinity import translate


class Constant:
    def predict(self, x):
        return np.full(len(x), 0.3)


class BearingTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((155, 170, 4), dtype="f")
        self.p = Polygon([(25, 25), (105, 25), (105, 85), (25, 85)])
        self.net = Constant()

    def test_coherent_motion_uses_other_sides(self):
        normals = geom.spans(self.p)[2]
        delta = np.array([0.60, -0.45])
        rating = np.exp(-0.5 * ((normals @ delta - geom.TRACK[:, None]) / 0.12) ** 2).T
        rating[0] = rating[0, ::-1]
        shifts, support = geom.align(rating, normals, np.ones(4) * 7)
        np.testing.assert_allclose(shifts[1], delta, atol=0.001)
        self.assertGreater(support[1], 0)

    def test_blank_and_invalid(self):
        fit, options = geom.candidates(self.p, self.frame, 0.12, self.net)
        np.testing.assert_allclose(fit.shift, 0)
        self.assertEqual(fit.consensus, 0)
        self.assertFalse(options)
        with self.assertRaises(ValueError):
            geom.candidates(Polygon(), self.frame, 0.12, self.net)

    def test_contour_clipped_by_canopy(self):
        p = Polygon([(25, 25), (105, 25), (105, 85), (25, 85), (25, 44), (29, 37), (35, 33)])
        # Replace the run across the occluded corner.
        p = Polygon(list(p.exterior.coords)[1:-1] + [(42, 25)])
        _, options = geom.candidates(p, self.frame, 0.12, self.net)
        self.assertTrue(
            any(q.hausdorff_distance(self.p) < 0.01 for k, q, _ in options if k == "frame")
        )

    def test_opposite_flank_and_both_ends(self):
        p = Polygon([(25, 25), (105, 25), (105, 93), (25, 77)])
        v, t, n, d = geom.spans(p)
        fit = geom.Fit(0, 0, 1, 0.9, np.zeros((5, 2)), np.zeros(5))
        lines = [
            z
            for k, i, z in geom.families(p, self.frame, 0.1, fit, self.net)
            if k == "turn" and i == 2
        ]
        self.assertTrue(any(Polygon(z).hausdorff_distance(self.p) < 0.01 for z in lines))
        self.assertTrue(all(np.array_equal(z[:2], v[:2]) for z in lines))

    def test_false_frame_shortcut_does_not_trigger_fallback(self):
        rules = {"branches": {k: {"threshold": 0.4} for k in ["edge", "frame"]}}
        row = [
            dict(score=0.9, simple=0, visual=0, kind="frame", block="neighbour"),
            dict(score=0.6, simple=0.2, visual=0.31, kind="direct", block=""),
        ]
        picks, reason = pred.choose(row, rules)
        self.assertIsNone(picks["final"])
        self.assertEqual(reason, "neighbour")
        self.assertEqual(picks["edge"], 1)
        self.assertEqual(pred.choose(row[1:], rules)[0]["final"], 0)
        self.assertIsNone(pred.choose([], rules)[0]["final"])
        self.assertEqual(pred.choose([{**row[1], "score": 0.32}], rules)[1], "withheld edge")

    def test_protect_level_and_negative(self):
        q = Polygon(self.p.exterior, [[(45, 45), (50, 45), (50, 50), (45, 50)]])
        self.assertEqual(safety(q, self.p, 0.1, []), "opening")
        self.assertEqual(
            safety(self.p, translate(self.p, 2), 0.1, [translate(self.p, 83)]), "neighbour"
        )
        b = dict(falseAdd=False, falseCut=False, gap=0.28, loss=0, net=1, iou=0.96)
        for mode in ("camera", "shift", "intact"):
            self.assertEqual(train.targets(dict(mode=mode, base=b), dict(y=b)), [-1, 1])

    def test_two_expansions(self):
        rows = {
            k: dict(
                source=k,
                start=[list(translate(self.p, d).exterior.coords), []],
                peers=[(other, 0, 0)],
                g=0.1,
            )
            for k, d, other in [("a", 0, "b"), ("b", 88, "a")]
        }
        updates = {
            k: dict(picks=dict(final=1), final=[list(translate(self.p, d).exterior.coords), []])
            for k, d in [("a", 4), ("b", 84)]
        }
        resolve(rows, updates)
        self.assertTrue(
            all(
                v["picks"]["final"] is None and v["final"] == rows[k]["start"]
                for k, v in updates.items()
            )
        )


class LocalBridgeTests(TestCase):
    def test_narrow_gap_on_a_stepped_outline(self):
        from scripts.ml.eave_bridges import offers
        from scripts.ml.training.guard_eave_bearings import crosses_return

        p = Polygon(
            [
                (0, 0),
                (30, 0),
                (35, 6),
                (40, 10),
                (45, 12),
                (50, 10),
                (55, 6),
                (60, 0),
                (100, 0),
                (100, 50),
                (70, 50),
                (70, 100),
                (0, 100),
            ]
        )
        q = Polygon([(0, 0), (100, 0), (100, 50), (70, 50), (70, 100), (0, 100)])
        candidates = [s for s, _ in offers(p, 0.1)]
        self.assertTrue(any(s.equals(q) for s in candidates))
        self.assertTrue(all(not crosses_return(p, s) for s in candidates if s.equals(q)))

    def test_actual_recess_is_not_a_curved_gap(self):
        from scripts.ml.training.guard_eave_bearings import crosses_return

        p = Polygon([(0, 0), (30, 0), (30, 12), (60, 12), (60, 0), (100, 0), (100, 50), (0, 50)])
        q = Polygon([(0, 0), (30, 0), (60, 0), (100, 0), (100, 50), (0, 50)])
        self.assertTrue(crosses_return(p, q))
        self.assertTrue(crosses_return(p, translate(p, 1)))

    def test_rotating_without_sliding_preserves_far_vertices(self):
        from scripts.ml.eave_continuation import free_ends

        p = Polygon([(0, 0), (60, 0), (60, 95), (0, 95)])
        q = list(free_ends(p, 0.12, 0.09))
        self.assertGreater(len(q), 0)
        for s in q:
            pts = np.array(s.exterior.coords[:-1]) - np.array(p.exterior.coords[:-1])
            self.assertLessEqual(np.sum(np.any(abs(pts) > 1e-6, axis=1)), 2)
            self.assertTrue(np.all(np.min(abs(pts), axis=1) < 1.0e-6))
