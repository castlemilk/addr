"""Exercises cut corners, lookalike returns and frozen comparison semantics."""

import unittest

import numpy as np
from scripts.ml import canopy_spans as cs
from scripts.ml.training import outer_canopy_spans as outer
from scripts.ml.training import rough_canopy_spans as rough
from scripts.ml.training import train_canopy_spans as train
from scripts.ml.training.data_level_contours import dump
from scripts.ml.training.judge_level_contours import score
from scripts.ml.training.offer_run_offsets import safety
from shapely import box
from shapely.affinity import rotate


class TestCanopySpans(unittest.TestCase):
    def setUp(self):
        self.g = 0.1
        self.home = box(0, 0, 100, 80)
        self.broken = self.home - box(83, 63, 110, 90)
        self.court = self.home - box(25, 60, 65, 90)

    def test_oblique(self):
        q = rotate(self.broken, 29, origin=(0, 0))
        y = rotate(self.home, 29, origin=(0, 0))
        self.assertTrue(
            any(m.shape.symmetric_difference(y).area < 0.01 for m in cs.generate(q, self.g))
        )

    def test_neighbour(self):
        self.assertEqual(
            safety(self.broken, self.home, self.g, [box(101, 75, 110, 85)]), "neighbour"
        )
        self.assertEqual(safety(self.broken, self.home, self.g, [box(110, 75, 120, 85)]), "")

    def test_holes(self):
        opening = box(25, 15, 50, 40)
        shapes = list(cs.generate(self.broken - opening, self.g))
        self.assertTrue(shapes)
        for s in shapes:
            self.assertEqual((s.shape & opening).area, 0)
            self.assertLess((self.broken - opening - s.shape).area * self.g**2, 0.013)

    def test_distinct_corner(self):
        f = outer.support(
            self.broken,
            self.broken.convex_hull,
            self.broken.minimum_rotated_rectangle,
            {"shape": dump(self.home)},
        )
        self.assertEqual(outer.guard(f), "")

    def test_court(self):
        f = outer.support(
            self.court,
            self.court.convex_hull,
            self.court.minimum_rotated_rectangle,
            {"shape": dump(self.home)},
        )
        self.assertEqual(outer.guard(f), "inner return")

    def test_overshoot(self):
        self.assertTrue(outer.guard(dict(outer=0.8, finished=0.67, fill=0.9)))

    def test_real_garden(self):
        self.assertIsNotNone(cs.shadow_return(self.court, self.g))
        self.assertIsNone(cs.shadow_return(self.home, self.g))

    def test_drop(self):
        image = np.ones((120, 120, 9), dtype="f")
        sampled = cs.samples(image, np.array([[4, 5], [100, 100]]), self.g, ([4, 5], 0.5))
        self.assertEqual(sampled[0, 3], 0)
        self.assertEqual(sampled[1, 3], 1)
        self.assertTrue(np.all(image == 1))

    def test_block_solid_roof(self):
        self.assertTrue(outer.route.reason(dict(veto="", appearance=dict(tree=0, roof=1))))
        self.assertEqual(outer.route.reason(dict(veto="neighbour", appearance={})), "neighbour")

    def test_indices_after_filter(self):
        from unittest.mock import patch

        proposal = dict(veto="", geometry={})
        with patch.object(train, "rank", return_value=[[dict(index=0)], []]):
            z = outer.score(
                {}, [dict(options=[dict(veto="neighbour"), proposal]), dict(options=[])]
            )
            self.assertEqual(z, [[dict(index=1)], []])

    def test_damage_families(self):
        for i in range(4):
            q, _ = cs.sever(self.home, self.g, 901 + i)
            self.assertTrue(q.is_valid and q.area < self.home.area)
        for kind in range(2):
            q, _ = rough.bite(self.home, self.g, np.random.default_rng(23), kind)
            self.assertTrue(q.is_valid and q.area < self.home.area)

    def test_controls(self):
        checks = score(
            dict(before=dump(self.court), other=dump(self.home)), dump(self.court), self.g, []
        )
        self.assertEqual(checks["before"]["maxM"], 0.0)
        self.assertTrue(checks["other"]["falseAdd"])
        self.assertGreater(checks["other"]["maxM"], 0.35)

    def test_reference_does_not_appear_in_features(self):
        data = dict(
            geometry=dict(area=1.0), appearance=dict(roof=0.4), truth=4, precision=0, error=17
        )
        self.assertEqual(train.describe(data, False), dict(area=1.0))
        self.assertEqual(train.describe(data, True), dict(area=1.0, roof=0.4))

    def test_no_wrong_split(self):
        with self.assertRaises(ValueError):
            train.fit([{"role": "check"}], False)
        with self.assertRaises(ValueError):
            train.sweep([{"role": "check"}], [[]], False)
