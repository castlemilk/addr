"""Safety and geometry tests for independent component scoring."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from scripts.ml import eave_context as engine
from scripts.ml.training import offer_eave_context as offer
from scripts.ml.training import reviewed_eave_context as review
from scripts.ml.training import train_eave_context as policy
from shapely import Polygon, box
from shapely.affinity import translate


class TestComponentRegistration(TestCase):
    def setUp(self):
        self.p = box(25, 25, 105, 80)
        self.mask = np.zeros((128, 156), np.uint8)
        self.rgb = np.zeros((*self.mask.shape, 3), np.uint8)
        self.scene = SimpleNamespace(im=self.rgb, cache={})
        for i in range(3):
            self.scene.cache["s" + str(i)] = np.array([], dtype="f")
            self.scene.cache["p" + str(i)] = np.empty((0, *self.mask.shape), np.uint8)

    def masks(self, i, *ps):
        self.scene.cache["s" + str(i)] = np.full(len(ps), 0.9, dtype="f")
        self.scene.cache["p" + str(i)] = np.array(
            [engine.raster(p, self.mask.shape) * 255 for p in ps], np.uint8
        )

    def test_translation_only_moves_image_sampling(self):
        shifted = translate(self.p, 6, -3)
        self.masks(0, shifted)
        self.rgb[engine.raster(shifted, self.mask.shape)] = 200
        view = engine.register(self.scene, self.p, 0.1)
        np.testing.assert_allclose(view.shift, [0.6, -0.3], atol=0.155)
        self.assertEqual(self.p.bounds, (25, 25, 105, 80))
        self.assertEqual(len(view.detail["withoutSideM"]), 4)

    def test_plain_scene_does_not_invent_movement_or_regions(self):
        view = engine.register(self.scene, self.p, 0.1)
        self.assertEqual(view.detail["shiftM"], [0, 0])
        self.assertFalse(offer.layer_vectors(self.scene, {}, self.p, 0.1, view.shift))

    def test_cover_and_main_have_no_double_area(self):
        cover = box(52, 79, 84, 104)
        self.masks(0, self.p, cover)
        self.masks(1, cover)
        shapes = offer.layer_vectors(self.scene, {}, self.p, 0.1, np.zeros(2))
        self.assertEqual([z["role"] for z in shapes], ["target", "possible cover"])
        self.assertLess(
            Polygon(*shapes[0]["shape"]).intersection(Polygon(*shapes[1]["shape"])).area, 1.0e-6
        )
        self.assertEqual(self.p.area, 4400)

    def test_agreeing_prompts_do_not_duplicate_the_same_cover(self):
        self.masks(0, self.p)
        self.masks(1, self.p)
        self.assertEqual(len(offer.layer_vectors(self.scene, {}, self.p, 0.1, np.zeros(2))), 1)

    def test_neighbour_and_opening_cannot_be_joined(self):
        near = box(107, 25, 139, 81)
        self.assertEqual(offer.safety(self.p, box(25, 25, 107, 80), 0.1, [near]), "neighbour")
        open_space = self.p - box(44, 31, 56, 38)
        self.assertEqual(offer.safety(open_space, self.p, 0.1, []), "opening")

    def test_rank_excludes_blocked_first_choice(self):
        r = dict(
            x=np.array([[0.7, 0.5, 0.03], [1.0, 0.5, 0.02], [5, 0.6, 0.08]]),
            names=["gap", "delta", "relative"],
        )
        self.assertEqual(
            policy.ranked(r, np.array([1, 0.5, 2]), np.array([True, False, False])), [1]
        )

    def test_matching_a_shift_does_not_justify_a_false_cut(self):
        self.assertFalse(
            policy.usable(
                dict(iou=0.99, gap=0.2, falseAdd=False, falseCut=True, net=3),
                dict(iou=0.84, gap=1.0),
            )
        )

    def test_extension_meets_return_instead_of_tree_side_extreme(self):
        v = [[[6, 10], [7, 7], [5, 5], [5, 1], [0, 1], [0, 11], [3, 10.5], [5, 10], [6, 10]], []]
        fitted = [[[0, 1], [6, 1], [7, 9], [0, 11], [0, 1]], []]
        p = review.reviewed_tip(v, fitted)
        self.assertTrue(p.is_valid)
        x, y = p.exterior.coords[2]
        self.assertAlmostEqual(y, 11 - 0.2 * x)
