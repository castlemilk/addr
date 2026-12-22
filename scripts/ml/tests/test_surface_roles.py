"""A prompt, an address footprint and a physical roof section are different targets."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from scripts.ml import surface_roles as geom
from scripts.ml.training import decode_surface_roles as dec
from scripts.ml.training import scope_surface_roles as scope
from scripts.ml.training.data_level_contours import dump
from shapely import Polygon, box
from shapely.ops import unary_union


class TestSurfaceRoles(TestCase):
    def setUp(self):
        self.p = box(20, 20, 110, 95)
        self.hu = box(45, 30, 92, 65)
        self.layers = {k: np.zeros((150, 150, 3)) for k in ("context", "direct")}

    def scene(self, buildings, covers):
        scene = SimpleNamespace(cache={})
        for j, items in enumerate([buildings, covers]):
            scene.cache[f"p{j}"] = np.asarray(
                [geom.raster(q, (150, 150)) * 255 for q in items], "uint8"
            )
            scene.cache[f"s{j}"] = np.full(len(items), 0.92)
        return scene

    def test_same_prompt_and_subregion(self):
        scene = self.scene([self.p], [self.hu, self.p])
        masks = geom.proposals(scene, self.p, 0.1, self.layers)
        self.assertEqual(len(masks), 2)
        self.assertTrue(masks[0].shape.equals(self.p))

    def test_small_cover_is_target(self):
        scene = self.scene([self.p, self.hu], [self.hu])
        mask = geom.proposals(scene, self.hu, 0.1, self.layers)[0]
        self.assertTrue(mask.shape.equals(self.hu))

    def test_no_detection(self):
        self.assertEqual(geom.proposals(self.scene([], []), self.p, 0.1, self.layers), [])
        self.assertEqual(dec.isolated(self.p, [], 0.1)[0]["role"], "unknown")

    def test_disjoint_sheets_with_courtyard(self):
        p = self.p - box(60, 60, 75, 75)
        series = [
            {},
            *[
                dict(affiliation=t, shape=dump(b), use=None, scores=dict(attached=0.95))
                for t, b in [
                    ("attached", self.hu),
                    ("attached", box(55, 30, 96, 94)),
                    ("separate", self.p),
                ]
            ],
        ]
        layers = dec.isolated(p, series, 0.1)
        parts = [Polygon(*o["shape"]) for o in layers]
        self.assertFalse(any(o["index"] == 3 for o in layers))
        self.assertAlmostEqual(sum(o.area for o in parts), p.area)
        self.assertAlmostEqual((unary_union(parts) ^ p).area, 0)

    def test_no_bridge(self):
        q, _ = dec.panel(box(120, 40, 140, 70), self.p, 0.1)
        self.assertIsNone(q)

    def test_both_ends_and_neighbour(self):
        q, _ = dec.panel(box(110, 40, 140, 70), self.p, 0.1)
        self.assertAlmostEqual((q - self.p).area, 900)
        self.assertEqual(dec.safety(self.p, q, 0.1, [box(141, 60, 170, 90)]), "neighbour")

    def test_area_change_unlocks_no_external_mask(self):
        u = dict(
            feature=dict(inside=0.04, gap=0.05, contact=7, area=25),
            membership=dict(main=0.01, separate=0.01, attached=0.98),
            appearance=dict(garage=0.99, patio=0.01),
            scope={"outside cover": 0.82, "separate": 0.18},
            shape=dump(self.hu),
            source="building",
        )
        r = {"regions": [u, u]}
        layer = scope.decisions(r)[1]
        self.assertEqual(layer["affiliation"], "outside cover")
        self.assertEqual(layer["use"], "garage")
        self.assertEqual(len(dec.isolated(self.p, [{}, layer], 0.1)), 1)

    def test_damaged_plane(self):
        for seed in range(4):
            cut = scope.clipped(self.p, seed)
            self.assertTrue(self.p.covers(cut))
            f = scope.repair_features(cut, self.p, 0.1)
            self.assertGreater(f["gain"], 0.05)

    def test_original_scope_matters(self):
        b = box(109, 50, 130, 93)
        u = {"feature": {}}
        self.assertLess(scope.relation(u, b, self.p, 0.1)["inside"], 0.1)
        self.assertAlmostEqual(scope.relation(u, b, self.p | b, 0.1)["inside"], 1)

    def test_nested_observation_is_reversible(self):
        from scripts.ml.training.group_surface_roles import group

        layers = [
            dict(affiliation=role, shape=dump(shape))
            for role, shape in [
                ("main", self.p),
                ("outside cover", self.hu),
                ("outside cover", box(46, 45, 90, 65)),
                ("outside cover", box(66, 45, 110, 65)),
                ("attached", self.hu),
            ]
        ]
        parts = group(layers)
        self.assertEqual(parts["external"], [1, 3])
        self.assertEqual(parts["nested"], [dict(mask=2, parent=1, portion=1.0)])
        self.assertEqual(len(layers), 5)
