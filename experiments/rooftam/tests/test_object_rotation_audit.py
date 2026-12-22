import unittest

import numpy as np
from PIL import Image

from experiments.rooftam.object_rotation_audit import (
    Instance, compare_views, demo, run_same_raster, sam3_proposals,
)
from scripts.ml.sam3 import Sam3Proposal


class RotationAudit(unittest.TestCase):
    def setUp(self):
        self.valid = np.ones((11, 17), dtype=bool)
        self.mask = np.zeros_like(self.valid)
        self.mask[2:6, 4:9] = True

    def row(self, mask=None, kind="solar_panel"):
        return Instance(kind, self.mask if mask is None else mask, .9)

    def compare(self, a, b, *, k=1, valid=None, reference=None, reviewed=None):
        return compare_views(a, b, canonical_valid=self.valid,
                             transformed_valid=np.rot90(self.valid if valid is None else valid, k),
                             ccw_quarter_turns=k, reference=reference,
                             reference_reviewed_kinds=reviewed)

    def test_lossless_rectangular_native_views(self):
        for k in (1, 2, 3):
            self.assertEqual(self.compare([self.row()], [self.row(np.rot90(self.mask, k))], k=k)["mean_match_iou"], 1)

    def test_different_classes_and_duplicate_only_match_once(self):
        b = np.rot90(self.mask)
        self.assertEqual(self.compare([self.row()], [self.row(b, "skylight")])["mean_match_iou"], None)
        r = self.compare([self.row()], [self.row(b), self.row(b)])
        self.assertEqual((len(r["matches"]), r["unmatched_comparison"]), (1, 1))

    def test_partial_support_is_withheld_not_labelled_negative(self):
        valid = self.valid.copy()
        valid[:, 4:9] = False
        r = self.compare([self.row()], [], valid=valid)
        self.assertEqual(r["status"], "insufficient_support")
        self.assertEqual(r["canonical_withheld_low_support"], 1)
        self.assertEqual(r["unmatched_canonical"], 0)
        self.assertEqual(self.compare([], [])["status"], "no_detection_evidence")

    def test_known_boundary_rotation_and_exact_visibility_threshold(self):
        # Explicit expected pixel indices, not a second call to the transform under test.
        mask = np.zeros((11, 17), dtype=bool)
        mask[:3, 12:] = True
        rotated = np.zeros((17, 11), dtype=bool)
        rotated[:5, :3] = True
        valid = np.ones_like(rotated)
        valid[0, :] = False  # 12 / 15 = .8, still measurable.
        call = lambda: compare_views([self.row(mask)], [self.row(rotated)],
            canonical_valid=self.valid, transformed_valid=valid, ccw_quarter_turns=1)
        self.assertEqual(call()["mean_match_iou"], 1)
        valid[1, :] = False  # 9 / 15, below the exact same configured threshold.
        r = call()
        self.assertEqual(r["status"], "insufficient_support")
        self.assertEqual((r["canonical_withheld_low_support"], r["transformed_withheld_low_support"]), (1, 1))

    def test_class_counts_report_missing_without_masking_with_other_class(self):
        b = np.rot90(self.mask)
        r = self.compare([self.row(), self.row(kind="skylight")], [self.row(b), self.row(b)])
        self.assertEqual(r["by_kind"]["solar_panel"]["unmatched_right"], 1)
        self.assertEqual(r["by_kind"]["skylight"]["unmatched_left"], 1)

    def test_visible_missing_object_is_reported(self):
        r = self.compare([self.row()], [])
        self.assertEqual((r["status"], r["unmatched_canonical"], r["mean_match_iou"]), ("measured", 1, None))

    def test_stable_but_wrong_has_no_reference_match(self):
        r = demo()["cases"]
        self.assertAlmostEqual(r["one_pixel_drift"]["mean_match_iou"], .8)
        self.assertEqual(r["stable_but_wrong"]["mean_match_iou"], 1)
        self.assertEqual(r["stable_but_wrong"]["independent_reference"]["canonical"]["unmatched_reference"], 1)
        self.assertEqual(r["stable_but_wrong"]["independent_reference"]["transformed"]["mean_match_iou"], None)
        self.assertEqual(r["partial_support"]["status"], "insufficient_support")
        self.assertIsNone(r["partial_support"]["mean_match_iou"])

    def test_reference_scope_containment_and_complete_negative(self):
        with self.assertRaises(ValueError):
            self.compare([self.row()], [], reference=[])
        r = self.compare([self.row(), self.row(kind="skylight")], [],
                         reference=[], reviewed=["solar_panel"])["independent_reference"]
        self.assertEqual(r["canonical"]["unmatched_predictions"], 1)
        self.assertNotIn("skylight", r["canonical"]["by_kind"])
        self.assertEqual(r["not_scored"]["skylight"], "not_reviewed")

    def test_clipped_reference_does_not_turn_fragment_into_false_positive(self):
        fragment = self.mask.copy()
        fragment[:, 4:8] = False
        valid = self.valid.copy()
        valid[:, 4:8] = False
        r = self.compare([self.row(fragment)], [], valid=valid, reference=[self.row()],
                         reviewed=["solar_panel"])["independent_reference"]
        self.assertEqual(r["not_scored"]["solar_panel"], "insufficient_reference_support")
        self.assertEqual(r["canonical"]["status"], "not_scored")
        self.assertEqual(r["canonical"]["unmatched_predictions"], 0)

    def test_wrong_frame_and_empty_mask_fail(self):
        with self.assertRaises(ValueError):
            self.compare([self.row()], [self.row()])
        with self.assertRaises(ValueError):
            self.compare([self.row(np.zeros_like(self.mask))], [])

    def test_one_shot_reference_reused_for_each_rotation(self):
        rgb = np.repeat((self.mask * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        out = run_same_raster(
            Image.fromarray(rgb), lambda im: [self.row(np.asarray(im)[:, :, 0] > 0)],
            self.valid, reference=(r for r in [self.row()]),
            reference_reviewed_kinds=(k for k in ["solar_panel"]),
        )
        for r in out.values():
            s = r["independent_reference"]["transformed"]
            self.assertEqual((s["reference_count"], s["matched_count"], s["unmatched_predictions"]), (1, 1, 0))

    def test_real_addr_proposal_interface_adapted_without_running_a_model(self):
        images, calls = [], []
        class StubSegmenter:
            def encode_image(self, image):
                arr = np.asarray(image)
                images.append(arr.shape[:2])
                return arr[:, :, 0] > 0
            def proposals(self, features, prompt, size, threshold):
                calls.append((prompt, size, threshold))
                return [Sam3Proposal(features, .88, (0, 0, 0, 0))] if prompt == "solar panel" else []

        rgb = np.repeat((self.mask * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        runner = StubSegmenter()
        out = run_same_raster(Image.fromarray(rgb), lambda im: sam3_proposals(runner, im),
                              self.valid, turns=(1, 2, 3))
        self.assertEqual(images, [(11, 17), (17, 11), (11, 17), (17, 11)])
        self.assertEqual(len(calls), 8)
        self.assertTrue(all(c[2] == .45 for c in calls))
        self.assertTrue(all(v["mean_match_iou"] == 1 for v in out.values()))
