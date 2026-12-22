import unittest

from scripts.ml.training.audit_verified_ridge_lengths import single_matches


class PairedLengthTest(unittest.TestCase):
    def test_one_stroke_on_the_cap_gets_credit_once_even_with_three_reference_edges(self):
        refs = [[[0, offset], [10, offset]] for offset in (-0.25, 0, 0.25)]
        lines = [{"kind": "ridge", "points": [[0, 0], [10, 0]]}]
        count, metres = single_matches(refs, lines, 1)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(metres, 10)

    def test_two_separate_crests_keep_their_own_lengths(self):
        refs = [[[0, offset], [10, offset]] for offset in (0, 2)]
        lines = [{"kind": "ridge", "points": p} for p in refs]
        self.assertEqual(single_matches(refs, lines, 1), (2, 20))
