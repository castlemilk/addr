"""The review must surface a lost drawing even if the pass count is unchanged."""

import unittest

from challenge_eaves import check_matrix, check_validation, paired


def drawing(i, start, before, after, overlap=0.90):
    return {
        "code": "same",
        "index": i,
        "values": {
            "input": {"maxM": start},
            "review": {"maxM": before},
            "chosen": {"maxM": after, "iou": overlap},
        },
    }


class TestChallenge(unittest.TestCase):
    def test_a_broken_validation_control_blocks_an_otherwise_good_review(self):
        record = {"veto": {}, "decision": "review"}
        check_validation(record, {"selected": {"results": {"clean": {"n": 2, "lost": 1}}}})
        self.assertEqual(record["decision"], "hold")
        self.assertEqual(record["veto"], {"validation_clean_losses": 1})

    def test_no_net_change_can_hide_both_win_and_loss(self):
        result = paired([drawing(1, 0.6, 0.6, 0.35), drawing(2, 0.6, 0.35, 0.36)])
        self.assertEqual(result["won"], [("same", 1)])
        self.assertEqual(result["lost"], [("same", 2)])
        self.assertEqual(result["hidden_by_overlap"], [("same", 2)])
        self.assertEqual(result["new_damage"], [])

    def test_subthreshold_damage_is_visible(self):
        result = paired([drawing(0, 0, 0, 0.1)])
        self.assertEqual(result["new_damage"], [("same", 0)])
        self.assertEqual(result["worse"], [("same", 0)])
        self.assertEqual(result["lost"], [])

    def test_repeated_and_nonfinite_records_fail(self):
        ok = drawing(1, 0, 0, 0)
        for rows in [
            [ok, ok],
            [drawing(1, 0, 0, float("nan"))],
            [drawing(2, 0, 0, 1, float("nan"))],
        ]:
            with self.assertRaises(ValueError):
                paired(rows)

    def test_each_building_needs_all_37_trials(self):
        kinds = ["clean"] + ["shift", "outward", "cut"] * 4 + ["short", "long"] * 12
        cases = {"fresh_" + k: [] for k in kinds}
        for i, k in enumerate(kinds):
            cases["fresh_" + k].append(drawing(i, 0, 0, 0))
        check_matrix(cases, {"same"})
        items = cases["fresh_short"]
        items.pop()
        with self.assertRaisesRegex(ValueError, "short"):
            check_matrix(cases, {"same"})
        items.append(items[0])
        with self.assertRaisesRegex(ValueError, "short"):
            check_matrix(cases, {"same"})
