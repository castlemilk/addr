"""Equal totals can conceal one newly broken roof."""

import unittest

from audit_eaves import check, check_overlap


def row(name, old, new):
    return {
        "code": name,
        "kind": "source",
        "values": {k: {"maxM": v} for k, v in (("input", 0.4), ("parent", old), ("review", new))},
    }


class PairedLossTests(unittest.TestCase):
    def test_different_drawings_on_one_photo_stay_distinct(self):
        rows = [{"group": "set", "uid": "same", "index": i, "layer": "drawing"} for i in range(2)]
        checks = [
            {**r, "status": "existing overlap", "before": 2, "after": 2, "added": 0} for r in rows
        ]
        data = {"lock": "x", "checks": checks}
        counts = check_overlap(data, rows, data)
        self.assertEqual((counts["existing"], counts["ids"]), (2, 1))
        checks[0].update(added=2, status="new overlap")
        self.assertEqual(len(check_overlap(data, rows, data)["added"]), 1)
        with self.assertRaises(ValueError):
            check_overlap(data, rows[::-1], data)

    def test_unchanged_total_can_lose_a_good_drawing(self):
        result = check("confirm_source", [row("a", 0.35, 0.46), row("b", 1.23, 0.14)])
        self.assertEqual(result["within"], 1)
        self.assertEqual(result["lost"], [("a", None)])
        self.assertEqual(result["gained"], [("b", None)])
        self.assertEqual(result["new_damage"], [("a", None)])

    def test_count_losses_below_the_cutoff_and_held_suggestions(self):
        result = check("confirm_source", [row("a", 0.12, 0.19), row("b", 0.37, 0.40)])
        self.assertFalse(result["new_damage"])
        self.assertFalse(result["lost"])
        self.assertEqual(result["worse"], [("a", None), ("b", None)])

    def test_invalid_pairs_do_not_pass(self):
        a = row("a", 0.21, 0)
        for values in ([a, a], [row("b", 0.2, float("nan"))], [row("d", -1, 0.3)]):
            with self.assertRaises(ValueError):
                check("confirm_source", values)
        with self.assertRaises(ValueError):
            check("confirm_cut", [a])
