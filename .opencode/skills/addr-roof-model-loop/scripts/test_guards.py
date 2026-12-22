"""Offline counterexamples for the two read-only checks. No scene or cache required."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from check_weights import audit, limits
from replay_edges import challenge, check_rows, verify_csv


class WeightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name) / "parent.npz"
        self.trial = Path(tmp.name) / "trial.npz"
        self.data = {"w2": np.eye(3, dtype="f4"), "order": np.arange(3)}
        np.savez(self.parent, **self.data)
        self.pin = hashlib.sha256(self.parent.read_bytes()).hexdigest()
        self.allow = limits(["w2@1:1:0.05"])

    def compare(self, **changes):
        np.savez(self.trial, **(self.data | changes))
        return audit(self.parent, self.trial, self.pin, self.allow)

    def test_pinned_edit_round_trip(self):
        self.data["w2"][2, 1] += 0.03
        result = self.compare()
        self.assertEqual(result["edits"]["w2"]["at"], (2, 1))
        self.assertEqual(result["parent"], hashlib.sha256(self.parent.read_bytes()).hexdigest())
        self.assertEqual(result, audit(self.parent, self.trial, self.pin, self.allow))

    def test_changed_parent(self):
        self.pin = "0" * 64
        with self.assertRaisesRegex(ValueError, "Parent hash"):
            self.compare()

    def test_wrong_class_and_frozen_state(self):
        self.data["w2"][1, 0] -= 0.01
        with self.assertRaisesRegex(ValueError, "Unexpected output"):
            self.compare()
        with self.assertRaisesRegex(ValueError, "Protected array"):
            self.compare(w2=np.eye(3, dtype="f4"), order=np.arange(3)[::-1])

    def test_excessive_edits(self):
        for delta in ([0.2, 0], [0.01, 0.01]):
            self.data["w2"][[0, 2], 1] = delta
            with self.assertRaisesRegex(ValueError, "Outside edit budget"):
                self.compare()

    def test_unsafe_or_empty_edits(self):
        for change in (
            {},
            {"w2": np.ones(3)},
            {"w2": np.eye(3)},
            {"w2": np.full((3, 3), np.nan)},
            {"new": np.zeros(1)},
            {"w2": np.array([None], dtype=object)},
        ):
            with self.subTest(keys=list(change)), self.assertRaises(ValueError):
                self.compare(**change)


def row(uid="ID_ABCDEFGH", kind="level"):
    score = {"iou": 0.8, "recovered": False, "false": False, "neighbour": False}
    return {
        "group": "demo",
        "index": 0,
        "uid": uid,
        "kind": kind,
        "change": False,
        "question": False,
        "before": score,
        "after": score.copy(),
    }


class ReplayTests(unittest.TestCase):
    def test_intact_pair_is_one_building_with_two_trials(self):
        self.assertEqual(check_rows([row(), row(kind="intact")]), [])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            check_rows([row(), row()])

    def test_gain_cannot_hide_lost_recovery(self):
        good, bad = row(), row("ID_IJKLMNOP")
        good["after"].update(iou=0.99, recovered=True)
        bad["before"]["recovered"] = True
        bad["after"].update(iou=0.79, false=True)
        reasons = {reason for _, reason in check_rows([good, bad])}
        self.assertEqual(reasons, {"attachment", "lost recovery", "lower overlap"})

    def test_unassigned_question_cannot_change_a_roof(self):
        case = row()
        case["question"] = True
        case["after"]["iou"] = 0.9
        with self.assertRaisesRegex(ValueError, "question"):
            check_rows([case])

    def test_no_credit_for_a_draft_and_no_silent_case_substitution(self):
        with self.assertRaisesRegex(ValueError, "Failed improve"):
            challenge([row()], "ABCDEFGH", "improve")
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            challenge([row(), row("ID_ABCDEFGH-2")], "ABCDEFGH", "unchanged")

    def test_missing_score_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "scores.csv"
            file.write_text("group,index,uid,kind\n")
            with self.assertRaises(ValueError):
                verify_csv(file, [row()])
