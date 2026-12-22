import unittest

from review_frames import assess, border, cross_capture


def row(name):
    return {
        "code": name,
        "sha": "b" * 64,
        "g": 0.1,
        "ring": [[10, 30], [50, 30], [50, 50], [10, 50]],
    }


def frame(**changes):
    return {
        "transform": [[2, 0, 10], [0, 2, 10]],
        "size": [100, 100],
        "origin": [300, 400],
        "sha": "b" * 64,
        "source": "original",
        "px": [0, 0],
        "status": "close",
        **changes,
    }


class ReviewTests(unittest.TestCase):
    def test_offset_can_survive_perfect_agreement(self):
        a = row("one")
        b = row("two")
        b["ring"] = [[15, 30], [50, 30], [50, 50], [15, 50]]
        x = assess([a, b], {"one": frame(px=[0, 6]), "two": frame()})
        self.assertEqual(x["rows"][0]["border"], ["left"])
        self.assertEqual(
            x["counts"], {"check offset": 1, "possible crop edge": 1, "mixed neighbours": 2}
        )
        self.assertEqual(b["ring"][0], [15, 30])

    def test_single_point_touch_and_missing_source(self):
        a = row("one")
        a["ring"][0][0] = 27
        self.assertFalse(assess([a], {"one": frame()})["rows"][0]["flags"])
        self.assertEqual(
            assess([a], {"one": {"sha": a["sha"]}})["counts"], {"missing original": 1}
        )

    def test_crop_survives_float_error_but_not_distant_parallel_line(self):
        for x, expected in [(210.00002, ["right"]), (242, [])]:
            points = [[48, 25], [x, 25], [x, 55], [48, 55]]
            self.assertEqual(border(points, frame()), expected)

    def test_common_grid_alone_allows_overlap_test(self):
        a, b = row("one"), row("two")
        m = {"one": frame(), "two": frame(origin=[320, 400], source="another")}
        self.assertEqual(cross_capture([a, b], m)[0]["fraction"], [0.5, 0.5])
        m["two"]["origin"] = None
        with self.assertRaises(ValueError):
            cross_capture([a, b], m)

    def test_reject_stale_and_invalid(self):
        for bad in [
            frame(sha="a" * 64),
            frame(transform=[[1, 1, 0], [2, 2, 0]]),
            frame(px=[0, float("nan")]),
        ]:
            with self.assertRaises(ValueError):
                assess([row("one")], {"one": bad})
        with self.assertRaises(ValueError):
            assess([], {})


if __name__ == "__main__":
    unittest.main()
