import numpy as np
from PIL import Image
from scripts.ml import roof_line_field as field
from shapely.geometry import Polygon, box


def test_chip_keeps_courtyard_and_native_frame():
    photo = Image.new("RGB", (300, 200), (31, 66, 127))
    roof = Polygon(
        [(70, 40), (210, 40), (210, 155), (70, 155)],
        holes=[[(95, 70), (145, 70), (145, 115), (95, 115)]],
    )
    chip, origin, step = field.chip(photo, roof, 0.16)
    for xy, expected in [((78, 64), 255), ((120, 90), 0), ((175, 125), 255)]:
        x, y = np.rint((np.array(xy) - origin) / step).astype(int)
        assert chip[y, x].tolist() == [31, 66, 127, expected]


def test_uniform_field_adds_no_creases():
    roof = box(11, 11, 103, 103)
    pixels = np.zeros((128, 128, 4), np.uint8)
    points, features = field.segment_features(
        np.zeros((8, 128, 128), np.float32), pixels, roof, np.zeros(2), 1, 0.2, []
    )
    assert len(points) == len(features) == 0


def test_preserves_a_real_branch_and_suppresses_a_shifted_or_crossing_copy():
    prior = [dict(kind="ridge", points=[[5, 0], [5, 8]])]
    options = [
        dict(kind="valley", score=0.99, points=[[5, 0], [0, 4]]),
        dict(kind="ridge", score=0.92, points=[[5.32, 0], [5.32, 7.4]]),
        dict(kind="valley", score=0.91, points=[[1, 4], [9, 4]]),
        dict(kind="hip", score=0.49, points=[[5, 8], [11, 12]]),
    ]
    result = field.select(options, {k: 0.5 for k in field.KINDS}, 1, prior=prior)
    assert result == options[:1]
    assert prior == [dict(kind="ridge", points=[[5, 0], [5, 8]])]


def test_two_dates_must_support_same_role_and_both_ends():
    from scripts.ml import confirmed_roof_lines as check

    p = dict(kind="valley", points=[[2, 5], [8, 8]], score=0.98)
    t = {k: dict(anchor=1.01, paired=0.9) for k in field.KINDS}
    roof = box(0, 0, 10, 10)
    agree = dict(p, points=[[8.1, 8.1], [2.2, 5.1]], score=0.94)
    short = dict(p, points=[[2, 5], [5, 6.5]])
    for secondary, n in [([], 0), ([agree], 1), ([dict(agree, kind="hip")], 0), ([short], 0)]:
        obs = check.evidence(roof, 1, [], [p], secondary)
        assert len(check.select(obs, t)) == n


def test_identical_local_imagery_cannot_corroborate_itself(monkeypatch):
    from scripts.ml import query_roof_line_field as live

    photo = Image.new("RGB", (40, 40), "grey")
    different = Image.new("RGB", (40, 40), "white")
    seen = []
    monkeypatch.setattr(live.model, "additions", lambda *args: [])

    def observe(_image, views, *_args):
        seen.extend(views)
        return []

    monkeypatch.setattr(live.confirmation, "check", observe)
    live.trace(
        photo, box(5, 5, 35, 35), 1, {"views": [photo.copy(), different]}, [], confirmed=True
    )
    assert seen == [different]
