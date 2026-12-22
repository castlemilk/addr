import numpy as np
from PIL import Image
from scripts.ml import pitch_junction_evidence as evidence
from scripts.ml import pitch_junction_spans as spans
from scripts.ml import valley_span_replacement as swap
from scripts.ml import wing_valley_spans as wing
from shapely.geometry import LineString, Polygon, box


def test_returning_eave_must_join_inside_roof_and_not_cross_a_hole():
    roof = Polygon(
        [(0, 0), (75, 0), (75, 35), (50, 35), (50, 70), (0, 70)],
        holes=[[(33, 32), (40, 32), (40, 39), (33, 39)]],
    )
    prior = [dict(kind="ridge", points=[[18, 12], [24, 45]])]
    xy, _ = wing.candidates(roof, 0.2, prior)
    assert len(xy)
    assert all(roof.buffer(0.001).covers(LineString(q)) for q in xy)
    assert all(np.allclose(q[0], [50, 35]) for q in xy)
    assert len(wing.candidates(box(0, 0, 75, 70), 0.2, prior)[0]) == 0


def test_segment_votes_recover_a_span_without_endpoint_peaks():
    plane = np.zeros((6, 128, 128), np.float32)
    for x in range(30, 91):
        plane[0, 60, x] = 0.95
        plane[2, 60, x] = (60 - x) / 32
        plane[4, 60, x] = 60 / 64
    props = spans.decoded(plane)
    assert any(np.allclose(np.stack((a, b)), [[30, 60], [90, 60]], atol=0.25) for a, b in props)


def test_only_independent_capture_counts_as_a_second_view():
    photo = Image.new("RGB", (40, 40), (50, 50, 50))
    other = photo.copy()
    other.putpixel((9, 10), (55, 50, 50))
    assert evidence.independent_view(photo, [photo.copy()]) is None
    assert evidence.independent_view(photo, [other]) is other


def test_replace_one_span_without_drawing_a_duplicate_or_mutating_the_parent():
    old = dict(kind="valley", points=[[0, 0], [10, 0]])
    candidate = dict(kind="valley", points=[[0, 0], [12, 0]], score=0.93)
    opts = swap.alternatives([old], [candidate], 1)
    assert len(opts) == 1
    assert swap.apply([old], opts, 1, 0.94, 0) == [old]
    fixed = swap.apply([old], opts, 1, 0.9, 0.2)
    assert len(fixed) == 1 and fixed[0]["points"] == candidate["points"]
    assert old["points"] == [[0, 0], [10, 0]]
    blocker = dict(kind="ridge", points=[[11, -2], [11, 2]])
    assert not swap.alternatives([old, blocker], [candidate], 1)
