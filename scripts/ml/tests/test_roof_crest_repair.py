"""Regression checks for reconstructed wings and a lost valley between two faces."""

from types import SimpleNamespace

import numpy as np
import pytest
from scripts.ml import roof_crest_repair as repair
from scripts.ml import roof_wing_assembly as wings
from shapely import union_all
from shapely.geometry import LineString, Polygon, box


def graph(regions, lines=(), peaks=()):
    return dict(
        roofFaces=[repair.segment.face_data(p, i, 1.0) for i, p in enumerate(regions)],
        lines=[
            dict(id="line-" + str(i), kind=k, points=p, faces=faces)
            for i, (k, p, faces) in enumerate(lines)
        ],
        apexes=[dict(id="peak-" + str(i), point=p) for i, p in enumerate(peaks)],
        visibleSeams=[],
    )


def test_lost_valley_is_inserted_on_two_faces_without_removing_a_real_ridge():
    a, b, c = box(0, 0, 3, 6), box(3, 0, 7, 6), box(7, 0, 10, 6)
    ridge = ("ridge", [[3, 0], [3, 6]], ["face-1", "face-2"])
    valley = ("valley", [[7, 0], [7, 6]], ["face-2", "face-3"])
    two = graph([a, b.union(c)], [ridge], [[3, 0]])
    three = graph([a, b, c], [ridge, valley], [[3, 0]])
    result = repair.restore(box(0, 0, 10, 6), 1, two, three)
    assert {q["kind"] for q in result["lines"]} == {"ridge", "valley"}
    assert len(result["apexes"]) == 1
    faces = {f["id"]: Polygon(f["ring"], f["holes"]) for f in result["roofFaces"]}
    assert union_all(list(faces.values())).equals(box(0, 0, 10, 6))
    for line in result["lines"]:
        assert len(set(line["faces"])) == 2
        assert all(faces[i].boundary.covers(LineString(line["points"])) for i in line["faces"])
    assert repair.restore(box(0, 0, 10, 6), 1, three, two) is None
    assert not repair.points(two, "valley").size


def test_generated_subpixel_crease_and_detached_summit_are_deferred():
    faces = ["face-1", "face-2"]
    candidate = graph(
        [],
        [("ridge", [[0, 0], [0.4, 0]], faces), ("ridge", [[4, 0], [4, 4]], faces)],
        [[0, 0], [4, 4]],
    )
    kinds = np.array([0, 0, 3, 3])
    keep = repair.decisions(
        "return-aerial-fascia-height", kinds, np.ones(4), candidate, [0.1] * 4, 1.0
    )
    assert keep.tolist() == [False, True, False, True]
    assert repair.decisions("previous", kinds, np.ones(4), candidate, [0.1] * 4, 1.0).all()


def test_opposing_eaves_create_a_pitched_gable_with_a_full_length_crest():
    roof = box(-6, -3, 6, 3)
    field = SimpleNamespace(roof=roof, g=0.15, origin=np.array([15.0, 25.0]))
    w = wings.Wing(
        np.array([1.0, 0]),
        np.zeros(2),
        3.0,
        np.array([[-6.0, 0], [6.0, 0]]),
        10.0,
        np.ones(5, bool),
    )
    drawing = wings.build(field, [w], True, "gable")
    assert len(drawing["roofFaces"]) == 2
    assert len(drawing["lines"]) == 1 and drawing["lines"][0]["kind"] == "ridge"
    assert np.linalg.norm(np.diff(drawing["lines"][0]["points"], axis=0)) * 0.15 == pytest.approx(
        12
    )
    assert len(drawing["apexes"]) == 2
    assert all(Polygon(f["ring"]).area > 0 and f["slopeDeg"] > 0 for f in drawing["roofFaces"])


def test_full_span_reward_distinguishes_a_stub_and_an_offset_double():
    ref = np.array([[0.0, 0.0], [8.0, 0.0]])

    def score(a, b):
        q = graph([], [("valley", [a, b], ["face-1", "face-2"])])
        return repair.retention([ref], q, [True], 1)

    assert score([0, 0], [8, 0]) == pytest.approx(1.0)
    assert score([0, 0], [1, 0]) <= 0.13
    assert score([0, 1], [8, 1]) < 0.01


def test_selector_can_restore_a_missing_prior_valley_without_replacing_the_other_crests():
    roof = box(0, 0, 8, 6)
    joined = graph([roof])
    earlier = graph(
        [box(0, 0, 4, 6), box(4, 0, 8, 6)],
        [("valley", [[4, 0], [4, 6]], ["face-1", "face-2"])],
    )
    options = [
        ("previous", joined, [], np.array([], int)),
        ("earlier", earlier, [[]], np.array([2])),
    ]
    policy = dict(
        thresholds=[0.2] * 4,
        extraCost=[0.3] * 4,
        weights=[1] * 4,
        margin=0.2,
        valleyLoss=1.0,
        wingSupport=0.0,
        retention=1.0,
    )
    i, mask = repair.release(options, [np.array([]), np.array([0.08])], policy, 1.0)
    assert i == 1 and mask.tolist() == [True]
    i, _ = repair.release(
        options, [np.array([]), np.array([0.08])], {**policy, "retention": 0}, 1.0
    )
    assert i == 0


def test_end_wall_detection_uses_native_pixels_in_either_axis_direction():
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (170, 110), "#203326")
    pen = ImageDraw.Draw(im)
    pen.rectangle((25, 20, 145, 90), fill="#87594c")
    pen.rectangle((25, 55, 145, 90), fill="#92624f")
    pen.line((25, 55, 145, 55), fill="#d7a680", width=2)
    geom = SimpleNamespace(g=0.10, origin=np.array([85.0, 55.0]), roof=box(-6, -3.5, 6, 3.5))
    for direction in (-1, 1):
        ends = np.array([[-6.0, 0], [6.0, 0]]) * direction
        wing = wings.Wing(
            np.array([float(direction), 0]), np.zeros(2), 3.5, ends, 8.0, np.ones(5, bool)
        )
        fit, caps = wings.photographed_ends(im, geom, [wing])
        assert len(caps) == 1 and len(caps[0]) == 2
        assert abs(fit[0].axis[0]) > 0.99
        assert all(0 <= depth <= 1.26 for depth, _ in caps[0])


def test_full_gable_proposal_requires_two_directions_and_an_empty_crest_network():
    faces = ["face-1", "face-2"]
    base = graph([])
    candidate = graph(
        [],
        [
            ("ridge", [[0.0, 0.0], [10.0, 0.0]], faces),
            ("ridge", [[0.0, 0.0], [0.0, 8.0]], faces),
        ],
        [[10.0, 0.0]],
    )
    x = np.zeros((3, 68))
    x[:2, -2] = [10, 8]
    x[:, -1] = 0.9
    x[:, 49] = 0.22
    x[2, 31] = 1
    kinds = np.array([0, 0, 3])
    opts = [
        ("previous", base, np.empty((0, 68)), np.array([], int)),
        ("return-combined-fascia-height", candidate, x, kinds),
    ]
    probs = [np.array([]), np.full(3, 0.4)]
    i, keep, _ = repair.fascia.review(opts, probs, 0.1)
    assert i == 1 and keep.tolist() == [True, True, True]
    candidate["lines"][1]["points"] = [[0.0, 2.0], [8.0, 2.0]]
    assert repair.fascia.review(opts, probs, 0.1) is None
    candidate["lines"][1]["points"] = [[0.0, 0.0], [0.0, 8.0]]
    base["apexes"] = [{"point": [0, 0]}]
    assert repair.fascia.review(opts, probs, 0.1) is None
