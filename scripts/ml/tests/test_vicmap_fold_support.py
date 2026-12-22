import numpy as np
from scripts.ml import vicmap_fold_support as model
from scripts.ml import vicmap_seam_candidates as seams
from scripts.ml.training import mooroolbark_vicmap_corpus as corpus
from shapely.geometry import Polygon


def test_shared_archive_pixels_and_source_frames_stay_out_of_training():
    def row(uid, scope, bounds, frame):
        return dict(id=uid, scope=scope, bounds=bounds, rings=[], frame=frame)

    signed = row("test", "signed-fold-test", [0, 0, 45, 70], "original")
    same_tile = row("other roof", "human-eave", [90, 120, 150, 180], "second frame")
    same_frame = row("other address", "unlabelled-address", [320, 420, 380, 470], "original")
    separate = row("separate", "human-eave", [2400, 400, 2480, 460], "new")
    corpus.split([separate, same_tile, signed, same_frame])
    assert signed["split"] == "test"
    assert same_frame["split"] == same_tile["split"] == "excluded-overlap"
    assert separate["split"] in ("train", "validation")


def test_concave_roof_elbow_is_independent_of_ring_winding():
    coords = [(0, 0), (12, 0), (12, 7), (7, 7), (7, 12), (0, 12)]
    paths = np.array([[[7.0, 7.0], [3.0, 3.0]], [[0.0, 0.0], [3.0, 3.0]]])
    first = model.Corners(Polygon(coords), 1).descriptors(paths)
    other = model.Corners(Polygon(coords[::-1]), 1).descriptors(paths)
    np.testing.assert_allclose(first, other)
    assert first[0, 3] > 0.99
    assert first[1, 2] > 0.99


def test_optical_proposals_cannot_duplicate_an_existing_line_or_cross_its_midspan():
    lines = [dict(id="a", kind="ridge", points=[[1.0, 4.0], [8.0, 4.0]])]
    paths = np.array(
        [
            lines[0]["points"],
            [[1.0, 4.03], [7.8, 4.05]],
            [[4.0, 1.0], [4.0, 9.0]],
            [[8.0, 4.0], [11.0, 7.0]],
        ]
    )
    classes = ["hip", "none", "ridge", "valley"]
    probabilities = np.array(
        [
            [0.01, 0.01, 0.97, 0.01],
            [0.01, 0.01, 0.97, 0.01],
            [0.97, 0.01, 0.01, 0.01],
            [0.97, 0.01, 0.01, 0.01],
        ]
    )
    out = seams.select(
        lines, paths, probabilities, classes, 1, dict(drop=1.01, add=0.7, rename=1.01)
    )
    assert [row["id"] for row in out] == ["a", "optical-3"]


def test_nearby_true_parallel_crests_with_separate_ends_can_coexist():
    a = np.array([[1.0, 2.0], [8.0, 2.0]])
    b = a + [0, 1.2]
    assert not model.overlaps(a, b, 0.55)
    assert not seams.crossing(a, b, 1)
