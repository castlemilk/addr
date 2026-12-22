"""Check weak supervision, roof topology, and separation of native review evidence."""

import numpy as np
import pytest
from scripts.ml import fieldwork_review
from scripts.ml import vicmap_fold_additions as additions
from scripts.ml import vicmap_fold_field as field
from scripts.ml.training import calibrate_vicmap_review_drawing as review
from scripts.ml.training import learn_vicmap_crossings as crossing
from scripts.ml.training import merge_vicmap_fold_recovery as merge
from scripts.ml.training import train_vicmap_fold_field as train


def test_partial_annotation_only_supervises_evidence_and_records_endpoints():
    s = field.SIDE
    frame = dict(origin=np.zeros(2), scale=1, g=0.2, mask=np.ones((s, s), np.uint8))
    marks = [
        dict(kind="ridge", points=[[16, 24], [68, 24]]),
        dict(kind="none", points=[[21, 64], [64, 64]]),
    ]
    y = field.targets(frame, marks, False)
    assert y[6, 90, 90] < 1e-5
    assert y[6, 64, 40] == 1 and y[0, 64, 40] < 0.01
    assert y[3, 24, 16] == y[3, 24, 68] == 1
    assert y[3, 24, 42] < 0.01 and y[0, 24, 42] == 1
    assert y[4, 24, 42] == pytest.approx(1)
    assert field.targets(frame, marks, True)[6, 90, 90] == 1


@pytest.mark.parametrize("turn,flip", [(0, True), (1, False), (3, True), (2, False)])
def test_tangent_rotation_and_reflection(turn, flip):
    class Draw:
        def integers(self, _):
            return turn

        def random(self):
            return 0.0 if flip else 1.0

        def uniform(self, lo, hi):
            return (lo + hi) / 2

    x = np.zeros((6, 10, 10), "float32")
    y = np.zeros((8, 10, 10), "float32")
    y[4:6] = np.array([0.6, 0.8])[:, None, None]
    _, final = field.augment(x, y, Draw())
    np.testing.assert_allclose(
        final[4:6, 5, 5], np.array([0.6, -0.8 if flip else 0.8]) * (-1) ** turn
    )


def test_offset_line_does_not_inherit_stepped_eave_consensus():
    seam = np.array([[0.0, 0.0], [6.0, 4.0]])
    paths = np.array([seam, seam + [0, 2.2]])
    features = additions.shape_features(paths, [(seam[None], np.array([2]))] * 3, 1.0)
    assert features[0, 2] == pytest.approx(1.0) and features[0, 5] == pytest.approx(1.0)
    assert features[1, 2] < 0.01 and not features[:, :2].any()


def test_additive_option_preserves_existing_lines_and_blocks_duplicates_and_crosses():
    roof = [dict(kind="ridge", points=[[0, 2], [10, 2]])]

    def line(points, score):
        return dict(kind="hip", points=points, score=score, source="learned native fold addition")

    duplicate = line([[0, 2.1], [10, 2.1]], 0.99)
    cross = line([[5, -4], [5, 8]], 0.95)
    to_end = line([[10, 2], [12, 5]], 0.70)
    assert merge.extend(roof, [to_end, duplicate, cross], 1.0) == [*roof, to_end]
    assert len(roof) == 1
    assert (
        additions.draw(
            [],
            np.array([to_end["points"]]),
            np.array([[0.01, 0.97, 0.01, 0.01]]),
            np.ones(1),
            1.0,
            0.02,
            dict(clean=False, pitched=0.6),
        )
        == []
    )


def test_native_fold_receipt_requires_same_scene_object_and_source():
    sha = "1" * 64
    meta = dict(
        kind="review-proposal",
        family=fieldwork_review.ROOF_GRAPH_FAMILY,
        reviewScope="roof-fold",
        trainingEligible=False,
        sceneId="vicmap-scene",
        sourceObjectId="roof-7",
        physicalRoofId="vicmap-scene/roof-7",
        sourceCropSha256=sha,
        worklist="independent-roof-graph",
        base=dict(modelSignature="a" * 64, imageSha256=sha),
        crop=dict(
            x0=0,
            y0=0,
            width=320,
            height=160,
            sourceWidth=320,
            sourceHeight=160,
            sourceImageSha256=sha,
        ),
    )
    item = dict(
        adapter="image",
        metadata=dict(addr=meta),
        annotations=[],
        source=dict(url=f"/api/v1/assets/{sha}", sha256=sha, width=320, height=160),
    )
    assert fieldwork_review._roof_graph_receipt(item)
    meta["sourceObjectId"] = "roof-9"
    assert not fieldwork_review._roof_graph_receipt(item)


@pytest.mark.parametrize("role", ["human", "check", "added-check", "ch-check"])
def test_heldout_roof_strokes_are_inaccessible_to_training(role):
    with pytest.raises(ValueError, match="held-out"):
        train.labels(role, {})


def test_crossing_replacement_is_exclusive_and_keeps_unrelated_folds():
    base = [
        dict(kind="hip", points=[[1.0, 5.0], [10.0, 5.0]]),
        dict(kind="ridge", points=[[13.0, 0.0], [13.0, 10.0]]),
    ]
    proposals = [
        dict(clash=0, line=dict(kind="ridge", points=[[4.0, 1.0], [4.0, 8.0]], score=0.8)),
        dict(clash=0, line=dict(kind="ridge", points=[[7.0, 1.0], [7.0, 8.0]], score=0.7)),
    ]
    data = dict(base=base, choices=proposals, g=1.0)
    for lines in [
        crossing.edit(data, [0.95, 0.90], "open"),
        review.draw(data, [0.95, 0.90], "50-6"),
    ]:
        assert [m["points"] for m in lines] == [base[1]["points"], proposals[0]["line"]["points"]]
    assert review.draw(dict(data, base=[]), [0.95, 0.90], "50-6") == []
    assert crossing.edit(data, [0.1, 0.09], "careful") == base
