"""Guard review capacity, pixel evidence and the shared fitted eaves when ranking changes."""

import json

import numpy as np
from PIL import Image, ImageDraw
from scripts.ml import fold_retrace, valley_endpoints
from scripts.ml import valley_review_model as review
from shapely.geometry import Polygon


def test_full_crease_has_more_independent_support_than_a_parallel_cap_fragment():
    crease = np.array([[[10.0, 15.0], [40.0, 20.0]]])
    fragment = crease.copy()
    fragment[:, 1] = 0.7 * crease[:, 0] + 0.3 * crease[:, 1]
    measured = np.concatenate((fragment, crease))
    strengths = review.alignment(crease, measured, 0.2)[0]
    assert strengths[1] > 0.999 and strengths[0] < 0.6
    np.testing.assert_allclose(
        review.alignment(crease[:, ::-1], measured[:, ::-1], 0.2)[0], strengths
    )


def test_empty_and_textureless_roofs_gain_no_candidate_from_shape_alone():
    assert review.select([], [], {}, None, None, 0.2, []) == []
    roof = Polygon([(8, 8), (85, 8), (85, 35), (52, 35), (52, 86), (8, 86)])
    flat = Image.new("RGB", (100, 100), (122, 122, 122))
    state = review.measurements(flat, roof, 0.2)
    rows = []
    review.additional(rows, [], state, flat, roof, 0.2)
    assert rows == []


def test_tied_evidence_retains_incumbent_and_never_replaces_protected_first_arm():
    legal = [(0, 1), (0, 2), (0, 3)]
    x = np.full((4, 4), 0.4)
    assert review.choice(legal, (0, 2), x, (0.1, 0.1, 1.0, 0.0, 0.0, 0.0)) == (0, 2)
    x[3, 0] = 0.95
    assert review.choice(legal, (0, 2), x, (0.1, 0.1, 1.0, 0.0, 0.0, 0.05)) == (0, 3)
    assert review.choice(legal, (0, 2), x, (0.1, 0.1, 1.0, 0.0, 0.0, 1.0)) == (0, 2)


def test_new_native_check_reaches_first_receiving_edge_and_reuses_an_existing_fitted_tip():
    roof = Polygon(
        [(8, 8), (140, 8), (140, 130), (8, 130)], [[(85, 55), (102, 55), (102, 88), (85, 88)]]
    )
    image = Image.new("L", (150, 140), 100)
    pen = ImageDraw.Draw(image)
    pen.rectangle((23, 70, 84, 95), fill=148)
    pen.line((20, 70, 84, 70), fill=38, width=2)
    row = dict(id="native", source="nativeCrease", points=[[38.0, 70.0], [74.0, 70.0]])
    tr = dict(visibleSeams=[], lines=[])
    fitted = valley_endpoints.fit_review_checks([row], tr, image, roof, 0.12)[0]
    assert fitted["points"][1] == [85.0, 70.0]
    assert fitted["endpointFit"]["ends"][-1]["receivingLine"] == "eave"
    assert row["points"] == [[38.0, 70.0], [74.0, 70.0]]
    shared = dict(
        id="visible",
        points=[[39.0, 70.0], [85.0, 70.0]],
        endpointFit=dict(
            measuredPoints=row["points"], ends=[dict(end=1, receivingLine="eave", extensionM=1.32)]
        ),
    )
    existing = valley_endpoints.fit_review_checks(
        [row], dict(visibleSeams=[shared], lines=[]), None, roof, 0.12
    )
    assert existing[0]["points"] == shared["points"]


def test_v5_remains_replayable_with_its_original_weight_hash():
    assert fold_retrace.model_identity() == fold_retrace.model_identity(review_selection=False)
    assert fold_retrace.model_identity(review_selection=True)["version"] == review.VERSION
    assert (
        fold_retrace.model_identity(review_selection=False)["checkpointSha256"]
        == "c9db646e6d6a5dcb8d2063dde41bde989320badc163a516dce95a4c3ce16d4cc"
    )


def test_other_roofs_in_a_batch_cannot_change_the_evidence_for_this_roof():
    params, _ = review.checkpoint()
    width = json.loads(review.WEIGHTS.with_suffix(".json").read_bytes())["features"]
    rng = np.random.default_rng(876)
    small = rng.random((3, width)).astype(np.float32)
    other = rng.random((8, width)).astype(np.float32)
    scores = review.batch_votes([small, None, other], params)
    np.testing.assert_allclose(scores[0], review.votes(small, params))
    np.testing.assert_allclose(scores[2], review.votes(other, params))
    assert scores[1] is None


def test_low_wrong_fold_probability_alone_cannot_establish_a_visible_valley():
    votes = np.array([[0.02, 0.02, 0.0, 0.0], [0.2, 0.2, 0.0, 0.0]])
    conditional = review.evidence_scores(votes)[:, 4]
    assert conditional[0] < conditional[1]
