import numpy as np
from scripts.ml import roof_crease_roles as roles
from scripts.ml.roof_face_field import Field
from scripts.ml.roof_segment_model import face_data
from shapely.geometry import box


def example():
    roof = box(1, 1, 15, 15)
    faces = [face_data(box(1, 1, 8, 15), 0, 1.0), face_data(box(8, 1, 15, 15), 1, 1.0)]
    edge = dict(
        id="join",
        points=[[8, 1], [8, 15]],
        faces=["face-1", "face-2"],
        kind="unclassified",
        score=0.0,
    )
    graph = dict(lines=[], visibleSeams=[edge], roofFaces=faces, faceAudit={}, apexes=[])
    return roof, graph


def test_shared_edge_samples_are_orientation_independent_and_remain_on_both_faces():
    roof, graph = example()
    y, x = np.indices((20, 20))
    h = 0.35 * abs(x - 8)
    field = Field(
        np.stack((np.sign(x - 8) * 0.35, np.zeros_like(h), h / 4, h * 0, h * 0, h * 0, h * 0)),
        np.ones_like(h, bool),
        np.zeros(2),
        1.0,
        1.0,
    )
    surface = (h, np.zeros(2), 1.0)
    original = roles.features(roof, 1.0, field, surface, graph)
    graph["visibleSeams"][0]["points"].reverse()
    reverse = roles.features(roof, 1.0, field, surface, graph)
    np.testing.assert_allclose(original, reverse, atol=1e-5)
    assert roles.eligible(original).all()


def test_existing_endpoints_and_face_owners_survive_a_supported_reclassification():
    _, graph = example()
    score = np.array([[0.02, 0.08, 0.90]])
    policy = dict(add=0.65, margin=0.25, withdraw=0.1, replace=0.35)
    indices = roles.indices(roles.rows(graph))
    assert roles.decisions(indices, score, policy, np.array([False])).tolist() == [-1]
    decision = roles.decisions(indices, score, policy, np.array([True]))
    updated = roles.apply(graph, decision, score)
    line = updated["lines"][0]
    assert line["kind"] == "valley" and line["score"] == 0.90
    assert line["points"] == graph["visibleSeams"][0]["points"]
    assert line["faces"] == graph["visibleSeams"][0]["faces"]
    assert updated["roofFaces"] == graph["roofFaces"] and graph["lines"] == []


def test_two_ambiguous_roles_stay_in_review():
    d = roles.decisions(
        np.array([-1, 0]),
        np.array([[0.55, 0.51, 0.01], [0.53, 0.55, 0.01]]),
        dict(add=0.4, margin=0.2, withdraw=0.1, replace=0.25),
        np.ones(2, bool),
    )
    assert d.tolist() == [-1, 0]


def test_parallel_valleys_require_an_observed_intervening_crest():
    lines = [
        {"points": [[x, 1], [x, 9]], "kind": kind}
        for x, kind in ((2, "valley"), (2.7, "unclassified"), (2.35, "ridge"))
    ]
    scores = np.array([[0.02, 0.01, 0.90], [0.01, 0.03, 0.94], [0.92, 0.01, 0.03]])
    policy = dict(add=0.65, margin=0.25, withdraw=0.1, replace=0.35)
    for n, expected in ((2, [2, -1]), (3, [2, 2, 0])):
        subset = lines[:n]
        chosen = roles.decisions(
            roles.indices(subset),
            scores[:n],
            policy,
            np.ones(n, bool),
            roles.close_pairs(subset, 1.0),
        )
        assert chosen.tolist() == expected


def test_each_kind_uses_its_own_evidence_to_publish_or_withdraw():
    disabled = dict(add=2.0, margin=0.0, withdraw=0.0, replace=0.0)
    rules = {
        "byKind": {
            "ridge": {**disabled, "withdraw": 0.08},
            "hip": disabled,
            "valley": {**disabled, "add": 0.70, "margin": 0.20},
        }
    }
    chosen = roles.decisions(
        np.array([0, 1, -1, -1]),
        np.array([[0.04, 0.04, 0.03], [0.04, 0.04, 0.03], [0.08, 0.04, 0.81], [0.81, 0.04, 0.08]]),
        rules,
        np.ones(4, bool),
    )
    assert chosen.tolist() == [-1, 1, 2, -1]
