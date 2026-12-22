from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from scripts.ml import aerial_valley_roles as model
from scripts.ml import roof_form_router
from shapely.geometry import box


def test_geometry_and_appearance_are_independent_decisions():
    roof = box(0, 0, 100, 100)
    g = 0.1
    lines = [
        {"id": key, "kind": "valley", "points": [[20, y], [80, y]]}
        for key, y in (("straight", 20), ("rim", 40), ("weak", 60), ("crest-contact", 80))
    ]
    graph = dict(lines=lines, roofFaces=[], faceAudit={"status": "needs review"})
    snapshot = deepcopy(graph)
    no_paths = np.empty((0, 2, 2))
    no_scores = np.empty((0, 3))
    prepared = (
        roof,
        no_paths,
        no_scores,
        lines,
        [[0.04, 0.92, 0.03], [0.03, 0.93, 0.02], [0.02, 0.17, 0.01], [0.04, 0.05, 0.03]],
        [True, False, False, True],
        [0.8, 0.85, 0.12, 0.1],
        no_paths,
        no_scores,
        2,
    )
    lines[0]["inferredFromJunctions"] = True
    snapshot["lines"][0]["inferredFromJunctions"] = True
    policy = dict(refit=1.01, add=1.01, step=0.80, newStep=1.01, review=0.10, roleBand=[0.12, 0.85])
    result = model.apply(graph, prepared, g, policy, "test")
    assert graph == snapshot
    assert result["lines"] == [lines[0], lines[3]]
    assert result["terraceSteps"][0]["points"] == lines[1]["points"]
    assert result["terraceSteps"][0]["boundaryState"] == "open"
    assert result["visibleSeams"][0]["points"] == lines[2]["points"]
    assert result["visibleSeams"][0]["reviewOnly"]
    assert result["aerialValleyRoles"]["protectedJunctions"][0]["aerialRole"] == "terrace-step"
    single = model.apply(graph, (*prepared[:-1], 1), g, {**policy, "singleViewReview": 0.0}, "test")
    assert lines[2] in single["lines"]
    assert single["aerialValleyRoles"]["suggestions"] == [
        dict(line="weak", action="inspect existing valley", points=lines[2]["points"])
    ]


def test_rank_checks_both_ends_and_rejects_ambiguous_role():
    assert model.rank(np.array([[0.8, 0.1, 0.1], [0.72, 0.08, 0.65]])).argmax() == 1
    assert model.crease_role([0.31, 0.33, 0.4], [0.2, 0.8]) == "uncertain"
    assert model.crease_role([0, 0, 0], [0.2, 0.8]) == "uncertain"


@pytest.mark.parametrize("with_changes", [False, True])
def test_scene_layers_deliver_aerial_review_for_augmented_roofs(
    monkeypatch, tmp_path, with_changes
):
    line = dict(id="v", kind="valley", points=[[12, 12], [16, 16]])
    roles = (
        dict(changes=[dict(line="v", action="unclassified")], suggestions=[])
        if with_changes
        else dict(changes=[], suggestions=[dict(line="v", action="inspect existing valley")])
    )
    prior = dict(lines=[line], roofFaces=[], checkpointSha256="test")
    resolved = dict(
        **prior, aerialValleyRoles=roles, roofForm=dict(family="pitched"), strategy="augmented"
    )
    if with_changes:
        resolved.update(lines=[], visibleSeams=[line])
    monkeypatch.setattr(roof_form_router, "for_scene", lambda *args, **kwargs: resolved)
    scene = dict(meters_to_pixel=[[10, 0], [0, 10], [0, 0]])
    obj = dict(kind="building", ring=list(box(8, 8, 24, 24).exterior.coords))
    original, drawing = roof_form_router.scene_layers(
        tmp_path,
        scene,
        obj,
        Image.new("RGB", (32, 32)),
        lambda: prior,
        lambda *_: {**prior, "strategy": "augmented"},
    )
    assert original["aerialValleyRoles"] == roles
    assert original["lines"] == drawing["lines"] == resolved["lines"]
    if with_changes:
        assert original["visibleSeams"] == [line]


@pytest.mark.parametrize("form,expected", [("valley", [0]), ("step", [1]), ("flat", [])])
def test_short_labels_require_two_surveyed_flanks(form, expected):
    from scripts.ml.training.train_aerial_valley_roles import short_survey_lines

    tri = []
    for lo, hi in ((-2, 0), (0, 2)):

        def point(x, y, level=lo):
            z = 0.4 * abs(y) if form == "valley" else float(form == "step" and level == 0)
            return [x, y, z]

        a, b, c, d = point(0, lo), point(1.5, lo), point(1.5, hi), point(0, hi)
        tri.extend(([a, b, c], [a, c, d]))
    p, roles = short_survey_lines(
        dict(survey=dict(triangles=tri, pixelOrigin=[10, 20]), metresPerPixel=0.1)
    )
    assert roles.tolist() == expected
    if expected:
        np.testing.assert_allclose(p[0], [[1, 2], [2.5, 2]])
