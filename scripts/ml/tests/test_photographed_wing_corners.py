import numpy as np
import pytest
from PIL import Image, ImageDraw
from scripts.ml import pitched_wing_routing, roof_eave_keypoints
from shapely.geometry import Polygon


def projection(band=True, reverse=False):
    outline = [(15, 15), (85, 15), (85, 55), (60, 55), (60, 95), (15, 95)]
    visible = [(15, 15), (85, 15), (85, 48), (60, 48), (60, 95), (15, 95)]
    im = Image.new("RGB", (112, 112), (188, 178, 169))
    d = ImageDraw.Draw(im)
    d.polygon(outline, fill=(53, 47, 49))
    d.polygon(visible if band else outline, fill=(134, 138, 143))
    return im, Polygon(outline[::-1] if reverse else outline)


@pytest.mark.parametrize("reverse", [False, True])
def test_shadow_terminates_below_the_eave_in_either_winding(reverse):
    im, roof = projection(reverse=reverse)
    marks = roof_eave_keypoints.locate(im, roof, 0.10)
    assert len(marks["moved"]) == 1
    changed = [c for c in marks["corners"] if c["status"] == "shadow-correction"]
    assert len(changed) == 2
    assert {c["kind"] for c in changed} == {"inside", "outside"}
    assert all(abs(c["point"][1] - 48) < 1.7 for c in changed)
    assert len(roof_eave_keypoints.locate(projection(False)[0], roof, 0.1)["moved"]) == 0


def test_incident_fold_uses_the_new_corner_and_locked_eave_keeps_its_coordinates():
    im, roof = projection()
    marks = roof_eave_keypoints.locate(im, roof, 0.1)
    corner = next(
        c for c in marks["corners"] if c["status"] == "shadow-correction" and c["kind"] == "inside"
    )
    pt = np.asarray(corner["point"])
    trace = dict(
        lines=[dict(kind="valley", id="v", points=[[38, 30], (pt + [-1, 1]).tolist()])],
        roofFaces=[],
        apexes=[],
        faceAudit={"status": "needs review"},
    )
    fitted = roof_eave_keypoints.fit(trace, roof, 0.1, marks)
    assert fitted["eaveKeypoints"]["applied"] and fitted["lines"][0]["points"][1] == corner["point"]
    locked = roof_eave_keypoints.fit(trace, roof, 0.1, marks, locked=True)
    assert not locked["eaveKeypoints"]["applied"] and locked["lines"] == trace["lines"]


def test_an_explicit_flat_terrace_and_an_unstepped_roof_bypass_the_wing_builder():
    im, roof = projection()
    base = {
        "source": "aerial",
        "roofForm": {"family": "low-slope"},
        "lines": [],
        "terraceSteps": [{"id": "step"}],
    }
    assert pitched_wing_routing.revise(base, im, roof, 0.1, []) is base
    flat = {**base, "terraceSteps": []}
    assert pitched_wing_routing.revise(flat, im, roof.envelope, 0.1, []) is flat
