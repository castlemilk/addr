import json
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.ml import roof_height_ridges as v20
from scripts.ml import roof_verified_ridges as model
from shapely.geometry import Polygon

FIXTURES = Path(__file__).parent / "fixtures/height-ridges"


def case(uid):
    spec = json.loads((FIXTURES / "cases.json").read_bytes())[uid]
    g = spec["g"]
    with np.load(FIXTURES / (uid + ".npz"), allow_pickle=False) as data:
        im = Image.fromarray(data["rgb"])
        s = v20.Surface(data["dsm"], data["terrain"], data["offset"], g, spec["source"])
    base = {**spec["automatic"], "reviewCrests": spec["review"]}
    return im, Polygon(spec["roof"]), g, s, base


def draw(uid, protect=False, no_heights=False):
    im, roof, g, s, base = case(uid)
    if protect:
        for tier in (base, base["reviewCrests"]):
            for line in tier["lines"]:
                if line["id"] == "crest-hip-5":
                    line["source"] = "human"
    original = deepcopy(base)
    card, forest, _ = v20.release(
        v20.REGISTRATION.read_bytes(), v20.parent.REGISTRATION.read_bytes()
    )
    s = None if no_heights else s
    earlier = v20.refine(im, roof, g, base, s, forest, card["policy"])
    result = model.verify(im, roof, s, base, earlier)
    assert base == original
    return g, base, earlier, result


def close_pairs(tier, g):
    return {
        tuple(sorted((a["id"], b["id"])))
        for a, b in combinations(tier["lines"], 2)
        if v20.parent.duplicate(np.array(a["points"]), np.array(b["points"]), g)
    }


def test_level_step_recovers_one_measured_ridge_and_withdraws_the_downhill_projection():
    g, old, _, result = draw("1941984")
    for b, a in ((old, result), (old["reviewCrests"], result["reviewCrests"])):
        ridges = {r["id"]: r for r in a["lines"] if r["kind"] == "ridge"}
        restored = ridges["crest-hip-5"]
        assert np.linalg.norm(np.diff(restored["points"], axis=0)) * g == pytest.approx(
            2.2256, abs=0.002
        )
        assert "wing-ridge-1" not in ridges
        assert len({r["id"] for r in a["lines"]}) == len(a["lines"])
        assert not (close_pairs(a, g) - close_pairs(b, g))


@pytest.mark.parametrize("uid", ["1941024", "1941983"])
def test_the_existing_hip_junctions_and_sloping_transverse_hip_remain_intact(uid):
    _, old, _, after = draw(uid)
    for b, a in ((old, after), (old["reviewCrests"], after["reviewCrests"])):
        assert a["lines"] == b["lines"]
        assert a["heightRidgeEdits"] == []


def test_disagreement_on_a_two_metre_hip_keeps_the_original_id_geometry_and_type():
    _, old, previous, after = draw("2019626")
    for b, p, a in (
        (old, previous, after),
        (old["reviewCrests"], previous["reviewCrests"], after["reviewCrests"]),
    ):
        target = "crest-hip-3"
        assert next(r for r in p["lines"] if r["id"] == target)["kind"] == "ridge"
        assert a["retainedHips"] == [target]
        assert next(r for r in a["lines"] if r["id"] == target) == next(
            r for r in b["lines"] if r["id"] == target
        )
        assert a["heightRidgeEdits"] == []


def test_a_signed_hip_survives_and_the_original_drawing_survives_missing_heights():
    _, signed, _, result = draw("1941984", protect=True)
    human = next(r for r in signed["lines"] if r["id"] == "crest-hip-5")
    assert human in result["lines"] and human in result["reviewCrests"]["lines"]
    _, old, _, fallback = draw("1941984", no_heights=True)
    assert fallback["heightEvidence"]["status"] == "no_registered_heights"
    assert fallback["lines"] == old["lines"]
    assert fallback["reviewCrests"]["lines"] == old["reviewCrests"]["lines"]


@pytest.mark.parametrize(("grade", "level"), [(0.01, True), (0.26, False), (np.nan, False)])
def test_secondary_profile_requires_two_falling_faces_and_a_measurably_level_crest(grade, level):
    y, x = np.mgrid[:32, :32]
    z = np.asarray(12 + grade * x - 0.38 * np.abs(y - 14), np.float32)
    s = v20.Surface(z, np.zeros_like(z), [-0.1, -0.1], 0.2, "synthetic")
    p = np.array([[40.0, 70.0], [100.0, 70.0]])
    mask = np.ones((152, 152), np.uint8)
    assert model.level_on_second_profile(p, mask, s) is level
    mask[:] = 0
    assert not model.level_on_second_profile(p, mask, s)
