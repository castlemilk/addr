"""End-to-end regression for a wider section attached to a narrow connector."""

import numpy as np
import pytest
from scripts.ml.roof_attached_sections import proposals
from scripts.ml.roof_section_returns import footprint, returns
from scripts.ml.roof_section_selection import back_step, caution
from scripts.ml.training.collect_attached_sections import verify_frame
from scripts.ml.training.fit_section_selection import top, verified
from scripts.ml.training.predict_shadow_eaves import digest, read
from scripts.ml.training.train_attached_sections import OUT, PREVIOUS
from shapely.geometry import LineString, Polygon, box


def example():
    seed = box(40, 176, 116, 372)
    lines = np.array(
        [
            [[40.0, 176], [40, 46]],
            [[40, 46], [158, 46]],
            [[158, 46], [158, 188]],
            [[158, 188], [110, 188]],
            [[40, 36], [116, 36]],
        ]
    )
    return seed, lines


@pytest.mark.parametrize("reverse", [True, False])
def test_larger_block_and_short_return(reverse):
    seed, ls = example()
    if reverse:
        seed = Polygon(list(seed.exterior.coords)[::-1])
    options = list(proposals(seed, ls, 0.10, [410, 410]))
    c = next(o for o in options if o.depth == 13)
    offsets = returns(ls, c.ring, 0.10)
    np.testing.assert_allclose(offsets, [0, -1.2])
    result = footprint(seed, c.ring, offsets, 0.10)
    assert result.covers(seed)
    assert result.equals(seed.union(box(40, 46, 158, 188)))
    assert (result.area - seed.area) * 0.01 > 150
    assert len(options) == 2
    rgb = np.zeros((410, 410, 3), dtype=np.uint8)
    rings = [o.ring for o in options]
    index = next(i for i, o in enumerate(options) if o.depth == 13)

    def extend():
        return back_step(rgb, ls, 0.1, result, rings, index, [True] * len(rings))

    assert extend()[1] is None
    rgb[36:46, 40:116] = 200
    p, e = extend()
    assert e["returnM"] == pytest.approx(1.0)
    assert p.equals(result.union(box(40, 36, 116, 46)))
    assert p.area == result.area + 760


def test_no_join_across_empty_ground():
    p, ls = example()
    c = next(proposals(p, ls, 0.10, [410, 410]))
    assert footprint(p, c.ring, returns(ls[:3], c.ring, 0.1), 0.1) is None
    ls[0, 0, 1] = 125
    assert not list(proposals(p, ls, 0.1, [410, 410]))
    assert not list(
        proposals(Polygon(p.exterior, [box(60, 210, 65, 220).exterior]), ls, 0.1, [410, 410])
    )


def test_veto_precedes_ranking_and_has_no_fallback():
    q = np.array([[50, 155], [50, 45], [125, 45], [125, 155]])
    control = dict(ring=q, size=[240, 180], g=0.1, support=[0.94, 0.82, 0.77, 0.06])
    assert not caution(**control)
    assert caution(**control, scope="unit")
    assert caution(**control, neighbours=[box(70, 35, 90, 85)])
    assert caution(**control, seams=[LineString([(96, 25), (96, 180)])])
    assert not caution(**control, neighbours=[box(140, 25, 185, 60)])
    assert caution(**dict(control, size=[131, 180])) == "widen imagery"
    assert caution(**dict(control, support=[0.82, 0.92, 0.33, 0.68])) == "stronger existing seam"
    z = verified([0.99, 0.80], [dict(outline=None), dict(outline=q.tolist())])
    assert list(top([dict(count=0), dict(count=2)], z)) == [None, 1]


def test_shifted_wide_frame_is_rejected():
    a = np.arange(96).reshape(8, 12)
    full = np.pad(a, 4)
    verify_frame(a, full, 4)
    with pytest.raises(ValueError):
        verify_frame(a, np.roll(full, 1, axis=0), 4)


def test_frozen_local_comparison():
    s = read(OUT / "local.json")
    assert s["predictions"] == digest(OUT / "predictions.json")
    assert s["references"] == read(PREVIOUS / "local.json")["references"]
    cases = {v["code"]: v["metrics"] for v in s["scores"]}
    for stage, alt in (("prior", "new"), ("reviewBefore", "reviewAfter")):
        assert cases["227"][stage] == cases["227"][alt]
    assert cases["238"]["new"]["iou"] > 0.90
    assert cases["238"]["new"]["missingM2"] < 25
    assert not cases["238"]["new"]["falseAddition"]
    assert cases["238"]["new"]["lost"] < 1.0e-6
    for group, n in (("edited", 56), ("accepted", 134)):
        assert sum(r["group"] == group for r in s["scores"]) == n
        group_stats = s["stats"][group]
        assert group_stats["new"]["worse"] == 0
        assert group_stats["new"]["falseAddition"] <= group_stats["prior"]["falseAddition"]


def test_native_forecast_protected_context_and_reloaded_weights():
    from scripts.ml.training.predict_shadow_eaves import image
    from scripts.ml.training.replay_attached_sections import propose_section, weights
    from scripts.ml.training.replay_eave_continuity import last
    from scripts.ml.training.train_attached_sections import WORK
    from shapely.affinity import translate

    pred = read(OUT / "predictions.json")
    uid = next(r["id"] for r in read(OUT / "local.json")["scores"] if r["code"] == "238")
    ev = pred["changes"][uid]["evidence"]
    chip = WORK / "chips" / (uid + ".png")
    if not chip.exists():
        pytest.skip("Local imagery not mounted")
    rgb = np.asarray(image(dict(id=uid, image=dict(path=chip, sha256=ev["widerSha"]))))
    data = read(last.base.PREV / "predictions.json")["rows"][uid]
    g = data["g"]
    seed = translate(last.base.polygon(data["footprint"]), *ev["offset"])
    model = weights()
    result = propose_section(seed, rgb, g, model)
    previous = translate(Polygon(pred["changes"][uid]["outline"]), *ev["offset"])
    assert previous.symmetric_difference(Polygon(result["outline"])).area < 1.0e-6
    assert result["review"] and result["level"] == "unverified"
    assert not propose_section(seed, rgb, g, model, protected=True)
    assert not propose_section(seed, rgb, g, model, scope="unit")
    assert not propose_section(seed, rgb, np.nan, model)
    assert "outline" not in propose_section(
        seed, rgb, g, model, neighbours=[Polygon(result["part"])]
    )


def test_intact_roofs_cannot_change():
    results = read(OUT / "stress.json")
    assert results["predictions"] == digest(OUT / "stress-predictions.json")
    assert results["summary"]["intact"]["changed"] == 0
