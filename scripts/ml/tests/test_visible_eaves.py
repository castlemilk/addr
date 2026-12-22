"""Geometry invariants without any archive or Fieldwork access."""

import numpy as np
import pytest
from scripts.ml import roof_eave_gaps as gaps
from scripts.ml import roof_visible_eaves as lines
from scripts.ml import roof_visible_recovery as model
from shapely import Polygon, box
from shapely.affinity import rotate


class Bright:
    def predict_proba(self, x):
        return np.tile([0.1, 0.9], (len(x), 1))

    def predict(self, x):
        return np.ones(len(x))


def apply(p, wide=None, g=0.12, **kwargs):
    rgb = np.zeros((196, 196, 3), "u1")
    return model.recover(
        p, p if wide is None else wide, rgb, g, Bright(), (Bright(), 0.94), **kwargs
    )


def dent():
    return Polygon(
        [(26, 40), (57, 40), (78, 48), (84, 45), (98, 40), (155, 40), (155, 135), (26, 135)]
    )


@pytest.mark.parametrize("angle", [0, 32, 76, -13, 178])
def test_projection_rotation(angle):
    p = rotate(dent(), angle, origin=(90, 90))
    z = apply(p)
    assert (p - z.inside).area < 1e-6
    assert z.inside.area > p.area
    assert z.wide.equals(p)
    assert z.inside.hausdorff_distance(p.convex_hull) < 1e-6


def test_neighbour_and_window_have_independent_veto():
    p = dent()
    other = box(77, 38, 84, 43)
    z = apply(p, neighbours=[other])
    assert z.trial.area > p.area and z.inside.equals(p)
    assert apply(p, frame=box(20, 45, 160, 161)).inside.equals(p)


def test_real_step_even_at_high_confidence():
    p = box(25, 28, 150, 160) - box(80, 12, 116, 49)
    assert apply(p).inside.equals(p)
    assert not gaps.proposals(box(10, 10, 20, 20), 0.1)


def test_vents_and_holes_stay_open():
    h = box(85, 95, 106, 108)
    p = dent() - h
    r = apply(p)
    for q in (r.inside, r.fitted, r.geometry, r.wide):
        assert q.is_valid and q.intersection(h).area == 0 and len(q.interiors) == 1


def test_bad_inputs_and_incompatible_prior():
    for g in [0, -1, np.nan]:
        with pytest.raises(ValueError):
            apply(dent(), g=g)
    with pytest.raises(ValueError):
        apply(dent(), box(70, 70, 150, 160))
    assert lines.structure(Polygon(), 0.11) is None


def test_no_overwriting_the_saved_frame():
    p = box(26, 40, 97, 135)
    full = box(26, 40, 155, 135)
    r = apply(p, wide=full, frame=box(0, 0, 97, 160))
    assert r.wide.area > p.area and r.inside.equals(p)
    assert r.review["view"] == "fitted extension"


def test_corner_from_either_winding_preserves_neighbours():
    from scripts.ml import roof_visible_outline as final
    from shapely.geometry.polygon import orient

    model = final.Model(Bright(), (Bright(), 0.94), (Bright(), 0.9))
    roof = box(40, 40, 140, 140)
    photo = np.zeros((170, 170, 3), "u1")
    for winding in [1, -1]:
        p = orient(roof - Polygon([(110, 40), (140, 40), (140, 70)]), winding)
        q, why = model.predict(p, photo, 0.10)
        assert why == "corner" and q.equals(roof)
        q, why = model.predict(p, photo, 0.10, neighbours=[box(121, 40, 150, 47)])
        assert q.equals(p)
        q, why = model.predict(p, photo, 0.10, frame=p)
        assert q.equals(p)
    assert model.predict(roof, photo, 0.10)[0].equals(roof)


def test_independent_axis_and_shoulder_required():
    from scripts.ml import roof_eave_intersections as corners

    p = dent()
    q = box(26, 40, 155, 135)
    assert corners.aligned(p, q, 0.12)
    edge = Polygon(
        [(26, 49), (57, 40), (78, 48), (84, 45), (98, 40), (155, 52), (155, 135), (26, 135)]
    )
    assert not corners.aligned(edge, edge.convex_hull, 0.12)


def test_one_shaded_edge_does_not_create_a_pair(monkeypatch):
    from scripts.ml import roof_eave_returns as r

    p = box(30, 45, 155, 145) - box(120, 120, 160, 152)

    def side(index, direction, offset, visibility):
        return r.Step(
            index,
            0,
            np.array([offset, 0]),
            np.array([60, 86]),
            0.7,
            4,
            visibility,
            np.array([direction, 0]),
        )

    one = side(0, 1, 4, 0.1)
    for choices in [[one], [one, side(2, -1, 4, 1)], [side(0, 1, 4, 1), side(2, -1, 9, 1)]]:
        monkeypatch.setattr(r, "evidence", lambda *_, choices=choices: choices)
        q, steps = r.paired(p, None, 0.12, None)
        assert q.equals(p) and not steps


def test_validation_cannot_select_weights_on_audit_or_local():
    from scripts.ml.training import bridge_visible_eaves as b
    from scripts.ml.training import corner_visible_eaves as c

    for split in ["local", "audit", "confirmation"]:
        with pytest.raises(ValueError):
            c.samples(split, 1, None, 1)
        with pytest.raises(ValueError):
            b.build(split, 1, 1)
