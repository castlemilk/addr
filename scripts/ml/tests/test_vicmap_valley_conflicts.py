import numpy as np
from PIL import Image
from scripts.ml import vicmap_valley_attachments as attachments
from scripts.ml import vicmap_valley_conflicts as model
from scripts.ml.training import guard_vicmap_valley_span as span
from shapely.geometry import LineString, Point, Polygon, box


def line(kind, points):
    return dict(kind=kind, points=points)


def example():
    base = [line("valley", [[23, 16], [23, 61]]), line("ridge", [[15, 27], [51, 27]])]
    candidate = dict(line("valley", [[25, 17], [25, 65]]), score=0.85, level="span")
    frame = model.Evidence(Image.new("RGB", (80, 90), "gray"), box(0, 0, 78, 88), 0.12)
    return frame, base, candidate


def test_replaces_one_duplicate_and_joins_existing_ridge_without_an_x():
    f, base, candidate = example()
    for ordered in (base, base[::-1]):
        (e,) = model.conflicts(ordered, [candidate], f.g)
        a = next(a for a in model.layouts(f, ordered, e) if a.action == "valley ends")
        opt = dict(margin=0.10, optical=0.5, levels=["span"], preserve=True)
        out, ed = model.draw(f, ordered, [(0.6, e, a)], opt)
        assert len(ed) == 1 and len(out) == len(ordered)
        assert sum(q["kind"] == "valley" for q in out) == 1
        assert out[e.cross] == ordered[e.cross]
        assert out[e.duplicate]["points"][0] == [25.0, 27.0]
        assert not model.graph.conflicts(
            model.path(out[e.duplicate]), model.path(out[e.cross]), f.g
        )
        assert ordered[e.duplicate]["points"] == [[23, 16], [23, 61]]


def test_single_conflict_and_unrelated_third_crossing_are_left_alone():
    f, base, candidate = example()
    assert not model.conflicts(base[1:], [candidate], f.g)
    extra = line("hip", [[15, 41], [52, 41]])
    assert not model.conflicts(base + [extra], [candidate], f.g)
    assert not model.conflicts(base + [line("valley", [[24, 16], [24, 61]])], [candidate], f.g)


def test_ridge_arm_with_an_attached_hip_is_preserved():
    f, base, candidate = example()
    base.append(line("hip", [[15, 27], [5, 38]]))
    (e,) = model.conflicts(base, [candidate], f.g)
    prior_tip = Point(base[1]["points"][0])
    for a in model.layouts(f, base, e):
        assert LineString(a.cross).distance(prior_tip) < 1e-6


def test_inward_eave_geometry_and_shared_junction_are_separate_checks():
    image = Image.new("RGB", (90, 90), "gray")
    simple = attachments.ReturnPhoto(image, box(2, 2, 85, 85), 0.12)
    assert simple.orient(np.array([[21.0, 20.0], [49.0, 59.0]])) is None
    concave = Polygon([(2, 2), (86, 2), (86, 60), (50, 60), (50, 86), (2, 86)])
    f = attachments.ReturnPhoto(image, concave, 0.12)
    a = model.Drawing(
        "valley ends", np.array([[19.0, 18.0], [48.0, 58.0]]), np.array([[8.0, 18.0], [42.0, 18.0]])
    )
    rows = attachments.variants(f, a)
    assert any(n == "corner" and np.allclose(p[1], [50, 60]) for n, p, c in rows)
    assert all(np.allclose(a.valley[0], p[0]) for _, p, _ in rows)


def test_length_safeguard_vetoes_large_unsupported_loss():
    _, base, _ = example()
    q = dict(
        duplicate=base[0],
        valley=line("valley", [[23, 27], [23, 61]]),
        priorSupport=0.87,
        support=0.86,
    )
    assert not span.allowed(q, 0.12, (0.80, 0.08))
    assert span.allowed(dict(q, support=0.97), 0.12, (0.80, 0.08))
    assert span.allowed(dict(q, valley=base[0]), 0.12, (0.80, 0.08))
