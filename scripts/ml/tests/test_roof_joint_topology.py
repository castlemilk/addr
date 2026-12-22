"""Check the joint output against roofs with exact, independently specified heights."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from scripts.ml import roof_joint_surface as surface
from scripts.ml import roof_joint_topology as model
from shapely.geometry import LineString, Polygon, box


class UniformPhoto:
    metres = 0.1

    def at(self, channel, points):
        return np.full(len(points), 0.5)


def reconstruct(faces, planes):
    yy, xx = np.mgrid[-6:6:0.22, -6:6:0.22]
    samples = np.c_[xx.ravel(), yy.ravel()]
    xy, normals, z = [], [], []
    for f, b in zip(faces, planes, strict=True):
        points = samples[shapely.contains_xy(f, *samples.T)]
        xy.extend(points)
        normals.extend([b[:2]] * len(points))
        z.extend(points @ b[:2] + b[2])
    e = SimpleNamespace(
        xy=np.array(xy),
        normals=np.array(normals),
        z=np.array(z),
        roof=shapely.union_all(faces),
        g=1.0,
        origin=np.zeros(2),
    )
    fit = surface.fit(faces, e)
    edges = surface.roles(fit, e, UniformPhoto(), {"lines": []})
    graph = surface.drawing(fit, edges, e, UniformPhoto())
    for i, r in enumerate(edges):
        if i not in fit.steps:
            np.testing.assert_allclose(
                *[surface.values(fit.planes[j], fit.centres[j], r["p"]) for j in (r["i"], r["j"])],
                atol=1e-6,
            )
    return fit, edges, graph, e


@pytest.mark.parametrize(("direction", "kind", "peaks"), [(1, "valley", 0), (-1, "ridge", 2)])
def test_uphill_and_downhill_faces_reverse_the_role(direction, kind, peaks):
    faces = [box(-5, -3, 0, 3), box(0, -3, 5, 3)]
    _, _, g, _ = reconstruct(faces, [[-direction * 0.45, 0, 4], [direction * 0.45, 0, 4]])
    assert [q["kind"] for q in g["lines"]] == [kind]
    assert LineString(g["lines"][0]["points"]).length == pytest.approx(6)
    assert len(g["apexes"]) == peaks
    for f in g["roofFaces"]:
        assert f["slopeDeg"] == pytest.approx(np.degrees(np.arctan(0.45)), abs=0.02)


def test_hip_fan_has_one_summit_and_coplanar_join_has_no_fold():
    corners = [(-4, -4), (4, -4), (4, 4), (-4, 4)]
    faces = [Polygon([(0, 0), p, corners[(i + 1) % 4]]) for i, p in enumerate(corners)]
    _, _, g, _ = reconstruct(faces, [[0, 0.6, 3], [-0.6, 0, 3], [0, -0.6, 3], [0.6, 0, 3]])
    assert [r["kind"] for r in g["lines"]] == ["hip"] * 4
    assert [r["point"] for r in g["apexes"]] == [[0, 0]]
    fit, edges, g, _ = reconstruct(
        [box(-4, -3, 0, 3), box(0, -3, 4, 3)], [[0.1, 0.15, 2], [0.1, 0.15, 2]]
    )
    assert not g["lines"] and not g["apexes"]
    assert len(surface.merge_weak(fit, edges)) == 1


def test_step_remains_separate_and_court_stays_open():
    parts = [box(-4, -3, 0, 3).difference(box(-3, -1, -2, 1)), box(0, -3, 4, 3)]
    fit, edges, g, _ = reconstruct(parts, [[-0.2, 0, 1], [0.3, 0, 4]])
    assert len(fit.steps) == 1
    assert not g["lines"] and not g["apexes"] and g["visibleSeams"][0]["possibleStep"]
    assert not surface.merge_weak(fit, edges)
    assert sum(len(f["holes"]) for f in g["roofFaces"]) == 1


def test_corroboration_preserves_face_ids_and_requires_an_independent_line():
    faces = [box(-4, -3, 0, 3), box(0, -3, 4, 3)]
    fit, edges, g, e = reconstruct(faces, [[-0.4, 0, 1], [0.4, 0, 1]])
    base = {
        **g,
        "lines": [],
        "roofFaces": [
            {**f, "id": name}
            for f, name in zip(g["roofFaces"], ["former-left", "rear-wing"], strict=True)
        ],
    }

    def variants(optical):
        ed = surface.roles(fit, e, UniformPhoto(), optical)
        return {
            k: v for k, v, _ in model.supported_layouts(base, fit, ed, e, UniformPhoto(), optical)
        }

    empty = variants(dict(lines=[], apexes=[]))
    assert not empty["junctions"]["lines"] and "corroborated" not in empty
    opt = dict(lines=g["lines"], apexes=[])
    supported = variants(opt)["corroborated"]
    assert len(supported["lines"]) == 1
    assert supported["lines"][0]["faces"] == ["former-left", "rear-wing"]
    base["lines"] = supported["lines"]
    assert "corroborated" not in variants(opt)


def test_joint_veto_rejects_sacrificing_one_component():
    scores = np.array([[0.0, 0, 0, 0, 0], [0.3, 0.3, 0.2, -0.2, 0.1], [0.1, 0.1, 0.05, 0.05, 0.1]])
    assert (
        model.choose(
            scores, dict(weights=[0.3, 0.2, 0.15, 0.15, 0.2], margin=0.01, maxTaskLoss=0.10)
        )
        == 2
    )
    assert model.choose(scores, dict(weights=[1, 0, 0, 0, 0], margin=0.01)) == 1


def test_scene_uses_two_authenticated_parent_drawings_or_rebuilds(tmp_path, monkeypatch):
    import json

    from scripts.ml import scene_valley_cache as cache

    for old in (
        cache.baseline,
        cache.baseline.parent,
        cache.baseline.parent.field,
        cache.baseline.parent.field.parent,
    ):
        monkeypatch.setattr(old, "registered", lambda: None)

    def engine(name):
        card = tmp_path / (name + ".json")
        card.write_text(name)
        return SimpleNamespace(VERSION=name, CARD=card, registered=lambda: None)

    def result(m, path):
        return dict(
            version=m.VERSION,
            checkpointSha256=cache.baseline.parent.earlier.digest(m.CARD),
            path=path,
        )

    raw = b"same scene"
    optical, base, joint = [engine(name) for name in ("optical", "base", "joint")]
    joint.joins = SimpleNamespace(aerial=optical)
    joint.parent = base
    joint.plane = SimpleNamespace(field_model=SimpleNamespace(infer=lambda *args: None))
    joint.predict = lambda *args: result(joint, "rebuild")
    joint.complete = lambda image, roof, g, field, b, o: result(joint, [o["path"], b["path"]])

    for m in (optical, base):
        cache.predict(
            tmp_path,
            "s",
            "roof",
            raw,
            None,
            None,
            1,
            m,
            build=lambda *args, m=m: result(m, m.VERSION),
        )

    def draw():
        return cache.predict_joint(tmp_path, "s", "roof", raw, None, None, 1, joint)

    assert draw()["path"] == ["optical", "base"]
    cache.location(tmp_path, "s", "roof", raw, joint)[0].unlink()
    f = cache.location(tmp_path, "s", "roof", raw, base)[0]
    altered = json.loads(f.read_bytes())
    altered["drawing"]["path"] = "changed"
    f.write_text(json.dumps(altered))
    assert draw()["path"] == "rebuild"
