"""Read-only checks for the archived pipeline, missing volumes and frame registration."""

import numpy as np
import pytest
from scripts.ml import roof_extent_repairs as repair
from scripts.ml import roof_storage as storage
from scripts.ml.training import freeze_whole_eaves as run
from scripts.ml.training import judge_whole_eaves as judge
from scripts.ml.training.collect_eave_shadow_join import digest, read
from scripts.ml.training.reserve_whole_eaves import OUT, verify
from shapely import Polygon, box


def test_tiles_prefer_primary_and_fail_explicit_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("ADDR_VICMAP_TILE_ARCHIVE", raising=False)
    a, b = tmp_path / "primary", tmp_path / "fallback"
    for v in (a, b):
        (v / "vicmap").mkdir(parents=True)
    (b / "vicmap/tiles.db").write_bytes(b"index")
    assert storage.tiles(roots=[a, b]) == b / "vicmap"
    (a / "vicmap/tiles.db").write_bytes(b"index")
    assert storage.tiles(roots=[a, b]) == a / "vicmap"
    monkeypatch.setenv("ADDR_VICMAP_TILE_ARCHIVE", str(tmp_path / "offline"))
    with pytest.raises(FileNotFoundError):
        storage.tiles(required=True, roots=[a, b])
    assert not (tmp_path / "offline").exists()


def test_misaligned_pixels_do_not_contribute():
    rgb = np.random.default_rng(0).integers(0, 256, (80, 100, 3), dtype=np.uint8)
    a = dict(rgb=rgb, origin=[0, 0])
    b = dict(rgb=rgb[3:, 7:].copy(), origin=[7, 3])
    assert repair.same_grid(a, b)
    b["rgb"][0, 0] = 0
    assert not repair.same_grid(a, b)
    assert not repair.same_grid(a, dict(b, origin=[100, 0]))


def test_reprojected_edges():
    frame = dict(size=[100, 70], transform=[[2, 0, 10], [0, 2, -30]])
    assert repair.capture(frame).bounds == (10, -30, 210, 110)
    with pytest.raises(ValueError):
        repair.net.window(np.zeros((40, 40), "u1"))


def test_separate_shapes_and_holes_rejected():
    p = box(2, 2, 18, 18)
    assert repair.change(p, 1, box(18.5, 3, 20, 10)) is None
    assert repair.change(p, -1, box(4, 5, 8, 9)) is None
    assert repair.change(p, -1, box(6, 0, 7, 20)) is None
    s = box(18, 5, 20, 12)
    out, acts = repair.decide(p, [(1, s, "eave", None)] * 2, [0.92, 0.95], 0.8)
    assert out.area == p.area + s.area and len(acts) == 1
    assert repair.decide(p, [(1, s, "eave", None)], [0.5], 0.8)[0].equals(p)


def test_degenerate_ring_only():
    e = dict(ring=list(box(0, 0, 5, 5).exterior.coords), holes=[[[3, 2]] * 4])
    assert run.clean(dict(eave=e))["eave"]["holes"] == []
    e["holes"] = [list(box(1, 1, 2, 2).exterior.coords)]
    assert run.clean(dict(eave=e))["eave"] == e
    with pytest.raises(ValueError):
        run.clean(dict(id="broken", eave=dict(e, ring=[[0, 0], [2, 2], [0, 2], [2, 0]])))


def test_false_extension_is_not_a_match():
    p = box(0, 0, 30, 30)
    q = box(0, 0, 45, 30)
    assert judge.measure(p, q, p, 0.1)["falseAdd"]
    assert judge.measure(q, p, q, 0.1)["falseCut"]
    assert judge.measure(q, p, p, 0.1)["maxM"] == 0
    assert run.poly(run.dump(Polygon(p.exterior))).equals(p)


def test_replay_bound_to_sources():
    assert [verify()[k]["n"] for k in ("train", "calibration", "evaluation", "local")] == [
        7646,
        1251,
        960,
        190,
    ]
    assert read(OUT / "comparison.json")["lock"] == digest(run.LOCK)
    assert read(run.LOCK)["files"] == run.signature()


def test_unseen_camera_and_protected_neighbour():
    from scripts.ml import roof_context_draft as api
    from scripts.ml import roof_eave_completion as model

    p = Polygon([(8, 5), (35, 5), (50, 20), (50, 40), (8, 40)])
    frame = box(-10, -10, 50, 70)
    assert not list(model.ends(p, box(0, 0, 75, 70), 0.12))
    assert list(model.ends(p, frame, 0.12))
    rgb = np.zeros((80, 80, 3), "u1")
    f = np.zeros((80, 80, 2), "f4")
    assert api.draft(p, frame, rgb, 0.12, f).wider.equals(p)
    q = box(7, 5, 65, 35)
    assert api.protect(p, q, [box(57, 8, 69, 38)]).wider.equals(p)
    kept = api.protect(p, q)
    assert kept.wider.covers(p)
    assert kept.source.equals(p)
    f[0, 0] = np.nan
    with pytest.raises(ValueError):
        api.draft(p, frame, rgb, 0.12, f)


def test_true_corner_and_reversed_winding():
    from scripts.ml import roof_eave_completion as model

    corners = [(10, 40), (40, 10), (60, 30), (60, 50), (40, 70)]
    frame = box(-10, -10, 60, 80)
    rgb = np.zeros((100, 100, 3), "u1")
    f = np.ones((100, 100, 2), "f4")
    for pts in (corners, corners[::-1]):
        p = Polygon(pts)
        q, actions = model.complete(p, frame, rgb, 0.125, f)
        assert actions[0][0] == "corner"
        assert q.bounds[2] == 70
        assert p.difference(q).area < 1e-8


def test_clipped_local_drafts_and_replay():
    from scripts.ml.training import stress_whole_eaves as evaluation

    assert evaluation.lock() == read(evaluation.LOCK)
    guarded = read(evaluation.DATA)
    assert len(guarded["local"]) == 190
    assert len(guarded["clean"]) == 1028
    for z in guarded["clean"] + guarded["local"]:
        old = run.poly(z["shapes"]["before"])
        new = run.poly(z["shapes"]["protected"])
        assert old.difference(new).area < 1e-7
    changes = [z["code"] for z in guarded["local"] if z["reason"] == "review extension"]
    assert len(changes) == 2
    assert read(OUT / "review-v2.json")["trainingEligible"] is False
