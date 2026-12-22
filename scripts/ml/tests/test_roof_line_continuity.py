"""Geometry regressions for native ridge continuation and resolving competing cap edges."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scripts.ml import roof_line_continuity as model
from shapely.geometry import LineString, box


def parameters():
    n = len(model.FEATURES)
    return dict(
        kernel=np.zeros((2, n)),
        bias=np.full(2, 6.0),
        rank=np.r_[np.zeros(n), 3.0, 1.0],
        rankBias=0.0,
        pair=np.zeros(len(model.PAIR_FEATURES)),
        pairBias=6.0,
    )


def image(flat=False):
    pix = np.full((100, 165, 3), 65, np.uint8)
    if not flat:
        pix[40:] = 145
        pix[39:42] = 210
    return Image.fromarray(pix)


def options(*, ext=0.5, bridge=0.5, dedup=False):
    return {
        k: dict(
            extend=ext,
            bridge=bridge,
            nodeOnly=False,
            deduplicate=dedup,
            minSafe=0.5,
            chainOnly=False,
        )
        for k in model.KINDS
    }


def line(id, a, b, kind="ridge", score=0.8):
    return dict(id=id, points=[a, b], kind=kind, score=score)


def test_pixel_continuation_reaches_boundary_and_stops_at_shared_node():
    frame = model.Aerial(image(), box(10, 10, 150, 85), 0.1)
    seed = line("seed", [35, 40], [70, 40])
    transverse = line("cross", [100, 20], [100, 55], "hip")
    out = model.reconstruct(
        frame, {"lines": [seed, transverse], "apexes": []}, parameters(), options()
    )
    traced = next(r for r in out["lines"] if r["id"] == "seed")["points"]
    np.testing.assert_allclose(traced, [[10, 40], [100, 40]], atol=0.01)
    assert seed["points"] == [[35, 40], [70, 40]]


def test_no_extension_across_courtyard_missing_pixels_or_flat_roof():
    roof = box(5, 5, 155, 80).difference(box(85, 25, 100, 65))
    seed = line("seed", [30, 40], [67, 40])
    for flat, end in ((False, 85), (True, 67)):
        frame = model.Aerial(image(flat), roof, 0.1)
        out = model.reconstruct(frame, {"lines": [seed], "apexes": []}, parameters(), options())
        proposed = out["lines"][0]["points"]
        assert proposed[1] == [end, 40] and roof.covers(LineString(proposed))
    frame = model.Aerial(image(), box(0, 0, 190, 85), 0.1)
    near_edge = line("seed", [90, 40], [148, 40])
    out = model.reconstruct(frame, {"lines": [near_edge]}, parameters(), options())
    assert out["lines"][0]["points"][1][0] == 164


def test_through_ridge_retains_shared_junction_and_requires_independent_witness():
    seed = line("central", [15, 40], [70, 40], score=0.99)
    cross = line("near", [70, 40], [70, 15], "hip")
    far = line("far", [130, 25], [130, 70], "hip")
    witness = line("other-pixels", [76, 43], [120, 43], score=0.35)
    frame = model.Aerial(image(), box(10, 5, 153, 85), 0.1)
    for expected, rows in ((False, [seed, cross, far]), (True, [seed, cross, far, witness])):
        out = model.reconstruct(frame, {"lines": rows}, parameters(), options(ext=1))
        new = [
            r
            for r in out["lines"]
            if r.get("source") == "throughRidge" and r["id"].startswith("continuity-central")
        ]
        assert bool(new) == expected
        if expected:
            assert new[0]["points"] == [[70, 40], [130, 40]]


def test_resolve_overlap_on_shared_span_and_preserve_unique_tail_or_separate_fold():
    frame = model.Aerial(image(), box(0, 0, 160, 95), 0.1)
    winner = line("main", [15, 40], [90, 40])
    reverse = line("other", [145, 41], [45, 41])
    band = model.overlap(np.asarray(winner["points"]), np.asarray(reverse["points"]), 0.1)
    assert band is not None
    tails = model.unique_parts(frame, reverse, winner, [winner, reverse], parameters(), 0.5, -1, 2)
    assert len(tails) == 1
    np.testing.assert_allclose(tails[0]["points"], [[145, 41], [90, 41]])
    parallel = line("neighbour", [18, 52], [91, 52])
    divide = line("divide", [15, 46], [95, 46], "valley")
    band = model.overlap(np.array(winner["points"]), np.array(parallel["points"]), 0.1)
    assert model.separated(frame, band, [divide], "ridge")
    assert model.unique_parts(frame, parallel, winner, [divide], parameters(), 0.5, -1, 2) == [
        parallel
    ]


def test_distinct_caps_or_courtyard_do_not_merge():
    pix = np.full((95, 160, 3), 95, np.uint8)
    pix[29:32] = 230
    pix[41:44] = 230
    frame = model.Aerial(Image.fromarray(pix), box(0, 0, 159, 94), 0.1)
    a, b = np.array([[20, 30], [120, 30]]), np.array([[20, 42], [120, 42]])
    band = model.overlap(a, b, 0.1)
    assert model.separated(frame, band, [], "ridge")
    hole = box(0, 0, 159, 94).difference(box(52, 34, 74, 38))
    assert model.separated(model.Aerial(image(), hole, 0.1), band, [], "ridge")


def test_even_a_subpixel_courtyard_splits_neighboring_surfaces():
    left = np.array([[20.0, 30.0], [120.0, 30.0]])
    right = left + [0.0, 0.9]
    band = model.overlap(left, right, 0.1)
    cut = box(0, 0, 159, 94).difference(box(32, 30.2, 72, 30.6))
    assert model.separated(model.Aerial(image(), cut, 0.1), band, [], "ridge")


def test_fixed_weights_have_no_length_decay_and_use_directional_displacement():
    card, w = model.registered(model.REGISTRATION.read_bytes())
    np.testing.assert_equal(w["kernel"][:, model.FEATURES.index("distance_from_seed")], 0.0)
    assert w["pair"].shape == (len(model.PAIR_FEATURES),) and np.ptp(w["pair"]) > 0
    assert card["pairTraining"]["distinctSurveyPairDirections"] > 0
    assert hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest() == card["sourceSha256"]


def test_finished_graph_rejects_an_extension_that_adds_a_parallel_pair():
    frame = model.Aerial(image(), box(10, 10, 152, 85), 0.1)
    a = line("one", [28, 40], [62, 40])
    b = line("two", [76, 42], [119, 42])
    layer = {"lines": [a, b], "apexes": []}
    policy = options(ext=0.5, bridge=1)
    assert model.possible_doubles(layer["lines"], frame.g) == 0
    raw = model.reconstruct(frame, layer, parameters(), policy)
    assert model.possible_doubles(raw["lines"], frame.g) > 0
    guarded = model.reconstruct(
        frame, layer, parameters(), {k: {**p, "guard": "noNew"} for k, p in policy.items()}
    )
    assert guarded["lines"] == [a, b]


def test_native_crop_and_full_image_agree_given_the_same_detected_start():
    from shapely.affinity import translate

    img = image()
    roof = box(20, 20, 144, 82)
    a = line("ridge", [34, 40], [70, 40])
    policy = options()
    whole = model.reconstruct(model.Aerial(img, roof, 0.1), {"lines": [a]}, parameters(), policy)
    offset = np.array([15, 12])
    shifted = {**a, "points": (np.array(a["points"]) - offset).tolist()}
    part = model.reconstruct(
        model.Aerial(img.crop((15, 12, 150, 90)), translate(roof, xoff=-15, yoff=-12), 0.1),
        {"lines": [shifted]},
        parameters(),
        policy,
    )
    np.testing.assert_allclose(
        whole["lines"][0]["points"], np.array(part["lines"][0]["points"]) + offset, atol=0.0001
    )
