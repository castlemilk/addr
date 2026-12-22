"""Synthetic contract checks for the offline decoders and for review-only proposal safety."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from scripts.ml import roof_surface_decoder as model
from scripts.ml.training import fieldwork_roof_decoder as delivery
from scripts.ml.training import infer_roof_decoder as inference
from scripts.ml.training import project_roof_decoder as projection
from scripts.ml.training import side_roof_decoder as sides
from scripts.ml.training import train_roof_decoder as fit
from shapely import Polygon, box
from shapely.affinity import translate
from shapely.geometry import mapping


def test_masks_holes_targets_and_corner_type():
    full = Polygon([(12, 12), (91, 12), (91, 64), (61, 64), (61, 120), (12, 120)])
    r = dict(
        full=mapping(full),
        primary=mapping(box(12, 12, 61, 120)),
        fullCorners=[dict(setback=False, point=(91, 12)), dict(setback=True, point=(61, 64))],
    )
    whole, main, side, edge, tip, step = fit.targets(r, 144, 144)
    assert np.array_equal(main + side, whole)
    assert side[30, 76] == 1 and main[30, 76] == 0 and edge[32, 12] == 1
    assert tip[12, 91] > 0.9 and step[64, 61] > 0.9 and step[12, 91] == 0
    courtyard = box(10, 10, 133, 133) - box(41, 41, 95, 95)
    mask, dist = model.spatial(model.fill(courtyard, 144, 144))
    assert not mask[67, 64] and dist[67, 64] < 0 < dist[18, 60]


def test_pixel_centre_inverse():
    p = np.array([(0, 0), (91.25, 122.81), (371, 258)])
    np.testing.assert_allclose(
        (model.pixels(p, 372, 259) + 0.5) * [372 / 144, 259 / 144] - 0.5, p, atol=1e-6
    )


def test_two_scales_and_bad_feature_grid():
    stats = [(np.zeros(256, "f"), np.eye(256, 16, dtype="f"))] * 2
    raw = dict(f0=np.ones((256, 72, 72), "f"), f1=np.full((256, 36, 36), 2, "f"))
    features = model.project(raw, stats)
    assert features.shape == (32, 72, 72)
    assert (features[:16] == 1).all() and (features[16:] == 2).all()
    raw["f1"][6, 0, 3] = np.nan
    with pytest.raises(ValueError, match="feature grid"):
        model.project(raw, stats)
    with pytest.raises(ValueError, match="feature grid"):
        model.project(dict(f0=raw["f1"]), stats)


@pytest.mark.parametrize("sam", [True, False])
def test_six_heads_gradients_and_prior_free_colour(sam):
    with torch.random.fork_rng():
        torch.manual_seed(12)
        net = model.RoofDecoder(sam)
        data = torch.randn(1, 3, 32, 32)
        prompt = torch.randn(1, 2, 32, 32)
        feat = torch.randn(1, 32, 16, 16)
        out = net(data, prompt, feat)
        assert out.shape == (1, 6, 32, 32)
        assert torch.equal(out, net(data, prompt, feat * 0)) != sam
        model.objective(out, torch.zeros_like(out)).backward()
        grad = net.head[-1].weight.grad
        assert torch.isfinite(grad).all() and (grad.flatten(1).abs().sum(1) > 0).all()


def test_joint_fit_retains_real_setback_and_reversals_are_rejected():
    p = Polygon([(30, 30), (90, 30), (90, 60), (65, 60), (65, 91), (30, 91)])
    n = sides.edges.spans(p)[2]
    q = sides.intersect(p, 0.1, n @ [0.7, -0.5], (150, 150))
    assert q.equals_exact(translate(p, 7, -5), 0.0001)
    assert sides.intersect(p, 0.1, np.array([0, 0, 4, 0, 0, 0]), (150, 150)) == p
    assert sides.intersect(p, 0.1, n @ [1, 0], (94, 94)) == p
    with pytest.raises(ValueError):
        sides.intersect(p, 0.1, np.full(6, np.nan), (120, 120))


def test_courtyard_is_not_overwritten():
    p = box(33, 30, 100, 105) - box(61, 51, 93, 70)
    assert sides.intersect(p, 0.1, np.full(4, 0.3), (150, 150)) == p
    raw = np.ones((6, 144, 144), dtype="f")
    rgb = np.zeros((144, 144, 3), np.uint8)
    assert inference.polygon(raw, rgb, p, 0.1) == (p, p, 0.0)


def test_ribbon_search_limit_and_weak_evidence():
    p = box(41, 43, 100, 99)
    im = np.zeros((123, 152, 3), np.uint8)
    latent = np.ones((32, 72, 72), dtype="f")
    strips = sides.ribbons(im, latent, p, 0.12)
    assert strips.shape == (4, 62, 91) and np.allclose(strips[:, 30:], 1)
    scores = np.zeros((4, 71), dtype="f")
    scores[0, 35 + 22] = 20
    scores[1, 35 - 3] = 20
    move, confidence = projection.displacement(scores, 0.12, p)
    assert move[0] == 0 and abs(move[1] + 0.3) < 1e-5
    assert confidence[1] > 0.9 and confidence[2] < 0.2
    assert projection.apply(p, (152, 123), 0.12, (move, confidence), 1.01) == p
    with pytest.raises(ValueError):
        sides.ribbons(im, latent[:16], p, 0.12)


def test_visual_trace_affine_and_out_of_frame():
    src = dict(id=1, w=31, h=22, mat=[[0, -1, 23], [1, 0, 4]])
    actual = delivery.native(src, dict(xy=[[1, 1], [4, 1], [4, 8], [1, 8]]))
    assert actual == [[22, 5], [22, 8], [15, 8], [15, 5]]
    with pytest.raises(ValueError):
        delivery.native(src, dict(xy=[[1, 1], [33, 1], [4, 8], [1, 8]]))


def test_upload_never_replaces_an_existing_review():
    row = dict(
        id="proposal",
        metadata=dict(addr=dict(trainingEligible=False)),
        annotations=[],
        status="unreviewed",
        source={},
        title="t",
        adapter="image",
        notes="",
        tags=[],
        projectId="p",
    )
    remote = deepcopy(row)
    remote["metadata"]["addr"]["push"] = {"revision": 1}
    delivery.verify(row, remote)
    remote["annotations"].append({"id": "human-edit"})
    with pytest.raises(ValueError, match="Preserve"):
        delivery.verify(row, remote)
    assert not row["annotations"]


def test_preview_requires_matching_frame_and_never_overwrites(tmp_path):
    from scripts.ml.training import preview_roof_decoder as preview

    photo = tmp_path / "frame.png"
    photo.write_bytes(b"changing source")
    hint = tmp_path / "hint.json"
    hint.write_text('{"sha256":"different"}')
    result = tmp_path / "draft.json"
    with pytest.raises(ValueError, match="another image"):
        preview.preview(photo, hint, result)
    result.write_text("preserve")
    with pytest.raises(FileExistsError):
        preview.preview(photo, hint, result)
    assert result.read_text() == "preserve"


def test_preview_rejects_bad_geometry():
    from scripts.ml.training.preview_roof_decoder import polygon

    a = [[11, 11], [11, 45], [37, 45], [37, 11]]
    assert polygon(a, 0.12, (64, 64)).equals(box(11, 11, 37, 45))
    for val in [a + [a[-1]], [a[1], a[3], a[2], a[0]], a + [[-1, 5]]]:
        with pytest.raises(ValueError):
            polygon(val, 0.12, (64, 64))
    with pytest.raises(ValueError):
        polygon(a, 0, (64, 64))
