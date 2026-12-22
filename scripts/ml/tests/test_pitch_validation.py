"""Pitch checks use independent blocks and explicit coverage/quality gates."""

import json

import numpy as np
from scripts.ml.experiments.roof_benchmark import pitch_validation as pitch
from scripts.ml.experiments.roof_benchmark import surface
from shapely.geometry import box, mapping


def test_replay_ignores_fit_blocks_and_excludes_zero_rgb_support(tmp_path):
    site = "fixture"
    size, gsd = 100, 0.2
    x, y = surface.grid(size, gsd)
    heldout = surface.check_blocks(size, gsd)
    dsm = np.where(heldout, 12 + 0.5 * x, 100 - 2 * y)
    # Include a hole whose heights would spoil the reference if sampled.
    geom = box(-9, -9, 9, 9).difference(box(-4, -4, 4, 4))
    dsm[(abs(x) < 4) & (abs(y) < 4)] = 90
    geometry = mapping(geom)
    measured = {"kind": "face", "plane_id": 0, "geometry": geometry, "plane": [0.5, 0, 12]}
    baseline = {"kind": "face", "geometry": geometry, "plane": [0, 0, 3]}
    for name in ("structure", "detections", "elevation"):
        (tmp_path / name).mkdir()
    np.save(tmp_path / "elevation" / f"{site}.npy", dsm)
    detection = {"predictions": {"dual_prompt": {"geometry": mapping(box(0, 0, size, size))}}}
    (tmp_path / "detections" / f"{site}.json").write_text(json.dumps(detection))

    def run(rgb):
        record = {
            "measured": {"status": "measured_planes", "features": [measured]},
            "rgb": {"status": "image_proposal", "features": rgb},
        }
        (tmp_path / "structure" / f"{site}.json").write_text(json.dumps(record))
        return pitch.evaluate_site(tmp_path, site, {"size": size, "gsd_m": gsd}, pitch.PROTOCOL)

    scored = run([baseline])
    assert scored["summary"]["paired_faces"] == 1
    errors = scored["faces"][0]["absolute_errors_deg"]
    assert errors["dsm"] < 1e-8
    assert np.isclose(errors["flat"], np.degrees(np.arctan(0.5)))
    assert np.isclose(errors["rgb"], errors["flat"])
    # Duplicate overlapping baselines are ambiguous support and cannot count twice.
    for no_unique_rgb in ([], [baseline, baseline]):
        out = run(no_unique_rgb)
        assert out["summary"]["status_counts"] == {"insufficient_rgb_coverage": 1}
        assert out["summary"]["errors_deg"]["dsm"]["mae"] is None


def test_rejects_sparse_collinear_and_nonplanar_checks():
    xy = np.column_stack((np.arange(100), np.zeros(100)))
    z = np.ones(100)
    ids = np.repeat(np.arange(5), 20)
    assert (
        pitch.check_plane(xy[:20], z[:20], ids[:20], pitch.PROTOCOL)["status"] == "too_few_pixels"
    )
    assert pitch.check_plane(xy, z, ids * 0, pitch.PROTOCOL)["status"] == "too_few_blocks"
    assert pitch.check_plane(xy, z, ids, pitch.PROTOCOL)["status"] == "insufficient_spatial_span"
    xy[:, 1] = np.tile(np.arange(10), 10)
    z[::2] += 3
    assert pitch.check_plane(xy, z, ids, pitch.PROTOCOL)["status"] == "residual_gate"
