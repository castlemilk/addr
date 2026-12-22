"""Check live inference against locked survey runs, including the isolated-cover path."""

import cv2
import numpy as np
import pytest
from scripts.ml import roof_oblique_detector as model
from scripts.ml.training.collect_oblique_eaves import choices, jobs, previous, raster
from scripts.ml.training.reserve_oblique_roofs import DEST, OUT, digest, read
from scripts.ml.training.train_return_selector import bank
from shapely import Point, Polygon, from_wkt


@pytest.fixture(scope="module")
def weights():
    return model.load()


def source(i):
    f = next(f for f in bank("confirm") if f["index"] == i)
    for _, tile, src, _, batch in jobs("confirm"):
        if tile != f["tile"]:
            continue
        _, r, others, path, _ = next(z for z in batch if z[0] == i)
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        return (
            from_wkt(r["p"]),
            r,
            rgb,
            dict(neighbours=others, surface=raster(src), origin=np.asarray(f["lo"]) * r["g"]),
        )
    raise ValueError("Photo not found")


@pytest.mark.parametrize("index,expected", [(1963, "complete"), (1887, "review cover")])
def test_live_correction(index, expected, weights):
    p, r, rgb, ctx = source(index)
    assert model.versions() == weights[1]["versions"]
    earlier = model.previous.propose(p, rgb, r["g"], weights[0], **ctx)
    got = model.propose(p, rgb, r["g"], weights, **ctx)
    frozen = read(OUT / "confirm-changes.json")[str(index)]
    assert earlier["accepted"] and got["decision"] == expected
    if index == 1887:
        assert got["accepted"] is None and got["draft"] and got["separate"]["review"]
        np.testing.assert_allclose(got["separate"]["part"], frozen["separate"]["part"])
    else:
        final = got["accepted"]
        assert final["eaveAngle"] == -16 and final["review"]
        np.testing.assert_allclose(final["outline"], frozen["pick"]["outline"], atol=1e-5)
        new = Polygon(final["outline"])
        assert new.is_valid and p.difference(new).area < 1e-6
        assert all(Polygon(final["part"]).distance(o) * r["g"] > 1.25 for o in ctx["neighbours"])
        assert not model.propose(p, rgb, r["g"], weights, **dict(ctx, protected=True))
        for opts in (dict(neighbours=None), dict(incomplete=True), dict(surface=None)):
            trial = model.propose(p, rgb, r["g"], weights, **dict(ctx, **opts))
            assert trial == model.previous.propose(p, rgb, r["g"], weights[0], **dict(ctx, **opts))


def test_new_corner_cannot_run_into_seam_or_neighbour(weights):
    p, r, rgb, ctx = source(1963)
    data = choices("confirm")[1963]["choices"]
    alt = data[model.rank(data, weights[1])]
    corner = Point(alt["ring"][1])
    seed = Polygon(data[0]["ring"])
    assert corner.distance(seed) > 1.0
    for options in (dict(seams=[corner.buffer(1.0)]), dict(neighbours=[corner.buffer(0.1)])):
        z = model.edges.observe(p, r["edge"], data[0]["ring"], rgb, r["g"], **dict(ctx, **options))
        if z:
            assert all(not Polygon(a["ring"]).intersects(corner.buffer(0.1)) for a in z if a["ok"])
    assert not model.edges.observe(
        p, r["edge"], data[0]["ring"], rgb, r["g"], **dict(ctx, spacing=0)
    )
    assert not model.edges.observe(
        p,
        r["edge"],
        data[0]["ring"],
        rgb,
        r["g"],
        **dict(ctx, surface=np.full_like(ctx["surface"], np.nan)),
    )


def test_drafts_are_not_authorised_by_rotation(weights):
    r, a = previous("confirm")
    u = r[1963]
    p = from_wkt(u["p"])
    old = a[1963]
    obs = choices("confirm")[1963]["choices"]
    for key in ("draft", "separate"):
        before = dict(old, pick=None, action="check", **{key: dict(part=old["pick"]["part"])})
        new = model.correct(p, u["edge"], before, obs, weights[1])
        assert new["pick"] is None
        if key == "draft":
            assert new is before
        else:
            assert "outline" not in new[key] and new[key]["eaveAngle"] == -16


def test_no_rotation_on_tie_and_strong_drop_protects_roof(weights):
    obs = choices("confirm")[1963]["choices"]
    assert model.rank(obs, dict(weights[1], rotate=1.0)) is None
    dark = choices("confirm")[1887]["choices"][0]
    assert model.uncertain_front(dark)
    dark["stats"][2][5] = 0.90
    assert not model.uncertain_front(dark)


def test_freeze_and_local_preservation():
    sealed = read(OUT / "sealed.json")
    assert sealed["model"] == digest(OUT / "model.json")
    assert read(OUT / "predictions.json")["rows"] == read(DEST / "predictions.json")["rows"]
    for g, entry in sealed["output"].items():
        assert entry["changes"] == digest(OUT / (g + "-changes.json"))
    old = read(DEST / "local.json")["scores"]
    rows = read(OUT / "local.json")["scores"]
    assert len(rows) == 190
    assert [r["metrics"]["new"] for r in rows] == [r["metrics"]["new"] for r in old]
    assert {r["code"] for r in rows} >= {"227", "238"}


def test_laser_proposals_need_valid_grid():
    from scripts.ml import roof_laser_proposals as laser
    from shapely import box

    p = box(33, 30, 89, 62)
    surface = np.zeros((160, 160), dtype="f4")
    surface[30:63, 33:90] = 7
    surface[63:99, 43:81] = 3
    z = laser.proposals(p, surface.shape, 0.125, surface, np.zeros(2), 0.125)
    assert z and all(len(q["x"]) == 40 for q in z)
    assert laser.safe(p, z[0], 0.125, [])
    assert not laser.safe(p, z[0], 0.125, None)
    assert not laser.safe(p, z[0], 0.125, [Polygon(z[0]["ring"])])
    assert not laser.proposals(p, surface.shape, 0.125, None, np.zeros(2))
    assert not laser.proposals(p, surface.shape, 0.125, surface, np.array([-8.0, 0]), 0.125)
    surface[72, 60] = np.nan
    assert not laser.proposals(p, surface.shape, 0.125, surface, np.zeros(2), 0.125)


def test_laser_model_reload_and_review_only():
    from scripts.ml.training.reserve_oblique_roofs import CACHE, NAME
    from scripts.ml.training.train_laser_proposals import predict

    cfg = read(OUT / "laser-model.json")
    assert cfg["limit"] is None
    assert cfg["weights"] == digest(OUT / "laser.npz")
    scores = read(CACHE / "laser-scores.json")
    data = read(CACHE / (NAME + "-laser.json"))["rows"]
    batch = next(iter(data.values()))
    with np.load(OUT / "laser.npz") as f:
        answers = predict(batch, dict(f))
    for a, b in zip(answers, scores[: len(batch)], strict=True):
        np.testing.assert_allclose(a, b)
    assert read(OUT / "laser-audit.json")["report"]["reviewOnly"]
    assert not read(OUT / (NAME + "-changes.json"))
