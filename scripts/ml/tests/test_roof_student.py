"""End-to-end checks for photo inference and the optional laser path."""

import numpy as np
import pytest
from scripts.ml import roof_student_decision as choice
from scripts.ml import roof_student_guard as guarded
from scripts.ml.roof_eave_profiles import profiles
from scripts.ml.training.review_roof_student import verify_extra
from scripts.ml.training.student_development import development
from scripts.ml.training.student_roof_data import DEST, WORK, prev, read
from shapely import LineString, Polygon, from_wkt


def test_laser_profile_detects_gap_and_respects_edges():
    q = np.array([[40, 90], [40, 40], [170, 40], [170, 90]])
    z = np.zeros((180, 220), dtype="f4")
    z[90:160, 40:170] = 7
    z[40:90, 40:170] = 3
    p = profiles(z, q, 0.1, spacing=0.1)
    assert p[0] == 1 and p[27] == 0
    assert np.allclose(profiles(z + 500, q, 0.1, spacing=0.1), p)
    z[82:91, 40:170] = 0
    assert profiles(z, q, 0.1, spacing=0.1)[27] > 0.8
    assert profiles(z[:72], q, 0.1, spacing=0.1) is None


def test_evidence_cannot_override_neighbour():
    p = Polygon([(40, 90), (170, 90), (170, 160), (40, 160)])
    ring = [[40, 90], [40, 40], [170, 40], [170, 90]]
    x = np.zeros(95)
    x[15:22] = [65, 13, 5, 2.6, 1, 0.71, 0.71]
    z = np.ones(77)
    model = guarded.live.weights()
    for m in model["photo"]:
        m.update(coef=[0] * len(m["coef"]), bias=10.0)

    def apply(dist=4, complete=True, **opts):
        return choice.decide(
            p,
            0,
            ring,
            0,
            0.1,
            None,
            x,
            model,
            clearance=dist,
            complete=complete,
            laser=z,
            student=z,
            **opts,
        )

    assert Polygon(apply()["pick"]["outline"]).covers(p)
    for r in (
        apply(1.25),
        apply(np.nan),
        apply(complete=False),
        apply(veto=True),
        apply(seams=[LineString([(50, 70), (60, 120)])]),
    ):
        assert r["pick"] is None and r["draft"] is None
    z[3] = np.nan
    assert apply()["pick"] is None


def test_disjoint_and_sealed():
    verify_extra()
    for g in ("local", "survey", "fresh", "new", "check"):
        with pytest.raises(ValueError):
            development(g)
    initial = read(DEST / "reserve.json")
    check = read(DEST / "check" / "reserve.json")
    a = {r[0] for r in initial["tiles"]}
    b = {r[0] for r in check["tiles"]}
    plan = read(prev.WORK / "plan.json")
    assert len(a) == 25 and len(b) == 15 and not a & b
    assert not (a | b) & (set(plan["tiles"]) | set(plan["oldTiles"]))
    ids = {r["uid"] for r in read(WORK / "check.json")["rows"]}
    assert len(ids) == 1297
    for split in ("new", "calibration", "wide-calibration", "validation"):
        assert not ids & {r["uid"] for r in read(WORK / (split + "-photo.json"))["rows"]}
    assert not ids & {r["uid"] for r in read(prev.WORK / "fit-contact.json")["rows"]}


def test_known_tradeoffs_and_edits():
    s = read(DEST / "results.json")
    assert (
        read(DEST / "predictions.json")["changes"]
        == read(prev.DEST / "predictions.json")["changes"]
    )
    assert s["local"]["protected"] == pytest.approx({"227": 0.8264, "238": 0.911605}, abs=0.00001)
    assert s["local"]["stats"]["edited"]["new"]["recovered"] == 17
    assert s["local"]["stats"]["accepted"]["new"]["falseAddition"] == 0
    for tag in s["summary"].values():
        for kind in ("intact", "level"):
            assert tag[kind]["safe"]["neighbour"] == tag[kind]["draft"]["neighbour"] == 0
    target = s["summary"]["standard"]["focus"]
    assert (
        target["n"] == 46
        and target["safe"]["recovered"] == 2
        and target["draft"]["recovered"] == 25
    )
    assert s["summary"]["new"]["level"]["safe"]["misses"] == 388
    # Preserve visibility of the fresh error instead of promoting it as a win.
    assert s["summary"]["check"]["level"]["safe"]["false"] == 3


@pytest.mark.parametrize(
    "group,idx,expected",
    [("survey", 1174, "draw"), ("unseen", 105, "draw"), ("repeat", 533, "dark join")],
)
def test_live_image_reload(group, idx, expected):
    import cv2
    import rasterio
    from scripts.ml.training.contact_heights import ORIGINS, SOURCES
    from scripts.ml.training.lower_section_neighbours import exclusions

    r = read(WORK / (group + "-photo.json"))["rows"][idx]
    uid = r["uid"]
    entry = read(prev.bank.WORK / (group + "-images.json"))["photos"][uid]
    path, t = entry["path"], entry["tile"]
    im = cv2.imread(path)[:, :, ::-1].copy()
    near = exclusions(group)[uid]
    pos = read(ORIGINS / (t + ".json"))[uid]
    with rasterio.open(read(SOURCES)["tiles"][t]["path"]) as src:
        grid = src.read(1, masked=True).astype("f4").filled(np.nan)
    args = from_wkt(r["p"]), im, r["g"], guarded.load()
    context = dict(neighbours=near, surface=grid, origin=np.array(pos["lo"]) * r["g"])
    q = guarded.propose(*args, **context)
    assert q["decision"] == expected
    selected = q["accepted"] if expected == "draw" else q["draft"]
    assert Polygon(selected["part"]).symmetric_difference(Polygon(r["ring"])).area < 0.001
    if expected != "draw":
        assert not q["accepted"]
    rgb = guarded.propose(*args, neighbours=near)
    assert rgb["source"] == "photo" and not rgb["accepted"]
    assert guarded.propose(*args, protected=True) is None
    assert guarded.propose(*args, scope="unit") is None
    assert not guarded.propose(*args, **dict(context, neighbours=[Polygon(r["ring"])]))["accepted"]
