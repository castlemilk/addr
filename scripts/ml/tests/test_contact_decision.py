"""Training isolation, drawing and the partial-span review boundary."""

import numpy as np
import pytest
from scripts.ml import roof_contact_detector as detector
from scripts.ml.roof_section_relief import relief
from scripts.ml.training.section_contact_data import DEST, OUT, SPLITS, WORK, digest, manifest, read
from scripts.ml.training.section_contact_labels import development
from shapely import LineString, Polygon, box, from_wkt


def trial():
    p = Polygon([(16, 80), (136, 80), (136, 180), (16, 180)])
    q = [[16, 80], [16, 40], [136, 40], [136, 80]]
    return p, q


def test_separate_tiles_and_buildings():
    m = read(WORK / "plan.json")
    tiles = set(m["oldTiles"])
    seen = set(m["excluded"])
    for g in SPLITS:
        assert not tiles.intersection(m["groups"][g])
        tiles.update(m["groups"][g])
        ids = {r["uid"] for r in read(WORK / (g + "-contact.json"))["rows"]}
        assert not ids & seen
        seen |= ids
        assert len(ids) == sum(s[3] for s in manifest(g))
    for g in ("fresh", "survey", "local", "wide"):
        with pytest.raises(ValueError):
            development(g)


def test_elevation_is_a_relative_difference_and_requires_coverage():
    p, q = trial()
    p = Polygon(np.array(p.exterior.coords) + [20, 0])
    q = np.asarray(q) + [20, 0]
    z = np.zeros((220, 220), dtype=float)
    z[80:180, 36:156] = 6 + np.linspace(0, 3, 100)[:, None]
    z[40:80, 36:156] = 3
    fitted = relief(z, p, q, 0.1, spacing=0.1)
    assert fitted[3] > 0.95 and fitted[19] == 0 and fitted[51] > 0.95
    assert relief(z[:60], p, q, 0.1, spacing=0.1) is None
    z[70:84, 36:156] = 0
    assert relief(z, p, q, 0.1, spacing=0.1)[19] > 0.8


def test_map_and_step_cannot_be_overruled_by_high_confidence():
    p, q = trial()
    a = np.ones(95)
    a[15:22] = [48, 12, 4, 3, 1, 0.4, 0.4]
    z = np.ones(52)
    z[[3, 8, 19, 23, 36, 37, 44, 51]] = [1, 3, 0, 3, 1.2, 3, 1, 1]
    m = detector.refined()
    w = m["surface"]
    w["coefficient"] = [0] * len(w["mean"])
    w["bias"] = 9

    def call(known=True, dist=10, seams=(), prior=None):
        return detector.route(
            p, 0, q, 0, 0.1, prior, a, z, m, clearance=dist, complete=known, seams=seams
        )

    pick = call()["pick"]
    assert Polygon(pick["outline"]).covers(p)
    for decision in [call(False), call(dist=1.25), call(seams=(LineString([(25, 32), (25, 57)]),))]:
        assert not decision["pick"] and not decision["draft"]
    z[37] = 4 * m["limits"]["dropPerMetre"] + 0.05
    assert call()["action"] == "unsupported height change"
    z[37] = 2
    a[19] = 0.6
    draft = call()
    assert draft["pick"] is None and draft["draft"] and draft["draft"]["review"]
    z[19] = 0.8
    assert call(prior=pick)["action"] == "gap or ground"
    different = dict(pick, part=list(box(17, 42, 76, 80).exterior.coords))
    assert call(prior=different)["pick"] == different


def test_controls_real_edits_and_archives():
    data = read(DEST / "comparison.json")
    assert data["confirmation"] == digest(DEST / "confirmation.json")
    assert read(OUT / "predictions.json")["changes"] == read(DEST / "predictions.json")["changes"]
    local = read(DEST / "results.json")
    assert set(local["protected"]) == {"227", "238"}
    assert local["local"]["edited"]["new"]["recovered"] == 17
    assert local["local"]["accepted"]["new"]["falseAddition"] == 0
    for group in data["summary"].values():
        for k in ("intact", "level"):
            assert group[k]["safe"]["neighbour"] == group[k]["after"]["neighbour"] == 0
            assert group[k]["safe"]["false"] <= group[k]["before"]["false"]
        assert group["level"]["safe"]["misses"] < group["level"]["before"]["misses"]
    sub = data["summary"]["standard"]["subset"]
    assert sub["rows"] == 53 and sub["safe"] >= 2 and sub["recovered"] >= 7


def test_live_from_original_photo_and_raster():
    import cv2
    import rasterio
    from scripts.ml.training.contact_heights import ORIGINS, SOURCES
    from scripts.ml.training.section_contact_data import inputs

    cases = read(WORK / "fresh-contact.json")["rows"]
    r = next(
        v
        for v in cases
        if v["uid"].startswith("ID_98B93E60")
        and v["key"]
        == next(
            s["key"]
            for s in read(DEST / "fresh-recheck.json")["changed"]
            if s["uid"].startswith("ID_98B93E60") and s["kind"] == "level"
        )
    )
    tile = r["tile"]
    p = from_wkt(r["p"])
    rgb = cv2.imread(str(WORK / "chips" / (r["uid"] + ".png")))[:, :, ::-1].copy()
    _, near, _ = inputs(tile, next(row[1] for row in manifest("fresh") if row[0] == tile))
    path = read(SOURCES)["tiles"][tile]["path"]
    origin = np.asarray(read(ORIGINS / (tile + ".json"))[r["uid"]]["lo"]) * r["g"]
    with rasterio.open(path) as src:
        z = src.read(1, masked=True).astype("f4").filled(np.nan)
    args = p, rgb, r["g"], detector.load()
    m = detector.propose(*args, neighbours=near[r["uid"]], surface=z, origin=origin)
    assert m["accepted"] and m["decision"] == "draw"
    assert Polygon(m["accepted"]["part"]).symmetric_difference(Polygon(r["ring"])).area < 0.001
    assert not detector.propose(*args, protected=True)
    assert not detector.propose(*args, scope="unit")
    assert not detector.propose(*args, neighbours=[Polygon(r["ring"])], surface=z, origin=origin)[
        "accepted"
    ]
