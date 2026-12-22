"""Read-only report of drawings, alternatives, and the independent photo-fit layer."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import from_wkt
from shapely.geometry import Polygon

from .replay_section_choice import previous
from .review_lower_sections import recover_photo
from .section_rank_data import OUT, PREV, TESTS, bank, digest, read, tables


def cards():
    data = read(OUT / "checked.json")
    photo = read(OUT / "photo.json")
    audit = read(OUT / "gradients.json")
    assert audit["photo"] == digest(OUT / "photo.json")
    by_edge = {(p["group"], p["key"], p["edge"]): p for p in audit["rows"]}
    assert photo["forecast"] == digest(OUT / "checked.json")
    for g in (*TESTS, "wide"):
        wide = g == "wide"
        result = read(OUT / ("wide.json" if wide else "stress.json"))
        assert result["forecast"] == photo["forecast"]
        metrics = {r["key"]: r for r in result["rows"] if r["group"] == g}
        fits = {r["key"]: r for r in photo["groups"].get(g, [])}
        if not wide:
            info = read(bank.WORK / (g + "-images.json"))["photos"]
            labels = read(bank.SOURCE / (g + ".json"))["items"]
        before = iter(previous(g))
        checks = iter(data["groups"][g])
        for tile, rows, _, _, _ in tables(g, judge=wide, context=True):
            for r in rows:
                uid, _, b = next(before)
                v = next(checks)
                assert r["key"] == v["key"] and r["uid"] == v["uid"] == uid
                rec = metrics.get(r["key"])
                if (
                    not rec
                    or rec["kind"] == "intact"
                    and not (rec["before"]["changed"] or rec["after"]["changed"])
                ):
                    continue
                k = uid[3:11] + ("-C" if rec["kind"] == "intact" else "")
                if wide:
                    path = recover_photo(uid, tile)
                else:
                    path = Path(info[uid]["path"])
                    assert info[uid]["sha256"] == digest(path)
                size = list(Image.open(path).size)
                p = from_wkt(r["p"])
                base = list(p.exterior.coords)
                t = from_wkt((r if wide else labels[int(r["key"])])["reference"])
                a = v["accepted"]
                old = b["outline"] if b else base
                new = a["outline"] if a else base
                scores = [100 * rec[x]["iou"] for x in ("before", "after")]
                for i, q in enumerate((old, new)):
                    z = Polygon(q)
                    assert abs(scores[i] - 100 * z.intersection(t).area / z.union(t).area) < 1e-6
                if rec["after"]["false"]:
                    status = "False addition"
                    note = "Less than 65% of the addition falls inside the survey. Hold for review."
                elif rec["after"]["recovered"]:
                    status = "Recovered" if not rec["before"]["recovered"] else "Retained"
                    note = "The projected footprint covers the lower section. The roof use and height are unconfirmed."
                elif rec["kind"] == "intact":
                    status = "Removed false addition"
                    note = "The new check keeps the complete footprint intact."
                elif not rec["viable"]:
                    status = "Missing shape"
                    note = "No single candidate covers the missing area with enough precision."
                elif not rec["clear"]:
                    status = "Check neighbour"
                    note = "All matching candidates come within 25 cm of a mapped neighbour."
                elif a:
                    status = "Partial"
                    note = "A lower section was drawn but covers less than 65% of the missing area."
                else:
                    status = "Review"
                    note = (
                        "The top suggestion matches the survey but was held back."
                        if rec["top"]["first"]
                        else "The model has no confident match. Compare the ranked suggestions with the survey."
                    )
                fit = fits.get(r["key"])
                if fit:
                    assert Polygon(fit["original"]).equals(Polygon(new))
                if k == "509DD56C":
                    note = "The tile colour continues past the upper-left line. The proposed eave moves 0.70 m out and steps in 0.55 m along the top. The grey roof stays attached. The pale strip to the left remains unverified."
                edge = max(fit["edges"], key=lambda x: x["shiftM"]) if fit else None
                yield dict(
                    id=k,
                    gradient=by_edge.get((g, r["key"], edge["index"])) if edge else None,
                    photo=os.path.relpath(path, OUT),
                    size=size,
                    before=old,
                    after=new,
                    ref=list(t.exterior.coords),
                    scores=scores,
                    status=status,
                    note=note,
                    title=("Wider aerial" if wide else "Standard aerial")
                    + (" · Complete roof" if rec["kind"] == "intact" else " · Lower section"),
                    fit=fit["outline"] if fit else None,
                    edge=edge,
                    fitIoU=(
                        100
                        * Polygon(fit["outline"]).intersection(t).area
                        / Polygon(fit["outline"]).union(t).area
                    )
                    if fit
                    else None,
                    group="wide" if wide else "standard",
                    target=rec["kind"] == "level"
                    and rec["viable"]
                    and not rec["before"]["recovered"],
                    matched=rec["top"]["first"],
                    choice=v["decision"],
                    seam=[a["part"][0], a["part"][-2]] if a and a.get("part") else None,
                    proposals=[r["q"][i] for i in v["top"]],
                    missing=[rec[x]["missingM2"] for x in ("before", "after")],
                    extra=[rec[x]["excessM2"] for x in ("before", "after")],
                )
    assert read(OUT / "predictions.json")["changes"] == read(PREV / "predictions.json")["changes"]
    for c in json.loads(
        (PREV / "review.js").read_text().removeprefix("const ROOFS = ").rstrip(";\n")
    ):
        if c.get("local"):
            yield dict(
                id=c["id"],
                group="control" if c.get("control") else "edit",
                photo="../" + c["photo"],
                size=c["size"],
                before=c["after"],
                after=c["after"],
                holes=c["afterHoles"],
                ref=c["ref"],
                refholes=c["refHoles"],
                scores=c["scores"][-1:] * 2,
                title=c["title"],
                status="Unchanged",
                note=c["note"],
                proposals=[],
                missing=[0, 0] if c.get("control") else c["missing"][-1:] * 2,
                extra=[0, 0] if c.get("control") else c["outside"][-1:] * 2,
            )


def transfer(run):
    # Restore the identical wider RGB window and check the hash against inference.
    import hashlib

    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    from .section_rank_data import CACHE, large

    dest = CACHE / ("confirmation" if run == "confirm" else "replication")
    pred = read(OUT / (run + "-predictions.json"))
    assert pred["scale"] == digest(OUT / "scale.json")
    assert pred["manifest"] == digest(dest / "manifest.json")
    plan = read(dest / "plan.json")
    maps = {Path(p).name[:9]: Path(p) for p in plan["paths"]}
    result = read(OUT / (run + ".json"))
    assert result["forecast"] == digest(OUT / (run + "-predictions.json"))
    scores = {(r["tile"], r["key"]): r for r in result["rows"]}
    entries = iter(pred["rows"])
    for tile, _, _, _ in read(dest / "manifest.json")["tiles"]:
        source = read(dest / (tile + "-inputs.json"))
        target = read(dest / (tile + "-labels.json"))
        path = maps[tile]
        raw = None
        for i, (r, label) in enumerate(zip(source["items"], target, strict=True)):
            v = next(entries)
            uid = r["uid"]
            assert uid == v["uid"] == label["uid"] and tile == v["tile"]
            if not (v["before"] or v["after"]):
                continue
            mark = scores[tile, i]
            if raw is None:
                raw = dict(read(path))
            main = large.surface(raw[uid], np.zeros(2), 0.125)[0][2].simplify(0.96)
            lo = np.floor(np.array(main.bounds[:2]) + [0, 8000] - 120)
            hi = np.ceil(np.array(main.bounds[2:]) + [0, 8000] + 120)
            w, h = map(int, hi - lo)
            with rasterio.open(path.with_name(tile + ".tif")) as raster:
                rgb = np.moveaxis(
                    raster.read(
                        (1, 2, 3),
                        window=Window(*(lo * 1.25), w * 1.25, h * 1.25),
                        out_shape=(3, h, w),
                        resampling=Resampling.average,
                    ),
                    0,
                    2,
                ).copy()
            if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
                raise ValueError("Different image")
            photo = dest / (uid + ".png")
            Image.fromarray(rgb).save(photo)
            original = list(from_wkt(r["p"]).exterior.coords)
            t = from_wkt(label["reference"])
            b, a = [(v[j] or {}).get("outline", original) for j in ("before", "after")]
            scores_pct = [mark[j]["iou"] * 100 for j in ("before", "after")]
            for pts, score in zip([b, a], scores_pct, strict=True):
                poly = Polygon(pts)
                assert abs(100 * poly.intersection(t).area / poly.union(t).area - score) < 1e-6
            if mark["after"]["false"]:
                status = "False addition"
                note = "Most of this proposal falls outside the survey or the match is below the 65% precision threshold."
            elif mark["after"]["recovered"]:
                status = "Retained" if mark["before"]["recovered"] else "Recovered"
                note = "The lower section meets both coverage and precision thresholds."
            elif mark["before"]["recovered"]:
                status = "Lost recovery"
                note = "The previous model found the section. The new selection rule held it for review."
            elif label["kind"] == "intact":
                status = "Removed false addition"
                note = "The earlier extension fell outside the surveyed footprint."
            else:
                status = "Partial" if v["after"] else "Missed"
                note = "The remaining omission exceeds the recovery threshold."
            part = (v["after"] or {}).get("part")
            yield dict(
                id=uid[3:11] + ("-C" if label["kind"] == "intact" else ""),
                group=run,
                photo=os.path.relpath(photo, OUT),
                size=[w, h],
                before=b,
                after=a,
                ref=list(t.exterior.coords),
                title=("Additional comparison" if run == "confirm" else "Independent confirmation")
                + " · "
                + tile,
                scores=scores_pct,
                status=status,
                note=note,
                proposals=[],
                choice=v["decision"],
                seam=[part[0], part[-2]] if part else None,
                missing=[mark[j]["missingM2"] for j in ("before", "after")],
                extra=[mark[j]["excessM2"] for j in ("before", "after")],
            )
    assert next(entries, None) is None


def run():
    allcases = list(cards()) + list(transfer("confirm")) + list(transfer("replication"))
    priority = [
        "509DD56C",
        "FE9041B7",
        "5722E311",
        "3645769E",
        "9C9479B6",
        "A6ED87B1",
        "227",
        "238",
        "38CB0C2D",
        "6BA1ABDF-C",
        "C2989248-C",
    ]
    allcases.sort(key=lambda c: priority.index(c["id"]) if c["id"] in priority else 100)
    assert len(set(r["id"] for r in allcases)) == len(allcases)
    assert sum(c.get("target", False) and c["group"] == "standard" for c in allcases) == 108
    (OUT / "review.js").write_text(
        "const ROOFS = " + json.dumps(allcases, separators=(",", ":"), allow_nan=False) + ";\n"
    )
    with (OUT / "review.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "group",
                "status",
                "beforeIoUPercent",
                "afterIoUPercent",
                "missingBeforeM2",
                "missingAfterM2",
                "outsideBeforeM2",
                "outsideAfterM2",
                "oldMissWithMatch",
                "firstChoiceMatches",
                "action",
            ]
        )
        for c in allcases:
            w.writerow(
                [
                    c["id"],
                    c["group"],
                    c["status"],
                    *np.round([*c["scores"], *c["missing"], *c["extra"]], 4),
                    c.get("target", ""),
                    c.get("matched", ""),
                    c.get("choice", ""),
                ]
            )
    print(len(allcases), "cases")


if __name__ == "__main__":
    run()
