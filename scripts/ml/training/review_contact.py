"""Write a review index with the source photos, independently scored drawings and drafts."""

import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import from_wkt

from .compare_contact_profile import ARCHIVES, DIR, GROUPS, METHODS, blocks, context, labels
from .section_contact_data import DEST, OUT, WORK, digest, large, read


def photo(t, uid, root, path):
    """Read only the source window, never a rendered overlay or a generated image."""
    target = WORK / "chips" / (uid + ".png")
    rows = read(root / (t + "-inputs.json"))["items"]
    expected = next(r["sha"] for r in rows if r["uid"] == uid)
    if not target.exists():
        raw = dict(read(path))[uid]
        p = large.surface(raw, np.zeros(2), 0.125)[0][2].simplify(0.96)
        lo = np.floor(np.array(p.bounds[:2]) + [0, 8000] - 120)
        w, h = (np.ceil(np.array(p.bounds[2:]) + [0, 8000] + 120) - lo).astype(int)
        with rasterio.open(path.with_name(t + ".tif")) as f:
            rgb = f.read(
                (1, 2, 3),
                window=Window(*(lo * 1.25), w * 1.25, h * 1.25),
                out_shape=(3, h, w),
                resampling=Resampling.average,
            )
        if not cv2.imwrite(str(target), np.moveaxis(rgb, 0, 2)[:, :, ::-1]):
            raise OSError(target)
    with Image.open(target) as im:
        if hashlib.sha256(im.tobytes()).hexdigest() != expected:
            raise ValueError("Changed source")
    return target


def local(old):
    for s in read(DEST / "local.json")["scores"]:
        k = s["code"]
        row = old[k]
        metrics = s["metrics"]["new"]
        yield dict(
            id=k,
            tag="local",
            kind=row["group"],
            title=row["title"],
            path="../" + row["photo"],
            size=row["size"],
            ref=row["ref"],
            holes=row.get("holes"),
            refholes=row.get("refholes"),
            before=row["after"],
            safe=row["after"],
            after=row["after"],
            note=row["note"] if k in ("227", "238") else "",
            action="Protected" if k in ("227", "238") else "Unchanged",
            focus=False,
            scores={m: metrics for m in METHODS},
        )


def cards(group, old, csvfile):
    selected = DIR / (group + "-selected.json")
    if digest(selected) != read(DEST / "confirmation.json")["selected"][group]:
        raise ValueError("Changed decision")
    scores = read(DIR / (group + "-scores.json"))
    photos = {t: Path(p) for t, p in read(WORK / "plan.json")["tiles"].items()}
    root = WORK
    if group in ARCHIVES:
        root, _, photos, _ = context(group)
    if group == "wide":
        root = large.DIR
        photos = {f.name[:9]: f for place in large.TILES for f in Path(place).glob("*.roofs.json")}
    if group == "standard":
        from .section_contact_data import bank
        from .section_rank_data import TESTS

        frames = {
            k: v for g in TESTS for k, v in read(bank.WORK / (g + "-images.json"))["photos"].items()
        }
    iterator = zip(scores, read(selected), blocks(group), labels(group), strict=True)
    for s, a, (r, _, _), (ref, other) in iterator:
        uid = r["uid"]
        if s["uid"] != uid or ref["uid"] != uid or a["uid"] != uid:
            raise ValueError("Mismatched photo")
        k = uid[3:11] + ("-C" if s["kind"] == "intact" else "")
        action = a["action"]
        csvfile.writerow(
            [
                group,
                uid,
                s["kind"],
                s["focus"],
                action,
                a["source"],
                *[
                    s[m][b]
                    for m in METHODS
                    for b in (
                        "recovered",
                        "false",
                        "iou",
                        "matchedM2",
                        "missingM2",
                        "excessM2",
                        "neighbour",
                    )
                ],
            ]
        )
        show = (
            s["focus"]
            or (s["kind"] == "level" and group not in ARCHIVES)
            or any(s[m]["changed"] for m in METHODS)
        )
        if not show:
            continue
        if group == "standard":
            src = Path(frames[uid]["path"])
        else:
            src = photo(r["tile"], uid, root, photos[r["tile"]])
        p = list(from_wkt(r["p"]).exterior.coords)
        shapes = {m: a[m]["outline"] if a[m] else p for m in METHODS}
        with Image.open(src) as im:
            size = im.size
        yield dict(
            id=k,
            tag=group,
            kind=s["kind"],
            path=os.path.relpath(src, DEST),
            size=size,
            ref=list(from_wkt(ref["reference"]).exterior.coords),
            **shapes,
            first=r["ring"],
            focus=s["focus"],
            scores={m: s[m] for m in METHODS},
            action=action,
            added=s["safe"]["changed"] and not s["before"]["changed"],
            error=s["safe"]["false"] and not s["before"]["false"],
            margin=round(r["clearance"], 1),
            others=[
                list(v.exterior.coords)
                for b in other
                for v in getattr(b, "geoms", [b])
                if v.geom_type == "Polygon" and v.distance(from_wkt(r["p"])) * r["g"] < 4
            ],
        )


def map_ablation():
    """Check if incomplete map coverage alone is preventing any local change."""
    from ..roof_contact_detector import refined, route
    from .collect_contact_rows import load
    from .section_contact_data import write

    r, x = load("local")
    model = refined()
    result = []
    for v in r:
        if "position" not in v:
            continue
        trial = route(
            from_wkt(v["p"]),
            v["edge"],
            v["ring"],
            v["j"],
            v["g"],
            v["prior"],
            x[v["position"]],
            None,
            model,
            clearance=v["clearance"],
            complete=True,
        )
        result.append(
            dict(
                uid=v["uid"], action=trial["action"], score=trial["score"], draw=bool(trial["pick"])
            )
        )
    write(
        DEST / "local-map-check.json",
        dict(rows=result, threshold=model["photo"]["threshold"], model=digest(DEST / "model.json")),
    )


def run():
    map_ablation()
    archive = json.loads(
        (OUT / "review.js").read_text().removeprefix("const ROOFS = ").strip().rstrip(";")
    )
    old = {r["id"]: r for r in archive}
    items = list(local(old))
    file = WORK / "scores.csv"
    with file.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "cohort",
                "building",
                "trial",
                "original53",
                "action",
                "source",
                *[
                    m + "_" + b
                    for m in METHODS
                    for b in (
                        "recovered",
                        "false",
                        "iou",
                        "matchedM2",
                        "missingM2",
                        "excessM2",
                        "neighbour",
                    )
                ],
            ]
        )
        for g in GROUPS:
            items.extend(cards(g, old, out))
            print(g, len(items))
    priority = [
        "8522EC23",
        "F3CF1490",
        "2FDA47EF",
        "70413BC6",
        "7A8476FA",
        "B8AE2AC5",
        "A0BC541C",
        "6C6C5E2A",
        "7266A1B7",
        "63CB70A1",
        "98B93E60",
        "BF771F53-C",
        "227",
        "238",
    ]
    items.sort(
        key=lambda v: (
            priority.index(v["id"])
            if v["id"] in priority
            else len(priority)
            + (0 if v["error"] else 1 if v.get("added") else 2 if v["focus"] else 3)
            if v["tag"] != "local"
            else 200
        )
    )
    assert len({v["id"] for v in items}) == len(items)
    assert all((DEST / v["path"]).exists() for v in items)
    (DEST / "review.js").write_text(
        "const cases = " + json.dumps(items, separators=(",", ":"), allow_nan=False) + ";\n"
    )
    with (DEST / "review.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "case",
                "set",
                "trial",
                "original53",
                "decision",
                "before_pct",
                "automatic_pct",
                "including_drafts_pct",
                "new_false_addition",
            ]
        )
        for r in items:
            out.writerow(
                [
                    r["id"],
                    r["tag"],
                    r["kind"],
                    r["focus"],
                    r["action"],
                    *[round(100 * r["scores"][m]["iou"], 4) for m in ("before", "safe", "after")],
                    r.get("error", False),
                ]
            )


if __name__ == "__main__":
    run()
