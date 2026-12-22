"""Locate a source-supported challenger for each historic regression after freezing the blind predictions."""

import json
from collections import defaultdict
from functools import lru_cache

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.warp import transform
from rasterio.windows import Window
from shapely.geometry import Point

from . import valley_endpoints
from . import valley_review_model as model
from .evaluate_valley_review import OUT, signature
from .experiments.roof_benchmark.fold_coverage import coverage
from .experiments.roof_benchmark.reviews import line_match_pairs
from .scene_training import atomic_json
from .training import train_fold_retrace as nz
from .training.train_valley_endpoints import labeled_roofs
from .training.train_valley_review import archive
from .training.valley_endpoint_cases import batches, bern_sets
from .training.valley_review_confirmation import WORK, checksum


@lru_cache(maxsize=4)
def kiwi_native(area):
    src = nz.IMAGERY / "windows" / (area + ".png")
    meta = json.loads(src.with_suffix(".json").read_bytes())
    if checksum(src) != meta["sha256"]:
        raise ValueError("Native aerial differs from the frozen reference image")
    with Image.open(src) as im:
        return im.convert("RGB")


def source_chip(im, roof, key, region):
    pad = 4
    low = np.floor(roof.bounds[:2]).astype(int) - pad
    high = np.ceil(roof.bounds[2:]).astype(int) + pad
    size = int((high - low).max())
    low = (low + high - size) // 2
    if region == "bern":
        folder, spec = bern_sets()[key]
        with rasterio.open(folder / (key + ".tif")) as ds:
            factor = ds.width / im.width
            origin = np.floor(low * factor).astype(int)
            side = int(np.ceil(size * factor))
            rgb = ds.read((1, 2, 3), window=Window(*origin, side, side), boundless=True)
            chip = Image.fromarray(np.moveaxis(rgb, 0, 2))
        digest = spec["sha256"]
    else:
        native = kiwi_native(key)
        factor = native.width / im.width
        origin = np.floor(low * factor).astype(int)
        side = int(np.ceil(size * factor))
        chip = native.crop((*origin, *(origin + side)))
        digest = json.loads((nz.IMAGERY / "windows" / (key + ".json")).read_bytes())["sha256"]

    def convert(p):
        return ((np.asarray(p) + 0.5) * factor - origin) / side

    return chip, convert, digest, factor


def draw_card(im, poly, g, key, region, ref, alternative, r):
    tile = 208
    chip, coords, digest, factor = source_chip(im, poly, key, region)
    image = Image.new("RGB", (tile * 4 + 28, tile + 63), "#142627")
    d = ImageDraw.Draw(image)
    f = ImageFont.load_default(size=15)
    label = r["building"] if region != "bern" else r["building"][-12:]
    decision = "found by the model" if r["after"] else "needs review"
    d.text((7, 4), f"{label}  ·  valley {r['mark']}  ·  {decision}", fill="#f1f3eb", font=f)
    panes = (
        ("Reference", [ref], "#b0f9cd"),
        ("Before · two checks", [x["points"] for x in r["beforeChecks"]], "#ffb26b"),
        ("After · two checks", [x["points"] for x in r["afterChecks"]], "#70edee"),
        ("Candidate for review", [alternative["points"]] if alternative else [], "#dcbafa"),
    )
    for i, (title, lines, color) in enumerate(panes):
        x = 6 + (tile + 5) * i
        d.text((x, 28), title, font=f, fill=color)
        pane = chip.resize((tile * 2, tile * 2), Image.Resampling.LANCZOS)
        pen = ImageDraw.Draw(pane)
        for pts in lines:
            a, b = coords(pts) * tile * 2
            pen.line((tuple(a), tuple(b)), fill="#172b2c", width=7)
            pen.line((tuple(a), tuple(b)), fill=color, width=4)
            for px, py in (a, b):
                pen.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)
        image.paste(pane.resize((tile, tile), Image.Resampling.LANCZOS), (x, 49))
    path = WORK / ("native-" + r["building"] + f"-{r['mark']}.png")
    image.save(path)
    return dict(nativeSha256=digest, nativeMetresPerPixel=round(g / factor, 5))


def geographic_line(points, key, region, gsd):
    # Map registered aerial pixels back to the ortho image, including its pixel-centre offset.
    if region == "bern":
        east, north = (int(n) * 1000 for n in key.split("-"))
        north += 1000
        crs = "EPSG:2056"
    else:
        meta = json.loads((nz.IMAGERY / "windows" / (key + ".json")).read_bytes())
        east, _, _, north, _, _ = meta["transform"]
        crs = "EPSG:2193"
    x, y = (np.asarray(points) + 0.5).T * gsd
    lon, lat = transform(crs, "EPSG:4326", east + x, north - y)
    return [[round(a, 8), round(b, 8)] for a, b in zip(lon, lat, strict=True)]


def inspect(job, targets):
    key, region = job
    saved = archive(*job)
    weights = model.checkpoint()[0]
    result = []
    for ident, im, roof, g, refs, world, _ in labeled_roofs(job):
        if ident not in targets:
            continue
        z = saved[ident]
        tr = z["trace"]
        curr = z["shortlist"]
        ballot = model.compile_roof(curr, z["previousSurvey"], tr, im, roof, g, tr["lines"])
        if ballot is None:
            rows = curr
            opts = [tuple(range(len(rows)))]
            inc = opts[0]
            weight = np.zeros(len(rows))
        else:
            rows, opts, inc, x = ballot
            signals = model.votes(x, weights)
            weight = model.row_values(signals, weights["policy"])
        margin = float(weights["policy"][-1])
        oldset = set(inc)
        ordered = [inc] + [p for p in opts if set(p) != oldset]
        ordered.sort(key=lambda p: -(sum(weight[list(p)]) - margin * len(set(p) - oldset)))
        fitted = valley_endpoints.refine(tr, im, roof, g)
        allrows = valley_endpoints.fit_review_checks(rows, fitted, im, roof, g)
        automatic = [r for r in tr["lines"] if r.get("kind") == "valley"]
        metric = world([r["points"] for r in automatic + allrows]).tolist()
        typed = metric[: len(automatic)]
        choices = metric[len(typed) :]
        rank = []
        for opt in ordered:
            lines = [*automatic, *[allrows[i] for i in opt]]
            coords = typed + [choices[i] for i in opt]
            rank.append({i + 1: lines[j] for i, j in line_match_pairs(refs, coords)})
        for r in targets[ident]:
            idx = r["mark"]
            matched = next(
                ((pos + 1, lookup[idx]) for pos, lookup in enumerate(rank) if idx in lookup), None
            )
            position, alt = matched or (None, None)
            if bool(idx in rank[0]) != bool(r["after"]):
                raise ValueError("Blind replay differs from the published branch assignment")
            alt = alt.copy() if alt else None
            status = (
                "in first two"
                if position == 1
                else "available in a lower-ranked pair"
                if alt
                else "no eligible pair matches this branch"
            )
            # The candidate is selected with the survey visible. Keep it separate from the blind score.
            pending = alt is None and [
                dict(id=a["id"], points=a["points"])
                for a in allrows
                if line_match_pairs([refs[idx - 1]], world([a["points"]]).tolist())
            ]
            native = draw_card(im, roof, g, key, region, r["sourcePixels"], alt, r)
            result.append(
                dict(
                    building=ident,
                    area=key,
                    mark=idx,
                    status=status,
                    bestMatchingPairRank=position,
                    eligiblePairs=len(opts),
                    incumbent=r["after"],
                    candidateForReview=alt,
                    suggestedCoveredM=round(
                        coverage([refs[idx - 1]], world([alt["points"]]).tolist() if alt else [])[
                            "human"
                        ]["matchedM"],
                        4,
                    ),
                    geographicCoordinates=geographic_line(alt["points"], key, region, g)
                    if alt
                    else None,
                    matchingButConflicting=pending or [],
                    eaveGapsM=(
                        [round(Point(pt).distance(roof.boundary) * g, 3) for pt in alt["points"]]
                        if alt
                        else None
                    ),
                    **native,
                )
            )
    return result


def run():
    from concurrent.futures import ProcessPoolExecutor

    info = json.loads((OUT / "target-branches.json").read_bytes())
    targets = [r for r in info["bern"] if r["earlier"] and not r["before"]] + info["christchurch"]
    byarea = defaultdict(lambda: defaultdict(list))
    for r in targets:
        byarea[r["area"]][r["building"]].append(r)
    jobs = [
        j
        for j in batches("heldout")
        if j[0] in byarea and j[1] in ("bern", "original", "additional")
    ]
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(inspect, jobs, [dict(byarea[j[0]]) for j in jobs]))
    results = sorted(
        [r for rows in parts for r in rows], key=lambda r: (r["area"], r["building"], r["mark"])
    )
    if len(results) != len(targets):
        raise ValueError("Incomplete branch diagnosis")
    atomic_json(
        OUT / "review-candidates.json",
        dict(
            signature=signature(),
            assistance="Reference-visible candidate selection for inspection only",
            records=results,
        ),
    )
    atomic_json(
        OUT / "review-candidates.geojson",
        dict(
            type="FeatureCollection",
            features=[
                dict(
                    type="Feature",
                    id=r["building"] + "-" + str(r["mark"]),
                    geometry=dict(type="LineString", coordinates=r["geographicCoordinates"]),
                    properties=dict(
                        building=r["building"],
                        mark=r["mark"],
                        area=r["area"],
                        sourceSha256=r["nativeSha256"],
                        status=r["status"],
                        referenceAssisted=True,
                        eligiblePairRank=r["bestMatchingPairRank"],
                        coveredMetres=r["suggestedCoveredM"],
                    ),
                )
                for r in results
                if r["geographicCoordinates"]
            ],
        ),
    )
    for name, group in (
        ("christchurch-native", [r for r in results if r["building"].isdigit()]),
        ("bern-native", [r for r in results if not r["building"].isdigit()]),
    ):
        cards = []
        for r in group:
            with Image.open(WORK / ("native-" + r["building"] + f"-{r['mark']}.png")) as pic:
                cards.append(pic.copy())
        cols = 1 if len(cards) <= 3 else 2
        sheet = Image.new(
            "RGB",
            (cols * cards[0].width, ((len(cards) + cols - 1) // cols) * cards[0].height),
            "#142627",
        )
        for i, card in enumerate(cards):
            sheet.paste(card, ((i % cols) * card.width, (i // cols) * card.height))
        sheet.save(OUT / (name + ".jpg"), quality=91)
    print(
        [
            (r["building"][-12:], r["mark"], r["bestMatchingPairRank"], r["eligiblePairs"])
            for r in results
        ],
        flush=True,
    )


if __name__ == "__main__":
    run()
