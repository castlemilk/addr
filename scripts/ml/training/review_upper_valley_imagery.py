"""Compare the two frozen 24 Cambridge drawings on the original pixels of archived aerials."""

import base64
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .. import imagery_sources as imagery
from .report_cambridge_wings import font
from .valley_span_metrics import measure

OUT = Path("docs/mooroolbark-residential/upper-valley-returns")
WORK = Path(".run/upper-valley-returns")
ROOF = (68, 145, 221, 349)
DETAIL = (111, 179, 153, 213)
# Measure the two rims on an unmarked patch, before loading either prediction.
OPTICAL_WINDOW = (85, 145, 200, 275)
TRANSECT_X = 133
TRANSECT_Y = (188, 204)
COLOURS = {"hip": "#6eebf7", "valley": "#f4a1ea", "ridge": "#81e8ae"}
SLUG = "24-cambridge-photo-review"


def read(path):
    return json.loads(path.read_text())


def verified_rgb(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"The source photograph has changed: {path}")
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


@dataclass
class Photograph:
    name: str
    pixels: np.ndarray
    mpp: float
    scale: np.ndarray
    offset: np.ndarray
    provenance: dict

    def render(self, box, size, pixels=None):
        # Map output pixel centres directly into the native photograph, with one interpolation.
        x0, y0, x1, y1 = box
        w, h = size
        x = self.offset[0] + self.scale[0] * (x0 - 0.5 + (np.arange(w) + 0.5) * (x1 - x0) / w)
        y = self.offset[1] + self.scale[1] * (y0 - 0.5 + (np.arange(h) + 0.5) * (y1 - y0) / h)
        if (
            x.min() < 1
            or x.max() > self.pixels.shape[1] - 2
            or y.min() < 1
            or y.max() > self.pixels.shape[0] - 2
        ):
            raise ValueError(f"Crop would use pixels beyond the photograph: {self.name}")
        xx, yy = np.meshgrid(x.astype(np.float32), y.astype(np.float32))
        return cv2.remap(self.pixels if pixels is None else pixels, xx, yy, cv2.INTER_CUBIC)

    def native_bounds(self, box):
        return np.reshape(box, (2, 2)) * self.scale + self.offset

    def rim_angles(self):
        # Run the detector on native, unenhanced pixels. Select long NE–SW edges crossing
        # a fixed cross-section of the photographed strip, independently of the drawings.
        bounds = self.native_bounds(OPTICAL_WINDOW)
        left, top = np.floor(bounds[0]).astype(int) - 2
        right, bottom = np.ceil(bounds[1]).astype(int) + 2
        gray = imagery.to_gray(self.pixels[top:bottom, left:right]).astype(np.uint8)
        detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
        rims = []
        if detected is None:
            return rims
        for segment in detected.reshape(-1, 2, 2):
            a, b = sorted((segment + [left, top] - self.offset) / self.scale, key=lambda p: p[0])
            if a[0] > TRANSECT_X or b[0] <= TRANSECT_X or b[0] - a[0] < 6:
                continue
            slope = (b[1] - a[1]) / (b[0] - a[0])
            y = a[1] + (TRANSECT_X - a[0]) * slope
            ang = float(np.degrees(np.arctan(-slope)))
            if TRANSECT_Y[0] < y < TRANSECT_Y[1] and 10 < ang < 75:
                rims.append(
                    {
                        "angleDeg": round(ang, 2),
                        "crossingY": round(float(y), 3),
                        "scenePoints": np.around([a, b], 4).tolist(),
                    }
                )
        return sorted(rims, key=lambda r: r["crossingY"])


def zoom_transform(scene, zoom):
    mapping = imagery.frame_mapping(scene)
    world = imagery.TILE_PX * 2**zoom
    scale = np.array([mapping["sx"], mapping["sy"]]) * world
    offset = np.array([mapping["wx0"], mapping["wy0"]]) * world + 0.5 * scale - 0.5
    return scale, offset


def archive_photo(scene, provider, zoom):
    scale, global_offset = zoom_transform(scene, zoom)
    bounds = np.reshape(ROOF, (2, 2)) * scale + global_offset
    start = np.floor(bounds[0]).astype(int) - 4
    stop = np.ceil(bounds[1]).astype(int) + 4
    cache = imagery.TileCache(provider, offline=True)
    pixels, valid, tiles = imagery.mosaic(cache, zoom, *start, *stop)
    if not valid.all():
        raise ValueError(f"Incomplete cached {provider} aerial")
    return Photograph(
        {"google": "Archived Google aerial", "esri": "Esri World Imagery"}[provider],
        pixels,
        imagery.zoom_mpp(scene["centroid"]["lat"], zoom),
        scale,
        global_offset - start,
        {"provider": provider, "zoom": zoom, "tiles": tiles},
    )


def images(scene, case):
    digest = case["sourceSha256"]
    saved = Photograph(
        "Saved scene aerial",
        verified_rgb(Path("data/scenes") / case["scene"] / (digest + ".png"), digest),
        case["metresPerSourcePixel"][0],
        np.ones(2),
        np.zeros(2),
        {"sha256": digest},
    )
    with Path("docs/mooroolbark-residential/vicmap-local-lines/corpus.jsonl").open() as rows:
        native = next(r for r in map(json.loads, rows) if r["id"] == case["object"])
    if native["chipSha256"] != case["vicmapSha256"]:
        raise ValueError("Vicmap crop differs from the evaluated capture")
    chip = verified_rgb(
        Path(".run/mooroolbark-vicmap-local/chips") / (case["object"] + ".png"),
        native["chipSha256"],
    )
    scale, offset = zoom_transform(scene, 20)
    vicmap = Photograph(
        "Vicmap Imagery",
        chip,
        native["g"],
        scale,
        offset - native["bounds"][:2],
        {"sha256": native["chipSha256"], "bounds": native["bounds"], "tiles": native["tiles"]},
    )
    return {
        "google": archive_photo(scene, "google", 21),
        "saved": saved,
        "vicmap": vicmap,
        "esri": archive_photo(scene, "esri", 20),
    }


def registration(photo, saved):
    size = (ROOF[2] - ROOF[0], ROOF[3] - ROOF[1])
    k = max(1, round(saved.mpp / photo.mpp))
    check, field = imagery.check_registration(
        saved.render(ROOF, size),
        photo.render(ROOF, np.multiply(size, k)),
        k,
        saved.mpp,
        window_px=40,
        stride_px=20,
    )
    reg = check["local"]
    cut = (
        slice(DETAIL[1] - ROOF[1], DETAIL[3] - ROOF[1]),
        slice(DETAIL[0] - ROOF[0], DETAIL[2] - ROOF[0]),
    )
    # Permit overlay on nominal coordinates only where both registration uncertainty and
    # the observed displacement are smaller than one original scene pixel across this crop.
    covered = bool(field and field["valid"][cut].all())
    shift = (
        float(np.nanmax(np.hypot(field["dx"][cut], field["dy"][cut]))) * saved.mpp
        if covered
        else None
    )
    overlay = bool(
        reg["accepted"] and covered and shift < saved.mpp and reg["holdout_residual_m"] < saved.mpp
    )
    return {
        "overlay": overlay,
        "acceptedWindows": reg["windows_accepted"],
        "totalWindows": reg["windows_total"],
        "heldOutResidualM": reg["holdout_residual_m"],
        "wholeDetailCovered": covered,
        "maxDetailDisplacementM": None if shift is None else round(shift, 4),
    }


def drawings(case):
    previous = Path(".run/wing-crest-refit/24-live.json")
    current = Path(".run/straight-return-handles/24-live.json")
    payload = {}
    for name, path, arm in [
        ("earlier", previous, "before"),
        ("revised", WORK / "24-live.json", "after"),
        ("corrected", current, None),
    ]:
        item = read(path)
        if item["sourceSha256"] != case["sourceSha256"]:
            raise ValueError(f"Drawing was evaluated against a different photo: {path}")
        lines = item["modelRetrace"]["lines"]
        disputed = next(line for line in lines if line["id"] == "pitch-11-13")
        if arm and (
            disputed["points"] != case[arm]["points"] or disputed["kind"] != case[arm]["kind"]
        ):
            raise ValueError(f"Archived drawing disagrees with the frozen evaluation: {path}")
        if name == "corrected":
            batch = read(
                Path("docs/mooroolbark-residential/straight-return-handles/comparison.json")
            )
            row = next(r for r in batch["changedRoofs"] if r["id"] == case["object"])
            change = next(q for q in row["changes"]["current"] if q["line"] == disputed["id"])
            if disputed["points"] != change["after"] or disputed["kind"] != "valley":
                raise ValueError("Live drawing disagrees with the scored line")
        payload[name] = [
            {"kind": q["kind"], "points": q["points"], "target": q["id"] == disputed["id"]}
            for q in lines
        ]
    payload["human"] = [
        {"kind": "valley", "target": True, "points": case["humanValley"]},
        {"kind": "hip", "target": False, "points": case["humanHip"]},
    ]
    return payload


def as_image(array):
    return Image.fromarray(array)


def embedded_png(image):
    data = io.BytesIO()
    image.save(data, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def overlay(image, lines):
    # Supersample the thin strokes on a transparent layer, never rasterise into the source.
    scale = 3
    w, h = image.size
    layer = Image.new("RGBA", (w * scale, h * scale))
    pen = ImageDraw.Draw(layer)
    for line in sorted(lines, key=lambda q: q["target"]):
        pts = np.asarray(line["points"]) + 0.5 - DETAIL[:2]
        pts *= np.array([w, h]) * scale / np.subtract(DETAIL[2:], DETAIL[:2])
        xy = [tuple(p) for p in pts]
        colour = COLOURS[line["kind"]]
        pen.line(
            xy, fill=colour + ("ff" if line["target"] else "bb"), width=6 if line["target"] else 3
        )
        if line["target"]:
            for x, y in pts:
                pen.ellipse((x - 7, y - 7, x + 7, y + 7), outline=colour, width=3)
    image = image.convert("RGBA")
    image.alpha_composite(layer.resize(image.size, Image.Resampling.LANCZOS))
    return image.convert("RGB")


def sheet(views, lines):
    w, h = 336, 272
    gap = 16
    canvas = Image.new("RGB", (3 * w + 4 * gap, 2 * h + 170), "#f6f5ef")
    pen = ImageDraw.Draw(canvas)
    pen.text((gap, 11), "24 Cambridge Road", font=font(27), fill="#1b3636")
    pen.text(
        (gap, 46),
        "Upper roof return. The top row uses the same enhanced aerial at the same scale.",
        font=font(17),
        fill="#405851",
    )
    high = views["google"]["detail"]
    panels = [
        ("Enhanced aerial", high),
        ("Previous pink line", overlay(high, lines["revised"])),
        ("Corrected pink line", overlay(high, lines["corrected"])),
        ("Earlier drawing", overlay(high, lines["earlier"])),
        ("Vicmap Imagery", views["vicmap"]["raw"]),
        ("Esri World Imagery", views["esri"]["raw"]),
    ]
    for i, (label, image) in enumerate(panels):
        x = gap + (i % 3) * (w + gap)
        y = 79 + (i // 3) * (h + 39)
        pen.text((x, y), label, font=font(17), fill="#193431")
        canvas.paste(image, (x, y + 24))
    pen.text(
        (gap, canvas.height - 24),
        "Cyan shows hips, pink shows valleys and green shows ridges. The circles mark the two ends of the disputed line.",
        font=font(15),
        fill="#405851",
    )
    canvas.save(OUT / (SLUG + ".png"), optimize=True)


def main():
    case = read(OUT / "24-cambridge.json")
    scene = read(Path("data/scenes") / case["scene"] / "latest.json")
    if scene["image_sha256"] != case["sourceSha256"]:
        raise ValueError("The current scene no longer has the evaluated photograph")
    photos = images(scene, case)
    views, web, sources = {}, {}, {}
    w, h = np.subtract(DETAIL[2:], DETAIL[:2])
    for key, photo in photos.items():
        reg = {"overlay": True} if key == "saved" else registration(photo, photos["saved"])
        # Native lightness-only local contrast, blended with the unfiltered photo.
        detail = cv2.addWeighted(
            photo.pixels,
            0.35,
            imagery.enhance_metric(photo.pixels, photo.mpp, tile_m=3.2, clip=2.0),
            0.65,
            0,
        )
        native_size = np.rint([w, h] * photo.scale).astype(int)
        raw_crop = photo.render(DETAIL, native_size)
        enhanced_crop = photo.render(DETAIL, native_size, detail)

        def contrast(crop):
            lo, hi = np.percentile(imagery.to_gray(crop), [10, 90])
            return round(float(hi - lo), 1)

        sources[key] = {
            "name": photo.name,
            "nativeMPerPixel": round(photo.mpp, 6),
            "detailSamples": native_size.tolist(),
            "registration": reg,
            "provenance": photo.provenance,
            "lumaP90MinusP10": {"raw": contrast(raw_crop), "enhanced": contrast(enhanced_crop)},
        }
        views[key] = {
            "raw": as_image(photo.render(DETAIL, (w * 8, h * 8))),
            "detail": as_image(photo.render(DETAIL, (w * 8, h * 8), detail)),
        }
        web[key] = {
            "raw": embedded_png(views[key]["raw"]),
            "detail": embedded_png(views[key]["detail"]),
            "overlay": reg["overlay"],
            "name": photo.name,
            "cm": round(photo.mpp * 100, 1),
        }
    if not sources["google"]["registration"]["overlay"]:
        raise ValueError("The dense aerial could not support the drawing comparison")
    rims = {key: photos[key].rim_angles() for key in ("saved", "google")}
    lines = drawings(case)
    fits = {}
    g = case["metresPerSourcePixel"][0]
    truth = np.array(case["humanValley"]) * g
    for name in ("earlier", "revised", "corrected"):
        target = next(q for q in lines[name] if q["target"])
        predicted = np.array(target["points"]) * g
        a, b = predicted[0] - predicted[1]
        errors = min(
            (np.linalg.norm(ordered - truth, axis=1) for ordered in (predicted, predicted[::-1])),
            key=max,
        )
        marked = measure([truth], [predicted] if target["kind"] == "valley" else [])
        fits[name] = {
            "angleDeg": round(float(np.degrees(np.arctan2(-b, a)) % 180), 2),
            "pointsScenePx": target["points"],
            "drawingLengthM": float(np.linalg.norm(predicted[1] - predicted[0])),
            "worstHumanEndpointErrorM": max(errors),
            "humanValleyCoveredM": marked["coveredM"],
            "humanValleyMatches": len(marked["matches"]),
        }
    metrics = {
        "scene": case["scene"],
        "object": case["object"],
        "detailBoxScenePixels": DETAIL,
        "sources": sources,
        "unmarkedRims": rims,
        "drawings": fits,
        "handleMovementsM": (
            g
            * np.linalg.norm(
                np.subtract(fits["corrected"]["pointsScenePx"], fits["revised"]["pointsScenePx"]),
                axis=1,
            )
        ).tolist(),
        "humanAngleDeg": round(
            float(np.degrees(np.arctan2(-np.diff(truth[:, 1])[0], np.diff(truth[:, 0])[0])) % 180),
            2,
        ),
        "humanValleyM": case["after"]["valley"]["markedM"],
        "humanHipM": case["hipLengthM"],
        "enhancedImageryUse": "review only",
    }
    (OUT / (SLUG + ".json")).write_text(json.dumps(metrics, indent=2) + "\n")
    sheet(views, lines)
    whole = as_image(photos["google"].render(ROOF, (306, 408)))
    ImageDraw.Draw(whole).rectangle(
        [tuple(p) for p in (np.reshape(DETAIL, (2, 2)) - ROOF[:2]) * 2], outline="#ffcd61", width=3
    )
    data = dict(
        photos=web,
        lines=lines,
        crop=DETAIL,
        overview=embedded_png(whole),
        metrics=fits,
        photoRims=[r["angleDeg"] for r in rims["google"]],
        colours=COLOURS,
    )
    template = Path(__file__).with_name("upper_valley_photo_review.html").read_text()
    (OUT / (SLUG + ".html")).write_text(
        template.replace("{{DATA}}", json.dumps(data, separators=(",", ":")))
    )
    print(json.dumps(fits, indent=2))


if __name__ == "__main__":
    main()
