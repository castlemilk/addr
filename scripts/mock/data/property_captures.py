"""One aerial photo for each made-up street, with the objects a scan would have found in it.

The photos are drawn here. They stand for every capture the property screens read: roofs, crowns, panels, pools and paving.
"""

import hashlib
import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from scripts.ml.scene_recapture import content_signature
from scripts.ml.tiles import WORLD_SPAN_M, lonlat_to_tile_xy, tile_xy_to_lonlat

from .property import CREDIT, HOMES, PLAN, ROOT, at, dice, metres, save, stamp

STEP = 0.15
ROOFS = ("#8a4b3c", "#74777d", "#a5653f", "#5c6470", "#9a948b", "#6f4a42")
GROUND = {
    "road": "#6d7075",
    "driveway": "#b3aea4",
    "footpath": "#c3c0b8",
    "pool": "#2f9fc4",
    "tree": "#3f6b3a",
    "solar_panel": "#1f2d4a",
    "car": "#c9ccd1",
    "vegetation": "#7d9a5b",
}


UNSEEN_TREES = next(
    h["index"] for h in HOMES if h["index"] > 110 and len(h["trees"]) == 5
)  # The scan missed every tree on this lot.


class Frame:
    """A north-up photo. Positions go through the same map projection as addr's own captures."""

    def __init__(self, scene, title, x, y, width, height):
        self.scene, self.title = scene, title
        self.lon, self.lat = at(x, y)
        self.w, self.h = round(width / STEP), round(height / STEP)
        self.origin = lonlat_to_tile_xy(self.lon, self.lat, 0)
        self.scale = WORLD_SPAN_M * math.cos(math.radians(self.lat))
        self.matrix = [[STEP, 0.0], [0.0, -STEP], [-self.w * STEP / 2, self.h * STEP / 2]]
        self.objects, self.unseen = [], []

    def local(self, x, y):
        u, v = lonlat_to_tile_xy(*at(x, y), 0)
        return (u - self.origin[0]) * self.scale, -(v - self.origin[1]) * self.scale

    def pixel(self, x, y):
        a, b = self.local(x, y)
        return [round((a - self.matrix[2][0]) / STEP, 2), round((self.matrix[2][1] - b) / STEP, 2)]

    def bounds(self):
        def corner(px, py):
            x, y = px * STEP + self.matrix[2][0], self.matrix[2][1] - py * STEP
            return tile_xy_to_lonlat(
                self.origin[0] + x / self.scale, self.origin[1] - y / self.scale, 0
            )

        west, north = corner(0, 0)
        east, south = corner(self.w, self.h)
        return [west, south, east, north]

    def add(
        self,
        name,
        kind,
        points,
        *,
        size=None,
        color=None,
        height=0.0,
        score=0.86,
        base=0.0,
        source="class-prior",
        **more,
    ):
        pixels = [self.pixel(*p) for p in points]
        inside = [2 < x < self.w - 2 and 2 < y < self.h - 2 for x, y in pixels]
        if not any(inside):
            return None
        if not all(inside):
            # The photo's edge cuts it, as it would in a real capture.
            pixels = clip(pixels, self.w, self.h)
            more["clipped_by_frame"] = [0, 0, self.w, self.h]
            if len(pixels) < 3:
                return None
        local = [((x * STEP), (y * STEP)) for x, y in pixels]
        area = (
            abs(
                sum(
                    a[0] * b[1] - b[0] * a[1]
                    for a, b in zip(local, [*local[1:], local[0]], strict=True)
                )
            )
            / 2
        )
        xs, ys = [p[0] for p in local], [p[1] for p in local]
        width, length = size or (max(xs) - min(xs), max(ys) - min(ys))
        item = {
            "id": name,
            "kind": kind,
            "label": kind.replace("_", " ").capitalize(),
            "ring": pixels,
            "status": "candidate",
            "geometry_reviewed": False,
            "source": "sam3-text-onnx",
            "score": round(score, 3),
            "prompt": "mock " + kind,
            "model": {
                "height_m": round(height, 2),
                "base_m": base,
                "height_source": source,
                "height_verified": False,
                "width_m": round(width, 2),
                "length_m": round(length, 2),
                "area_m2": round(area, 2),
                "rotation_deg": 0,
                "color": color or GROUND.get(kind, "#999999"),
                "footprint_area_px": round(area / STEP**2),
            },
            **more,
        }
        self.objects.append(item)
        return item


def clip(points, w, h):
    from shapely.geometry import Polygon, box

    shape = Polygon(points).intersection(box(0.5, 0.5, w - 0.5, h - 0.5))
    return (
        [[round(x, 2), round(y, 2)] for x, y in shape.exterior.coords[:-1]]
        if shape.geom_type == "Polygon"
        else []
    )


def circle(x, y, r, n=16, squash=1.0):
    return [
        (x + r * math.cos(2 * math.pi * i / n), y + squash * r * math.sin(2 * math.pi * i / n))
        for i in range(n)
    ]


def rect(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def roof_graph(frame, box, form, eave, pitch):
    """The planes of a simple roof: one, two or four of them, in the photo's metres."""
    x, y, w, h = box
    rise = w / 2 * math.tan(math.radians(pitch))
    corners = [frame.local(*p) for p in rect(x, y, w, h)]
    z = [[*(round(v, 3) for v in p), round(eave, 2)] for p in corners]
    if form in ("flat", "skillion"):
        if form == "skillion":
            for i in (1, 2):
                z[i][2] = round(eave + w * math.tan(math.radians(pitch)) / 2, 2)
        return {
            "schema_version": 1,
            "vertices": z,
            "faces": [[0, 1, 2, 3]],
            "edges": [],
            "roof_type": "flat",
        }
    inset = 0 if form == "gable" else 1.6 if form == "dutch-gable" else w / 2
    top = [
        [*(round(v, 3) for v in frame.local(x + w / 2, yy)), round(eave + rise, 2)]
        for yy in (y + inset, y + h - inset)
    ]
    faces, edges = [[1, 2, 5, 4], [3, 0, 4, 5]], [{"a": 4, "b": 5, "kind": "ridge"}]
    if inset:
        faces += [[0, 1, 4], [2, 3, 5]]
        edges += [{"a": a, "b": b, "kind": "hip"} for a, b in ((0, 4), (1, 4), (2, 5), (3, 5))]
    kind = {"gable": "gabled", "hip": "hipped"}.get(form, "mixed")
    return {
        "schema_version": 1,
        "vertices": [*z, *top],
        "faces": faces,
        "edges": edges,
        "roof_type": kind,
    }


def add_home(frame, home, roll):
    n = str(home["index"])
    house, x0, y0 = home["house"], *home["lotXY"]
    front = home["front"]["side"] == "south"
    if home["pool"]:
        frame.add(
            "pool-" + n, "pool", rect(x0 + 1.5, y0 + (30 if front else 1), 3.6, 5), color="#2f9fc4"
        )
    if house:
        x, y, w, h = (house[k] for k in "xywh")
        edge = (y0 + 0.4, y - y0 - 0.4) if front else (y + h, y0 + 36 - y - h - 0.4)
        frame.add(
            "drive-" + n,
            "driveway",
            rect(x0 + 0.6, edge[0], 2.8, edge[1]),
            surface={"profile": "plane"},
        )
        slip = roll.uniform(-0.25, 0.25, 2)
        box = (x + slip[0], y + slip[1], w, h)
        kind = home["kind"]
        if kind == "unsure":
            box = (x + 4.6, y + 7, w - 1.4, h - 3)  # The scan and the map disagree about this roof.
        form, eave = house["roof"], round(house["height"] * 0.62, 2)
        color = ROOFS[int(roll.integers(len(ROOFS)))]
        home["seen"] = kind != "unsure" and home["index"] % 19 != 7
        if home["seen"] or kind == "unsure":
            graph = (
                None
                if form == "unknown" or kind == "unsure"
                else roof_graph(frame, box, form, eave, house["pitch"])
            )
            frame.add(
                "roof-" + n,
                "building",
                rect(*box),
                color=color,
                height=eave,
                score=0.9 if kind != "unsure" else 0.7,
                roof_type=graph["roof_type"] if graph else "mixed",
                roof_form_uncertain=home["index"] % 3 == 0 or not graph,
                **({"roof_annotation": graph} if graph else {}),
            )
        else:
            frame.unseen.append((rect(*box), color))  # It's in the photo, and the scan missed it.
        if home["solar"] and home["seen"]:
            rows = math.ceil(home["solar"] / 2)
            frame.add(
                "solar-" + n,
                "solar_panel",
                rect(x + w * 0.58, y + 2.2, 3.3, min(h - 4.4, rows * 1.05)),
                height=0.12,
                parent_id="roof-" + n,
            )
        if home["shed"]:
            shed = home["shed"]
            frame.add(
                "shed-" + n,
                "building",
                rect(shed["x"], shed["y"], shed["w"], shed["h"]),
                color="#9b9d9a",
                height=2.3,
                score=0.78,
                roof_type="flat",
                structure_kind="shed",
                roof_form_uncertain=True,
            )
        if home["index"] % 4 == 1:
            frame.add(
                "car-" + n,
                "car",
                rect(x0 + 1.1, edge[0] + 0.8, 1.8, 4.4),
                height=1.5,
                car={"profile": "car"},
            )
    for k, tree in enumerate(home["trees"]):
        if home["index"] == UNSEEN_TREES:
            frame.unseen.append((circle(tree["x"], tree["y"], tree["radius"]), "#3f6b3a"))
            continue
        frame.add(
            f"tree-{n}-{k}",
            "tree",
            circle(tree["x"], tree["y"], tree["radius"], squash=0.93),
            height=tree["height"],
            color="#3f6b3a",
            score=0.7 + 0.02 * k,
            tree={"crown_profile": "rounded", "crown_base_ratio": 0.3},
        )


def draw(frame, later=False):
    """Grass, then paving, then what stands on it. The later flight has browner grass, longer shadows and a few changes."""
    roll = dice(frame.scene + str(later))
    base = np.array([148, 146, 104] if later else [124, 143, 102], dtype=float)
    noise = (
        roll.normal(0, 5, (frame.h // 4 + 1, frame.w // 4 + 1))
        .repeat(4, 0)
        .repeat(4, 1)[: frame.h, : frame.w]
    )
    grain = roll.normal(0, 3, (frame.h, frame.w))
    image = Image.fromarray((base + (noise + grain)[..., None]).clip(0, 255).astype("uint8"))
    pen = ImageDraw.Draw(image)
    for points, color in frame.unseen:
        pen.polygon([tuple(frame.pixel(*p)) for p in points], fill=color)
    order = {
        "road": 0,
        "footpath": 1,
        "driveway": 1,
        "vegetation": 1,
        "pool": 2,
        "car": 3,
        "building": 4,
        "solar_panel": 5,
        "tree": 6,
    }
    for item in sorted(frame.objects, key=lambda o: order.get(o["kind"], 3)):
        points, color, kind = [tuple(p) for p in item["ring"]], item["model"]["color"], item["kind"]
        number = (
            int(item["id"].split("-")[1])
            if "-" in item["id"] and item["id"].split("-")[1].isdigit()
            else 0
        )
        if later and kind == "tree" and number % 9 == 2:
            continue
        if later and kind == "building" and number % 11 == 4:
            color = "#d3cfc4"
        if later and kind == "driveway" and number % 9 == 4:
            color = "#504e4b"
        lift = {"building": 9, "tree": 7}.get(kind, 0)
        if lift:
            pen.polygon(
                [
                    (x + lift * (0.4 if later else 1), y + lift * (1.4 if later else 0.7))
                    for x, y in points
                ],
                fill="#46503c",
            )
        pen.polygon(points, fill=color)
        graph = item.get("roof_annotation")
        if graph:
            rgb = Image.new("RGB", (1, 1), color).getpixel((0, 0))
            for i, face in enumerate(graph["faces"]):
                shade = (1.0, 0.82, 0.92, 0.88)[i % 4]
                spots = [
                    (
                        (graph["vertices"][k][0] - frame.matrix[2][0]) / STEP,
                        (frame.matrix[2][1] - graph["vertices"][k][1]) / STEP,
                    )
                    for k in face
                ]
                pen.polygon(spots, fill=tuple(int(v * shade) for v in rgb))
        if kind == "tree":
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            cx, cy, r = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (max(xs) - min(xs)) / 2
            for _ in range(int(r / 2)):
                a, d = roll.uniform(0, 6.28), roll.uniform(0, r * 0.75)
                q = r * 0.22
                pen.ellipse(
                    [
                        cx + d * math.cos(a) - q,
                        cy + d * math.sin(a) - q,
                        cx + d * math.cos(a) + q,
                        cy + d * math.sin(a) + q,
                    ],
                    fill=("#4f7f46", "#35603a", "#5b8a50")[int(roll.integers(3))],
                )
        if kind == "solar_panel":
            for x in range(int(points[0][0]), int(points[1][0]), 7):
                pen.line([(x, points[2][1]), (x, points[0][1])], fill="#51618a")
    image = image.filter(ImageFilter.GaussianBlur(0.6))
    pen = ImageDraw.Draw(image)
    for x in range(120, frame.w, 420):
        pen.text((x, frame.h // 2 - 6), "MOCK PHOTO", fill="#ffffff")
    return image


def png(image):
    with io.BytesIO() as file:
        image.save(file, format="PNG", compress_level=6)
        return file.getvalue()


def write(frame, image):
    raw = png(image)
    sha = hashlib.sha256(raw).hexdigest()
    a = frame.matrix
    counts = {
        k: sum(o["kind"] == k for o in frame.objects)
        for k in (
            "building",
            "tree",
            "solar_panel",
            "pool",
            "driveway",
            "road",
            "footpath",
            "car",
            "vegetation",
            "water",
        )
    }
    bounds = frame.bounds()
    scene = {
        "schema_version": 1,
        "id": frame.scene,
        "address_id": None,
        "cohort": None,
        "title": frame.title,
        "region": {
            "provider": "mock",
            "requested_bounds": bounds,
            "bounds": bounds,
            "imagery_zoom": 20,
            "span_m": frame.w * STEP,
            "native_meters_per_pixel": STEP,
            "spatial_group": "mock",
            "split": "train",
        },
        "centroid": {"lon": frame.lon, "lat": frame.lat},
        "image_sha256": sha,
        "image_width": frame.w,
        "image_height": frame.h,
        "pixel_to_meters": a,
        "meters_to_pixel": [[1 / STEP, 0.0], [0.0, -1 / STEP], [-a[2][0] / STEP, a[2][1] / STEP]],
        "captured_at": stamp(40),
        "attribution": CREDIT,
        "objects": frame.objects,
        "groups": [],
        "scans": {
            k: {"status": "complete", "count": n, "prompt": "mock " + k} for k, n in counts.items()
        },
        "height_note": "Made-up heights for the mock environment.",
    }
    scene["model_signature"] = content_signature(scene)
    folder = ROOT / "data/scenes" / frame.scene
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    (folder / (sha + ".png")).write_bytes(raw)
    save(folder / "latest.json", scene)
    save(folder / "models" / (scene["model_signature"] + ".json"), scene)
    return scene


def stack(frame, scene):
    """Two dated photos on one grid, for Compare photos."""
    name = hashlib.sha256(("mock stack " + frame.scene).encode()).hexdigest()[:16]
    folder = ROOT / "data/roof-review-loop/multidate/stacks" / name
    folder.mkdir(parents=True, exist_ok=True)
    captures, assets = [], {}
    for i, (days, later) in enumerate(((1080, False), (45, True))):
        image = draw(frame, later)
        valid = Image.new("L", image.size, 255)
        if later:
            ImageDraw.Draw(valid).rectangle(
                [0, 0, frame.w // 5, frame.h], fill=0
            )  # This flight missed the western end.
        captures.append(
            {
                "status": "accepted",
                "index": i,
                "date": (stamp(days))[:10],
                "acquisition_id": f"mock-{name}-{i}",
                "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "attribution": CREDIT,
                "resolution_m": STEP,
                "accuracy_m": 0.5,
                "registration": {
                    "method": "local-phase-correlation-v1",
                    "accepted": True,
                    "holdout_residual_px": 0.4 + i * 0.3,
                    "windows_accepted": 14,
                    "coverage": 0.9,
                },
            }
        )
        for label, picture in ((f"aligned-{i}.png", image), (f"valid-{i}.png", valid)):
            raw = png(picture)
            (folder / label).write_bytes(raw)
            assets[label] = {"path": label, "sha256": hashlib.sha256(raw).hexdigest()}
    save(
        folder / "report.json",
        {
            "stack_id": name,
            "status": "available",
            "scene_id": frame.scene,
            "source_image_sha256": scene["image_sha256"],
            "image_width": frame.w,
            "image_height": frame.h,
            "method": "local-phase-correlation-v1",
            "captures": captures,
            "assets": assets,
        },
    )


def enrichment(home, scene, n):
    """What the address pipeline would have written. Every allocation status appears."""
    status, confidence, reason, others = (
        "matched",
        "strong",
        "The roof sits on the only lot with this address.",
        [],
    )
    if home["kind"] == "units":
        status, confidence, reason = "shared", "moderate", "Twelve addresses share this lot."
    elif home["kind"] == "unsure":
        status, confidence, reason = "ambiguous", "weak", "Two outlines on this lot disagree."
        others = [
            {
                "address_id": HOMES[home["index"] + 1]["id"],
                "full_address": HOMES[home["index"] + 1]["address"],
            }
        ]
    elif home["kind"] in ("empty", "no-lot") or not home.get("seen"):
        status, confidence, reason = "unmatched", "weak", "No roof could be linked to this address."
    elif n % 17 == 3:
        status, confidence, reason = (
            "suggested",
            "moderate",
            "The nearest roof fits, but its lot line is close.",
        )
    roof = next((o for o in scene["objects"] if o["id"] == "roof-" + str(home["index"])), None)
    linked = roof if status in ("matched", "suggested", "ambiguous") else None

    def review(o):
        return f"/scenes?scene={scene['id']}&object={o['id']}"

    shed = next((o for o in scene["objects"] if o["id"] == "shed-" + str(home["index"])), None)
    return {
        "version": "address-enrichment-v1",
        "note": "agent hints and model estimates, not labels or accuracy",
        "address_id": home["id"],
        "full_address": home["address"],
        "property_pfi": str(home["title"]) if home["lot"] else None,
        "lot": {"plan": "MOCK1", "lot": str(home["index"] + 1)} if home["lot"] else None,
        "allocation": {
            "status": status,
            "method": "mock",
            "confidence": confidence,
            "reason": reason,
            "alternatives": others,
        },
        "primary_roof": linked
        and {
            "scene_id": scene["id"],
            "object_id": linked["id"],
            "area_m2": linked["model"]["area_m2"],
            "roof_type": linked["roof_type"],
            "band": ("high", "medium", "low")[n % 3],
            "review_url": review(linked),
        },
        "structures": [
            {
                "scene_id": scene["id"],
                "object_id": shed["id"],
                "sub_kind": "shed",
                "confidence": "moderate",
                "area_m2": shed["model"]["area_m2"],
                "review_url": review(shed),
            }
        ]
        if shed
        else [],
        "solar": {"count": home["solar"], "area_m2": round(home["solar"] * 1.7, 1)},
        "trees": {"count_on_lot": len(home["trees"]) if home["lot"] else None},
        "pool": {"present": home["pool"] if home["lot"] else None},
        "scene_coverage": {"tree": "full", "pool": "full" if n % 5 else "partial"},
        "roofs_total": (1 if roof else 0) + (1 if shed else 0),
        "computed_at": stamp(4),
    }


def build():
    layout()
    for row, street in enumerate(PLAN["streets"][:8]):
        base = (row - 4) * 92
        # The seventh street's photo stops short, so its last lots are half seen or not seen at all.
        x, width = (-18, 200) if row == 6 else (0, 250)
        frame = Frame(
            f"mock_street_{row}", f"Mock photo · {street.title()}", x, base + 41, width, 112
        )
        for name, y in (("road-south", base - 8.6), ("road-north", base + 83.6)):
            frame.add(name, "road", rect(x - width / 2 + 1, y, width - 2, 5.2))
        frame.add("path-south", "footpath", rect(x - width / 2 + 1, base - 2.2, width - 2, 1.4))
        roll = dice(frame.scene)
        homes = [h for h in HOMES if h["row"] == row]
        done = set()
        for home in homes:
            if home["lotSpot"] in done:
                continue
            done.add(home["lotSpot"])
            add_home(frame, home, roll)
        scene = write(frame, draw(frame))
        if row in (0, 1, 3):
            stack(frame, scene)
        for n, home in enumerate(homes):
            first = next(h for h in homes if h["lotSpot"] == home["lotSpot"])
            home["seen"] = first.get("seen", False)
            if home["index"] % 13 != 9:  # A few addresses were never processed.
                save(
                    f"data/reviews/eyes/address-enrichment/addresses/{home['id']}.json",
                    enrichment(home, scene, n),
                )
    frame = Frame("mock_street_shops", "Mock photo · Specimen Close", 215, 36, 152, 118)
    frame.add("road-0", "road", rect(142, -8.6, 146, 5.2))
    frame.add(
        "roof-900",
        "building",
        rect(150.2, 4.2, 34.7, 19.6),
        color="#a9adb0",
        height=4.2,
        score=0.92,
        roof_type="flat",
    )
    frame.add(
        "roof-901",
        "building",
        rect(191.2, 8.2, 33.7, 15.7),
        color="#7b4b3f",
        height=5.1,
        score=0.91,
        roof_type="flat",
    )
    frame.add(
        "roof-902",
        "building",
        rect(233.1, 11, 11, 15),
        color="#74777d",
        height=3,
        score=0.9,
        roof_type="hipped",
        roof_annotation=roof_graph(frame, (233.1, 11, 11, 15), "hip", 3, 22),
    )
    frame.add(
        "roof-903",
        "building",
        rect(264.2, 8.1, 18.8, 15.8),
        color="#8a4b3c",
        height=3,
        score=0.88,
        roof_type="flat",
    )
    frame.add(
        "roof-904",
        "building",
        rect(212.1, 48.1, 20.8, 17.8),
        color="#9a948b",
        height=4,
        score=0.5,
        roof_type="flat",
    )
    for k in range(9):
        frame.add(
            f"tree-900-{k}",
            "tree",
            circle(155 + 5.5 * k, 52 + 7 * (k % 4), 2.6 + 0.4 * (k % 5)),
            height=6 + k,
            tree={"crown_profile": "spreading", "crown_base_ratio": 0.35},
        )
    write(frame, draw(frame))


def layout():
    """Each home's street and the south-west corner of its lot, from its own pin."""
    for h in HOMES:
        x, y = metres(*h["point"])
        h["lotXY"] = (round(x - 9, 3), round(y - 18, 3))
        h["row"] = PLAN["streets"].index(h["street"])
        h["lotSpot"] = f"{round(x)},{round(y)}"
