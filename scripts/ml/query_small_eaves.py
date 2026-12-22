"""Preview image-derived eave returns and flag bent two-face valleys on a saved building."""

import argparse
import hashlib
import io
import json
import os
import sqlite3
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box

from . import fieldwork_roof_outline as fieldwork
from . import imagery_sources as aerial
from . import pitch_outlet_model, review_drainage_steps, roof_drainage_seams, stepped_roof
from . import scene_roof_network as scenes
from . import small_roof_elbows as elbows
from .roof_skeleton_events import bounded_solver
from .roof_storage import tiles

LIGHT_REVIEW_VERSION = "valley-additional-capture-v1"


def fill_empty_review(primary, other, threshold):
    return (primary is None or primary < threshold) and other is not None and other >= threshold


class LocalArchive:
    """Read the on-disk tile archive with digest verification and no network access."""

    workers = 1

    def __init__(self, directory, fallback):
        self.directory, self.fallback = directory, fallback
        self.records = {}
        self.db = None
        index = directory / "tiles.db"
        if index.is_file():
            self.db = sqlite3.connect(
                index.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False
            )

    def close(self):
        if self.db:
            self.db.close()

    def tile(self, z, x, y):
        row = (
            self.db.execute(
                "SELECT path,sha256 FROM tiles WHERE z=? AND x=? AND y=?", (z, x, y)
            ).fetchone()
            if self.db
            else None
        )
        if not row:
            return self.fallback.tile(z, x, y) if self.fallback else None
        path = self.directory / row[0]
        if not path.is_file():
            return self.fallback.tile(z, x, y) if self.fallback else None
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row[1]:
            raise aerial.CacheIntegrityError("The tile differs from its cached checksum")
        self.records[z, x, y] = dict(sha256=row[1])
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im.convert("RGB"))

    def record(self, z, x, y):
        return self.records.get((z, x, y)) or (
            self.fallback.record(z, x, y) if self.fallback else {"status": "missing"}
        )


def registered_chip(provider, root, scene, image, g, z, k, region, bounds):
    """Read verified local tiles and register independently to the saved scene aerial."""
    directory = tiles(provider)
    fallback = aerial.TileCache("google", root, offline=True) if provider == "google" else None
    cache = LocalArchive(directory, fallback)
    try:
        r = aerial.reproject(scene, cache, z, k=k, box=region)
        if not r["valid"].all():
            return None
        hi = r["image"]
        reg, field = aerial.check_registration(np.asarray(image.crop(region)), hi, k, g)
        local = reg["local"]
        if field is None or not local["accepted"]:
            return None
        if local["median_shift_px"] >= aerial.MIN_APPLY_SHIFT_PX:
            hi = aerial.apply_field(hi, field, k)
        chip = Image.fromarray(hi).crop(
            tuple((v - region[i % 2]) * k for i, v in enumerate(bounds))
        )
        detail = aerial.cross_zoom(
            aerial.to_gray(np.asarray(chip)), aerial.to_gray(np.asarray(image.crop(bounds)))
        )
        if provider == "google" and (
            (detail.get("ncc_down_vs_lo") or 0) < 0.86
            or (detail.get("own_detail_fraction") or 0) < 0.025
        ):
            return None
        if provider != "google" and (
            local["holdout_residual_m"] is None
            or local["holdout_residual_m"] > 0.24
            or (detail.get("ncc_down_vs_lo") or 0) < 0.40
        ):
            return None
        return chip, dict(
            registrationResidualM=local["holdout_residual_m"], detail=detail, tiles=r["tiles"]
        )
    finally:
        cache.close()


def blind(root, scene, image, roof, g, *, stepped=False, optics=None):
    """Use only the machine polygon and registered photographs. Prefer genuine finer detail."""
    width, height = image.size
    left, top, right, bottom = roof.bounds
    x, y = np.floor([(left + right) / 2 - 240, (top + bottom) / 2 - 240]).astype(int)
    x, y = max(0, min(int(x), width - 480)), max(0, min(int(y), height - 480))
    region = (x, y, min(width, x + 480), min(height, y + 480))
    meta = dict(source="original aerial", metresPerPixel=g)
    # The complete roof plus colour context must fit inside the registered overlap.
    pad = int(np.ceil(3.7 / g))
    bounds = (
        int(np.floor(left)) - pad,
        int(np.floor(top)) - pad,
        int(np.ceil(right)) + pad,
        int(np.ceil(bottom)) + pad,
    )
    if (
        scene.get("region")
        and bounds[0] >= x
        and bounds[1] >= y
        and bounds[2] <= region[2]
        and bounds[3] <= region[3]
    ):
        z = 20
        k = aerial.choose_k(scene, z)
        if 2 <= k <= 4:
            try:
                first = registered_chip("google", root, scene, image, g, z, k, region, bounds)
            except (OSError, sqlite3.Error, aerial.CacheIntegrityError):
                first = None
                meta["finerImage"] = "unavailable"
            if first:
                chip, log = first
                bx, by = bounds[:2]
                seed = affine_transform(roof, [k, 0, 0, k, -bx * k, -by * k])
                p, audit = elbows.refine(chip, seed, g / k)
                second = None
                if stepped:
                    try:
                        second = registered_chip(
                            "vicmap", root, scene, image, g, z, k, region, bounds
                        )
                    except (OSError, sqlite3.Error, aerial.CacheIntegrityError):
                        second = None
                    views = [second[0]] if second else []
                    p, check = stepped_roof.refine(
                        chip, p, g / k, views=views, prior_method=audit["method"]
                    )
                    audit = {**audit, **check}
                    if optics is not None:
                        optics.update(
                            image=chip,
                            views=views,
                            origin=(bx, by),
                            factor=k,
                        )
                native = roof if p is seed else affine_transform(p, [1 / k, 0, 0, 1 / k, bx, by])
                return native, {
                    **audit,
                    "source": "paired Google and Vicmap aerials"
                    if second
                    else "aligned finer aerial",
                    "metresPerPixel": g / k,
                    "zoom": z,
                    **log,
                    **({"secondAerial": second[1]} if second else {}),
                }
    shape, audit = elbows.refine(image, roof, g)
    if stepped:
        window = (
            max(0, bounds[0]),
            max(0, bounds[1]),
            min(width, bounds[2]),
            min(height, bounds[3]),
        )
        bx, by = window[:2]
        seed = affine_transform(shape, [1, 0, 0, 1, -bx, -by])
        p, check = stepped_roof.refine(image.crop(window), seed, g, prior_method=audit["method"])
        shape = affine_transform(p, [1, 0, 0, 1, bx, by])
        audit = {**audit, **check}
    return shape, {**audit, **meta}


def rank_path_options(photo, roof, g, graph, views, factor, origin, *, ranked=False):
    from . import eave_valley_paths as paths

    card = json.loads(paths.WEIGHTS.with_suffix(".json").read_bytes())
    raw = paths.WEIGHTS.read_bytes()
    if (
        card["version"] != paths.VERSION
        or hashlib.sha256(raw).hexdigest() != card["weights"]
        or hashlib.sha256(Path(paths.__file__).read_bytes()).hexdigest() != card["engine"]
    ):
        raise ValueError("Missing valley path weights or engine differ from their registration")
    options, x = paths.propose(photo, roof, g, graph, views=views, factor=factor, origin=origin)
    with np.load(io.BytesIO(raw), allow_pickle=False) as weights:
        scores = paths.rank(x, dict(weights))
    before = scores
    if ranked:
        from . import valley_path_ranking as ranking

        heads, card = ranking.registered()
        if options:
            bx, by = origin
            native = affine_transform(roof, [factor, 0, 0, factor, -factor * bx, -factor * by])
            points = (np.asarray([q["points"] for q in options]) - origin) * factor
            features = ranking.context(photo, native, g / factor, points, views=views)
            scores = ranking.combine(ranking.components(x, features, scores, heads), card["blend"])
    return options, scores, before, card


def missing_paths(
    photo,
    roof,
    g,
    graph,
    views,
    factor,
    origin,
    *,
    ranked=False,
    include_pool=False,
    shadow=False,
    guarded=False,
):
    from . import eave_valley_paths as paths

    lighting = None
    shadow = shadow or guarded
    primary, companions = photo, views
    if shadow:
        from . import shadow_valleys

        bx, by = origin
        native = affine_transform(roof, [factor, 0, 0, factor, -bx * factor, -by * factor])
        native_g = g / factor
        swap, lighting = shadow_valleys.alternate_light(photo, views, native, native_g)
        lighting = {
            **lighting,
            "usedAlternate": swap,
            "lowLightShare": shadow_valleys.low_light(photo, native, native_g),
        }
        if swap:
            photo, views = views[0], [photo]
    options, scores, before, card = rank_path_options(
        photo, roof, g, graph, views, factor, origin, ranked=ranked or shadow
    )
    if shadow:
        heads, card = shadow_valleys.registered()
        if options and (not guarded or swap):
            p = (np.asarray([q["points"] for q in options]) - origin) * factor
            existing = (
                np.asarray([q["points"] for q in graph["lines"] if q["kind"] == "valley"]).reshape(
                    -1, 2, 2
                )
                - origin
            ) * factor
            alt, idx, x, shade = shadow_valleys.observation(
                photo, native, native_g, p, views=views, existing=existing
            )
            where, scores = shadow_valleys.select(
                alt, idx, shade, shadow_valleys.evidence(x, heads), scores, card["policy"]
            )
            options = [
                {**old, "points": (alt[j] / factor + origin).tolist()} if j != i else old
                for i, (old, j) in enumerate(zip(options, where, strict=True))
            ]
        if guarded:
            if swap:
                primary_options, primary_scores, primary_before, _ = rank_path_options(
                    primary, roof, g, graph, companions, factor, origin, ranked=True
                )
                if not fill_empty_review(
                    max(primary_scores, default=None),
                    max(scores, default=None),
                    card["reviewThreshold"],
                ):
                    options, scores, before = primary_options, primary_scores, primary_before
                    lighting["usedAlternate"] = False
    limit = 1 if guarded and lighting["usedAlternate"] else 2
    chosen = paths.selected(options, scores, card["reviewThreshold"], g, limit=limit)
    result = dict(
        missingPathModel=LIGHT_REVIEW_VERSION if guarded else card["version"],
        missingValleyPaths=paths.review_lines(options, scores, chosen),
    )
    if lighting is not None:
        result["lightingReview"] = lighting
    if include_pool:
        result["missingPathPool"] = [
            dict(points=q["points"], score=float(s), previousScore=float(b))
            for q, s, b in zip(options, scores, before, strict=True)
        ]
    return result


def query(
    root,
    scene_id,
    object_id,
    version,
    *,
    stepped=False,
    drainage=False,
    path_review=False,
    ranked_paths=False,
    include_path_pool=False,
    shadow_paths=False,
    guarded_paths=False,
    optics=None,
):
    ranked_paths = ranked_paths or include_path_pool or shadow_paths or guarded_paths
    path_review = path_review or ranked_paths
    drainage = drainage or path_review
    stepped = stepped or drainage
    if (
        not scenes.ID.fullmatch(scene_id)
        or not scenes.ID.fullmatch(object_id)
        or not scenes.SHA.fullmatch(version)
    ):
        raise ValueError("Invalid roof selection")
    directory = root / "data/scenes" / scene_id
    raw = (directory / "latest.json").read_bytes()
    scene = json.loads(raw)
    if scene["id"] != scene_id or scene["model_signature"] != version:
        raise ValueError("Scene changed")
    obj = next(o for o in scene["objects"] if o["id"] == object_id and o["kind"] == "building")
    image = scenes.read_source(directory, scene)
    g = scenes.grid(scene)[1]
    base = Polygon(obj["ring"], obj.get("holes") or [])
    if optics is None:
        optics = {}
    candidate, audit = blind(root, scene, image, base, g, stepped=stepped, optics=optics)
    auto = dict(
        ring=list(candidate.exterior.coords)[:-1],
        holes=[list(h.coords)[:-1] for h in candidate.interiors],
        **audit,
    )
    response = fieldwork.query_if_registered(root / "data", scene, obj, raw, image)
    if response is None:
        from .roof_form_router import draw,envelope_ok

        graph = draw(image,candidate,g,lambda: pitch_outlet_model.predict(image,candidate,g),optics=optics)
        response = dict(status="automatic_eave", sourceSha256=scene["image_sha256"])
        if envelope_ok(graph, candidate, g):
            response["modelRetrace"] = graph
    response["automaticEave"] = auto
    if "modelRetrace" in response:
        original = response["modelRetrace"]
        if original.get("roofForm",{}).get("family") in ("low-slope","mixed","unresolved"):
            return response
        if stepped:
            basis = response.get("outlineBasis") or {}
            fitted = (
                Polygon(basis["ring"], basis.get("holes") or []) if basis.get("ring") else candidate
            )
            bx, by = optics.get("origin", (0, 0))
            k = optics.get("factor", 1)
            lines = np.array(
                [line["points"] for line in stepped_roof.valley_candidates(original)]
            ).reshape(-1, 2, 2)
            poly = affine_transform(fitted, [k, 0, 0, k, -k * bx, -k * by])
            photo = optics.get("image", image)
            views = optics.get("views", [])
            if optics and not box(0, 0, *photo.size).covers(poly.buffer(1.4 * k / g)):
                # A later Fieldwork edit can extend beyond the verified high-resolution crop.
                bx, by, k = 0, 0, 1
                photo, views, poly = image, [], fitted
            scores = stepped_roof.seam_scores(
                photo,
                poly,
                g / k,
                (lines - [bx, by]) * k,
                views=views,
            )
            graph = stepped_roof.inspect_seams(original, g, scores)
            if drainage:
                graph = review_drainage_steps.predict(
                    photo, fitted, g, graph, views=views, factor=k, origin=(bx, by)
                )
                if path_review:
                    graph = {
                        **graph,
                        **missing_paths(
                            photo,
                            fitted,
                            g,
                            graph,
                            views,
                            k,
                            (bx, by),
                            ranked=ranked_paths,
                            include_pool=include_path_pool,
                            shadow=shadow_paths,
                            guarded=guarded_paths,
                        ),
                    }
            engine = stepped_roof
        else:
            graph = elbows.review_bent_valleys(original, g)
            engine = elbows
        response["modelRetrace"] = {
            **graph,
            "parentVersion": stepped_roof.VERSION if drainage else original["version"],
            "version": review_drainage_steps.VERSION if drainage else engine.VERSION,
            **(
                {"drainageWeightsSha256": roof_drainage_seams.registered()[1]["weightsSha256"]}
                if drainage
                else {}
            ),
            "eaveWeightsSha256": hashlib.sha256(engine.WEIGHTS.read_bytes()).hexdigest(),
        }
    return response


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene")
    p.add_argument("object")
    p.add_argument("version")
    p.add_argument("--stepped", action="store_true")
    p.add_argument("--drainage", action="store_true")
    p.add_argument("--eave-paths", action="store_true")
    p.add_argument("--ranked-paths", action="store_true")
    p.add_argument("--shadow-paths", action="store_true")
    p.add_argument("--guarded-paths", action="store_true")
    args = p.parse_args()
    if sys.platform == "darwin" and "onnxruntime" in sys.modules:
        sys.modules["onnxruntime"].disable_telemetry_events()
    with (
        bounded_solver()
        if args.drainage
        or args.eave_paths
        or args.ranked_paths
        or args.shadow_paths
        or args.guarded_paths
        else nullcontext()
    ):
        response = query(
            Path("."),
            args.scene,
            args.object,
            args.version,
            stepped=args.stepped,
            drainage=args.drainage,
            path_review=args.eave_paths,
            ranked_paths=args.ranked_paths,
            shadow_paths=args.shadow_paths,
            guarded_paths=args.guarded_paths,
        )
    print(json.dumps(response, allow_nan=False), flush=True)
    # The response is complete. ONNX Runtime's macOS telemetry callback can
    # otherwise abort during teardown and turn a complete drawing into HTTP 422.
    if sys.platform == "darwin" and "onnxruntime" in sys.modules:
        os._exit(0)
