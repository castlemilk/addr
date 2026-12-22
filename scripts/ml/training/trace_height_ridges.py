"""Trace one registered Christchurch building using its aerial and the earlier laser flight."""

import argparse
import json

from PIL import Image
from shapely.geometry import shape

from .. import roof_crest_spans, roof_fold_junctions, roof_height_ridges, roof_point_folds
from .. import roof_verified_ridges as model
from . import christchurch_roof_returns as returns
from . import reserve_junction_roofs as junctions
from . import reserve_plane_roofs as newest
from . import reserve_ridge_confirmation as further
from . import reserve_span_roofs as spans
from . import reserve_weak_ridge_roofs as first
from . import weak_ridge_heights as heights
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved


def inputs(building, *, original=False):
    for manifest, shapes, second in [
        (first.MANIFEST, first.SHAPES, False),
        (further.MANIFEST, further.SHAPES, True),
        (newest.MANIFEST, newest.SHAPES, True),
        (spans.MANIFEST, spans.SHAPES, True),
        (junctions.MANIFEST, junctions.SHAPES, True),
    ]:
        if not manifest.is_file():
            continue
        reg = read(manifest)
        if digest(shapes) != reg["shapesSha256"]:
            raise ValueError("Registered outlines changed")
        for row in saved(shapes):
            if row["id"] == building:
                path = (further.registered_path if second else first.verified_tile)(
                    row["tile"], reg["imagery"][row["tile"]]
                )
                image, roof, g = first.crop_photo(path, row)
                args = (image, roof, g, row["bounds"])
                if original:
                    import rasterio
                    from rasterio.windows import Window

                    with rasterio.open(path) as src:
                        pixels = src.read((1, 2, 3), window=Window(*row["window"]))
                    return *args, Image.fromarray(pixels.transpose(1, 2, 0))
                return args
    manifest = first.previous.FINAL_MANIFEST
    reg = read(manifest)
    shapes = manifest.with_suffix(".geojson.gz")
    if digest(shapes) != reg["footprintsSha256"]:
        raise ValueError("Registered diagnostic outlines changed")
    for key, collection in saved(shapes).items():
        for feature in collection["features"]:
            if str(feature["properties"]["building_id"]) == building:
                w = reg["windows"][key]
                path = first.previous.NZ_ROOT / "windows" / (key + ".png")
                if digest(path) != w["imageSha256"]:
                    raise ValueError("Source aerial changed")
                with Image.open(path) as f:
                    im = f.convert("RGB")
                bounds = w["bounds"]
                g = (bounds[2] - bounds[0]) / im.width
                args = im, first.geometry_pixels(shape(feature["geometry"]), bounds, g), g, bounds
                return (*args, im) if original else args
    raise ValueError(f"Building {building} is outside the registered Christchurch panels")


def trace(building, version=None):
    from .. import (
        roof_crest_sections,
        roof_endpoint_completion,
        roof_gable_abutments,
        roof_gable_crest_alignment,
        roof_gable_eaves,
        roof_gable_terminal_bearing,
        roof_offset_gable_steps,
        roof_surface_parallel_review,
        roof_unseeded_ridges,
        roof_valley_outlets,
        roof_valley_placement,
        roof_valley_weights,
    )
    from . import confirm_topology_roofs as confirmation
    from . import confirm_valley_placement_roofs as outlets
    from . import endpoint_roofs as endpoints
    from . import offset_gable_roofs as offsets
    from . import reserve_gable_valley_roofs as gables
    from . import reserve_weight_roofs as weighted
    from . import topology_roofs as topologies
    from . import valley_placement_roofs as valleys

    check_outlets = version == "v28.1"
    place_valleys = version in ("v28", "v28.1")
    check_final_sections = place_valleys or version == "v27.1"
    recover_surface_crests = check_final_sections or version == "v27"
    if recover_surface_crests:
        version = "v26.2"
    if version not in (
        None,
        "v20.1",
        "v21",
        "v22",
        "v23",
        "v23.1",
        "v24",
        "v24.1",
        "v25",
        "v25.1",
        "v26",
        "v26.1",
        "v26.2",
    ):
        raise ValueError(f"Unknown roof model {version}")
    local_panel = next(
        (
            p
            for p in (gables, endpoints, offsets, topologies, confirmation, valleys, outlets)
            if p.MANIFEST.is_file() and building in p.roster()[1]
        ),
        None,
    )
    if local_panel is not None:
        im, roof, g, bounds, original = local_panel.inputs(building)
    else:
        in_weight_panel = weighted.MANIFEST.is_file() and building in weighted.roster()[1]
        loader = weighted.inputs if in_weight_panel else inputs
        if version in (
            None,
            "v23",
            "v23.1",
            "v24",
            "v24.1",
            "v25",
            "v25.1",
            "v26",
            "v26.1",
            "v26.2",
        ):
            im, roof, g, bounds, original = loader(building, original=True)
        else:
            im, roof, g, bounds = loader(building)
    dsm, terrain, offset = heights.grids("older", bounds, roof, g)
    surface = roof_height_ridges.Surface(dsm, terrain, offset, g, heights.OLDER)
    graph = model.predict(im, roof, g, surface)
    if version != "v20.1":
        register = returns.REGISTER
        key = returns.crop_key(building, bounds)
        cards = {
            returns.REGISTER: (roof_point_folds.REGISTRATION, "pointSource"),
            spans.EARLY: (roof_crest_spans.REGISTRATION, "source"),
            junctions.EARLY: (roof_fold_junctions.REGISTRATION, "source"),
            weighted.EARLY: (roof_valley_weights.REGISTRATION, "earlier"),
        }
        for extra in (spans.EARLY, junctions.EARLY, weighted.EARLY):
            if extra.exists() and key in returns.registry(extra)["crops"]:
                register = extra
                break
        if local_panel is not None:
            register = local_panel.EARLY
            if read(register)["reservation"] != digest(local_panel.MANIFEST):
                raise ValueError("Earlier point survey belongs to another image panel")
        xyz = returns.available_points(building, bounds, g, register=register)
        if version is None:
            version = (
                "v23.1" if xyz is not None and len(xyz) and original.size != im.size else "v21"
            )
        if xyz is not None and local_panel is None:
            card, item = cards[register]
            expected = read(card)[item]
            if digest(register) != expected:
                raise ValueError("The earlier point survey differs from the frozen input")
        graph = roof_point_folds.apply(graph, roof, g, xyz, im)
        if version in (
            "v22",
            "v23",
            "v23.1",
            "v24",
            "v24.1",
            "v25",
            "v25.1",
            "v26",
            "v26.1",
            "v26.2",
        ):
            graph = roof_crest_spans.apply(im, roof, g, graph, xyz)
        if version in ("v23", "v23.1", "v24", "v24.1", "v25", "v25.1", "v26", "v26.1", "v26.2"):
            graph = roof_fold_junctions.apply(im, roof, g, graph, xyz, original)
        if version in ("v24", "v24.1", "v25", "v25.1", "v26", "v26.1", "v26.2"):
            graph = roof_valley_weights.apply(im, roof, g, graph, xyz)
        if version in ("v23.1", "v24.1", "v25", "v25.1", "v26", "v26.1", "v26.2"):
            graph = roof_gable_abutments.apply(im, roof, g, graph, xyz, original)
        if version in ("v25", "v25.1", "v26", "v26.1", "v26.2"):
            graph = roof_endpoint_completion.apply(im, roof, g, graph, xyz, original)
        if version in ("v25.1", "v26", "v26.1", "v26.2"):
            graph = roof_gable_terminal_bearing.apply(im, roof, g, graph, xyz, original)
        if version in ("v26", "v26.1", "v26.2"):
            graph = roof_offset_gable_steps.apply(im, roof, g, graph, xyz, original)
        if version in ("v26.1", "v26.2"):
            graph = roof_gable_crest_alignment.apply(im, roof, g, graph, xyz, original)
        if version == "v26.2":
            graph = roof_gable_eaves.apply(im, roof, g, graph, xyz, original)
        if recover_surface_crests:
            graph = roof_unseeded_ridges.apply(im, roof, g, graph, xyz, original)
        if check_final_sections:
            graph = roof_crest_sections.apply(graph, xyz, g)
            graph = roof_surface_parallel_review.apply(graph, xyz, g)
        if place_valleys:
            graph = roof_valley_placement.apply(im, roof, g, graph, xyz, original)
        if check_outlets:
            graph = roof_valley_outlets.apply(im, roof, g, graph, xyz, original)
    return dict(
        building=building,
        boundsNZTM=bounds,
        metresPerPixel=g,
        **graph,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("building", help="LINZ building ID")
    parser.add_argument(
        "--version",
        choices=[
            "v20.1",
            "v21",
            "v22",
            "v23",
            "v23.1",
            "v24",
            "v24.1",
            "v25",
            "v25.1",
            "v26",
            "v26.1",
            "v26.2",
            "v27",
            "v27.1",
            "v28",
            "v28.1",
        ],
        help="Defaults to the gable-checked earlier drawing with registered returns and the native aerial, otherwise v21",
    )
    args = parser.parse_args()
    print(json.dumps(trace(args.building, args.version), allow_nan=False))
