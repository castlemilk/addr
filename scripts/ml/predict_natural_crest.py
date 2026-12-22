"""Refine a previous model drawing using its original aerial and native roof outline."""

import argparse
import json
from pathlib import Path

from PIL import Image
from shapely.geometry import Polygon

from .boundary_ridges import find as trace_boundary_ridges
from .crest_fragment_merge import trace as join_fragments
from .crest_junction import trace as previous_trace
from .joined_gable import find as trace_joined_gables
from .merged_crest import trace
from .natural_crest_model import trace as whole_path
from .reciprocal_crest import find as trace_reciprocal_crests
from .ridge_adjoining_roof import find as continue_onto_adjoining_roof
from .ridge_continuation import trace as crest_continuation
from .ridge_gable_stop import trace as true_stops
from .ridge_selection import find as select_boundary_ridges
from .ridge_stop_choice import trace as ordered_stops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Original, unaltered aerial")
    parser.add_argument(
        "geometry",
        type=Path,
        help="JSON with eave.ring, optional holes, metresPerPixel and upstream lines in image pixels",
    )
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument(
        "--reciprocal-ridges",
        action="store_true",
        help="Trace the ridge from each adjoining building and compare both finite spans",
    )
    versions.add_argument(
        "--joined-gables",
        action="store_true",
        help="Locate the cross-boundary crest and both roof ends in a roof-aligned view",
    )
    parser.add_argument(
        "--second-aerial",
        type=Path,
        help="Second original exposure of the same image window for joined or reciprocal ridges",
    )
    versions.add_argument(
        "--selected-boundary-ridges",
        action="store_true",
        help="Select a finite ridge across adjoining footprints from the whole-roof aerial",
    )
    versions.add_argument(
        "--boundary-ridges",
        action="store_true",
        help="Trace adjoining roof portions from both original roof views, including shared ridges that end at an internal hip",
    )
    versions.add_argument(
        "--crest-continuation",
        action="store_true",
        help="Resolve ranked ridge stops and check an optional adjoining roof in the same image frame",
    )
    versions.add_argument(
        "--true-stops",
        action="store_true",
        help="Check the full gable, actual end wall and converging hips before selecting the finite stop",
    )
    versions.add_argument(
        "--ordered-stops",
        action="store_true",
        help="Select a finite stop from the ordered aerial evidence along each crest",
    )
    versions.add_argument(
        "--previous", action="store_true", help="Replay the earlier junction-preserving model"
    )
    versions.add_argument(
        "--join-fragments",
        action="store_true",
        help="Run the experimental join of additional crest fragments",
    )
    versions.add_argument(
        "--whole-path", action="store_true", help="Replay the earlier complete-path experiment"
    )
    args = parser.parse_args()
    if args.second_aerial and not (args.joined_gables or args.reciprocal_ridges):
        parser.error("--second-aerial requires --joined-gables or --reciprocal-ridges")
    record = json.loads(args.geometry.read_bytes())
    eave = record["eave"]
    with Image.open(args.image) as image:
        predict = trace
        if (
            args.crest_continuation
            or args.boundary_ridges
            or args.selected_boundary_ridges
            or args.joined_gables
            or args.reciprocal_ridges
        ):
            predict = crest_continuation
        elif args.true_stops:
            predict = true_stops
        elif args.ordered_stops:
            predict = ordered_stops
        elif args.whole_path:
            predict = whole_path
        elif args.previous:
            predict = previous_trace
        elif args.join_fragments:
            predict = join_fragments
        shell = Polygon(eave["ring"], eave.get("holes", []))
        g = float(record["metresPerPixel"])
        lines, edits, locations = predict(image, shell, g, record["lines"])
        result = dict(lines=lines, changes=edits, inputToOutput=locations)
        if (args.joined_gables or args.reciprocal_ridges) and record.get("adjoiningRoofs"):
            second = None
            if args.second_aerial:
                with Image.open(args.second_aerial) as raw:
                    if raw.size != image.size:
                        parser.error("Both original exposures must use the same image window")
                    second = raw.convert("RGB")
            choose = trace_reciprocal_crests if args.reciprocal_ridges else trace_joined_gables
            result["lines"], result["adjoiningRidges"] = choose(
                image,
                shell,
                g,
                lines,
                record["adjoiningRoofs"],
                record.get("confirmedObstructions", []),
                second,
            )
        elif (args.boundary_ridges or args.selected_boundary_ridges) and record.get(
            "adjoiningRoofs"
        ):
            choose = (
                select_boundary_ridges if args.selected_boundary_ridges else trace_boundary_ridges
            )
            result["lines"], result["adjoiningRidges"] = choose(
                image,
                shell,
                g,
                lines,
                record["adjoiningRoofs"],
                record.get("confirmedObstructions", []),
            )
        elif args.crest_continuation and record.get("adjoiningRoofs"):
            result["adjoiningRidges"] = continue_onto_adjoining_roof(
                image,
                shell,
                g,
                lines,
                record["adjoiningRoofs"],
                record.get("confirmedObstructions", []),
            )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
