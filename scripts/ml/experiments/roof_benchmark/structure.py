"""Extract image-guided and (where available) elevation-supported roof structure."""

from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.errors import GEOSException
from shapely.geometry import LineString, shape

from ...scene_batch import signature
from ...scene_experiment import digest
from ...scene_roof import propose_roof
from ...scene_training import atomic_json
from .cases import ROOT
from .surface import apices, compared_heights, extract, feature, local_geometry, merge_parts


def from_image(footprint, image, gsd):
    # Limit the support used for roof-family selection. The original mask and
    # courtyard holes still clip all reported faces and crease segments.
    support = footprint
    for tolerance in (0.3, 0.6, 1.0, 1.6):
        trial = footprint.simplify(tolerance, preserve_topology=True)
        if abs(trial.area / footprint.area - 1) <= 0.05:
            support = trial
        if len(support.exterior.coords) <= 30:
            break
    model = propose_roof(
        list(support.exterior.coords)[:-1],
        3.2,
        2.0,
        "auto",
        image=image,
        meters_to_pixel=[[1 / gsd, 0], [0, -1 / gsd], [image.width / 2, image.height / 2]],
        holes=[list(r.coords)[:-1] for r in support.interiors],
        optical_guidance=True,
    )
    unresolved = (model.get("form_evidence") or {}).get("representation") == "unresolved_coplanar"
    faces = merge_parts(model["parts"], footprint)
    lines = []
    for edge in model["lines"]:
        kind = edge["kind"]
        if kind not in ("ridge", "hip", "valley"):
            continue
        geometry = LineString(edge["line_meters"]).intersection(footprint)
        for seg in geometry.geoms if geometry.geom_type == "MultiLineString" else [geometry]:
            if seg.geom_type != "LineString" or seg.length < 0.8:
                continue
            mid = seg.interpolate(0.5, normalized=True)
            near = sorted(faces, key=lambda f: shape(f["geometry"]).distance(mid))
            if not near or shape(near[0]["geometry"]).distance(mid) > 0.2:
                continue
            a, b, c = near[0]["plane"]
            lines.append(feature(kind, seg, heights_m=[a * x + b * y + c for x, y in seg.coords]))
    return {
        "status": "unresolved_coplanar" if unresolved else "image_proposal",
        "family": None if unresolved else model["roof_type"],
        "family_uncertain": bool(model["form_uncertain"]),
        "features": faces + lines + apices(lines),
        "datum": "assumed local elevation",
        "support_iou": round(
            footprint.intersection(support).area / footprint.union(support).area, 4
        ),
    }


def timeout_handler(signum, frame):
    raise TimeoutError("image roof proposal exceeded the case budget")


def run(root):
    out = root / "structure"
    out.mkdir(exist_ok=True, parents=True)
    ml = Path(__file__).resolve().parents[2]
    files = [
        Path(__file__),
        Path(__file__).with_name("surface.py"),
        *(
            ml / name
            for name in (
                "scene_roof.py",
                "roof_structure.py",
                "roof_topology.py",
                "roof_line_fit.py",
                "roof_form.py",
                "roof_optical_guidance.py",
                "rooflines.py",
                "roof_wings.py",
            )
        ),
    ]
    recipe = {p.name: digest(p) for p in files}
    signal.signal(signal.SIGALRM, timeout_handler)
    for path in sorted((root / "detections").glob("com-*.json")):
        det = json.loads(path.read_text())
        case_id = det["id"]
        meta = json.loads((root / "chips" / (case_id + ".json")).read_text())
        image_path = root / "chips" / meta["image"]
        if (
            det["source_sha256"] != meta["source_sha256"]
            or digest(image_path) != meta["source_sha256"]
        ):
            raise ValueError(f"Changed image {case_id}")
        target = det["predictions"]["dual_prompt"]
        zpath = root / "elevation" / (case_id + ".npy")
        height_receipt = None
        if zpath.exists():
            height_receipt = json.loads(zpath.with_suffix(".json").read_text())
            if (
                height_receipt["sha256"] != digest(zpath)
                or height_receipt["anchor_mga55"] != meta["anchor_mga55"]
                or height_receipt["gsd_m"] != meta["gsd_m"]
            ):
                raise ValueError(f"Height registration changed for {case_id}")
        binding = signature([recipe, det["binding"], height_receipt])
        dest = out / (case_id + ".json")
        if dest.exists() and json.loads(dest.read_text()).get("binding") == binding:
            continue
        record = {
            "case": case_id,
            "binding": binding,
            "image_sha256": meta["source_sha256"],
            "elevation_sha256": (height_receipt or {}).get("sha256"),
            "rgb": {"status": "no_roof", "features": []},
            "measured": None,
        }
        if target:
            gsd = meta["gsd_m"]
            footprint = local_geometry(shape(target["geometry"]), meta["size"], gsd)
            try:
                with Image.open(image_path) as image:
                    signal.setitimer(signal.ITIMER_REAL, 35)
                    record["rgb"] = from_image(footprint, image.convert("RGB"), gsd)
            except (TimeoutError, ValueError, RuntimeError, ArithmeticError, GEOSException) as exc:
                record["rgb"] = {"status": "unresolved", "reason": str(exc), "features": []}
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            if height_receipt:
                heights = np.load(zpath)
                if heights.shape != (meta["size"], meta["size"]):
                    raise ValueError(f"Height raster dimension mismatch {case_id}")
                measured = extract(heights, footprint, gsd)
                measured["datum"] = "metres AHD"
                record["measured"] = measured
                record["height_check"] = compared_heights(
                    measured, record["rgb"], heights, footprint, gsd
                )
        atomic_json(dest, record)
        print(
            case_id,
            record["rgb"]["status"],
            len(record["rgb"]["features"]),
            len((record["measured"] or {}).get("features", [])),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    run(cli.parse_args().root)
