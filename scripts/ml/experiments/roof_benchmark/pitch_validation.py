"""Replay archived roof pitch against held-out City of Melbourne 2018 DSM blocks."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import contains_xy
from shapely.geometry import shape

from ...scene_training import atomic_json
from . import surface
from .cases import MANIFEST

SITES = (
    "com-802699",
    "com-804505",
    "com-806992",
    "com-811261",
    "com-811441",
    "com-815566",
    "com-816841",
)
PROTOCOL = {
    "version": "melbourne-2018-pitch-repeatability-1",
    "scope": "Same-survey internal repeatability for seven existing Melbourne windows. "
    "Neither independent surveyed pitch nor Mooroolbark validation.",
    "support": "All archived DSM fitted face components. Remove a 0.6 m interior edge band "
    "including holes, then select finite heights in surface.check_blocks only. "
    "An independently eligible full-face check is required before pairing.",
    "estimate": "Fit a plane using held-out XYZ only. Start with centred OLS, then eight "
    "Huber IRLS updates. Check residuals on all selected check pixels and require "
    "spatial support again on inliers. No archived coefficients enter this fit.",
    "erode_m": 0.6,
    "min_pixels": 60,
    "min_blocks": 3,
    "min_pixels_per_block": 6,
    "min_principal_span_m": 3.0,
    "min_minor_axis_std_m": 0.75,
    "irls_iterations": 8,
    "huber_m": 0.2,
    "inlier_m": 0.3,
    "min_inlier_fraction": 0.75,
    "max_median_abs_residual_m": 0.12,
    "max_p90_abs_residual_m": 0.45,
    "min_rgb_coverage_fraction": 0.8,
    "pairing": "Use only uniquely covered RGB image_proposal pixels. Refit the check plane "
    "on those common held-out pixels with identical gates. All three methods "
    "use that single reference and the same sample. RGB face crossings use the "
    "mean pixelwise absolute angular error, without averaging away opposite errors.",
    "aggregation": "Pitch is unsigned degrees above horizontal, atan(hypot(a,b)). "
    "Report equal-face mean absolute error and median face error by site "
    "and pooled, plus the equal-site mean of site MAEs. Flat predicts zero. "
    "RGB uses archived assumed-height model plane coefficients. No tuned "
    "threshold, site omission or imputed pitch.",
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bindings(root, site, catalog, manifest):
    paths = {
        "elevation": root / "elevation" / f"{site}.npy",
        "receipt": root / "elevation" / f"{site}.json",
        "chip": root / "chips" / f"{site}.json",
        "structure": root / "structure" / f"{site}.json",
        "detection": root / "detections" / f"{site}.json",
    }
    receipt, chip, structure = (read(paths[k]) for k in ("receipt", "chip", "structure"))
    detection = read(paths["detection"])
    paths["image"] = root / "chips" / chip["image"]
    hashes = {key: digest(path) for key, path in paths.items()}
    tile = next(t for t in catalog["selected"] if site in t["cases"])
    with Image.open(paths["image"]) as image:
        size = image.size
    checks = (
        receipt["case"] == chip["id"] == structure["case"] == detection["id"] == site,
        detection["source_sha256"] == chip["source_sha256"],
        hashes["elevation"] == receipt["sha256"] == structure["elevation_sha256"],
        hashes["image"] == chip["source_sha256"] == structure["image_sha256"],
        receipt["anchor_mga55"] == chip["anchor_mga55"] == manifest["anchor_mga55"],
        receipt["gsd_m"] == chip["gsd_m"] and receipt["window_crs"] == "EPSG:28355",
        receipt["source"] == catalog["url"] and receipt["etag"] == catalog["etag"],
        receipt["tile"] == tile["file"] and receipt["crc32"] == tile["crc32"],
        size == (chip["size"], chip["size"]),
        np.load(paths["elevation"], mmap_mode="r", allow_pickle=False).shape == size,
    )
    if not all(checks):
        raise ValueError(f"Source/registration mismatch at {site}")
    return {
        "sha256": hashes,
        "anchor_mga55": chip["anchor_mga55"],
        "gsd_m": chip["gsd_m"],
        "window_crs": receipt["window_crs"],
        "source_crs": receipt["source_crs"],
        "size": chip["size"],
        "tile": receipt["tile"],
        "image_credit": chip["imagery"],
        "aerial_source_sha256": chip["aerial_sha256"],
        "structure_binding": structure["binding"],
    }


def preregistration(root):
    catalog_path = root / "elevation" / "tiles.json"
    catalog = read(catalog_path)
    manifest = {r["id"]: r for r in read(MANIFEST)["cases"]}
    if sorted(p.stem for p in (root / "elevation").glob("com-*.npy")) != list(SITES):
        raise ValueError("Expected the seven archived DSM windows")
    return {
        "protocol": PROTOCOL,
        "source": catalog["url"],
        "source_etag": catalog["etag"],
        "tile_catalog_sha256": digest(catalog_path),
        "case_manifest_sha256": digest(MANIFEST),
        "surface_sha256": digest(Path(surface.__file__)),
        "pitch_replay_sha256": digest(Path(__file__)),
        "sites": {s: bindings(root, s, catalog, manifest[s]) for s in SITES},
    }


def slope_degrees(a, b):
    return np.degrees(np.arctan(np.hypot(a, b)))


def support(xy, block_ids, rules):
    count = len(xy)
    blocks = int(
        np.sum(np.unique(block_ids, return_counts=True)[1] >= rules["min_pixels_per_block"])
    )
    stats = {"pixels": count, "supported_2m_blocks": blocks}
    if count < rules["min_pixels"]:
        return "too_few_pixels", stats
    if blocks < rules["min_blocks"]:
        return "too_few_blocks", stats
    axes, directions = np.linalg.eigh(np.cov(xy, rowvar=False, bias=True))
    stats.update(
        minor_axis_std_m=float(np.sqrt(max(0.0, axes[0]))),
        principal_span_m=float(np.ptp(xy @ directions[:, -1])),
    )
    if (
        stats["minor_axis_std_m"] < rules["min_minor_axis_std_m"]
        or stats["principal_span_m"] < rules["min_principal_span_m"]
    ):
        return "insufficient_spatial_span", stats
    return "eligible", stats


def check_plane(xy, z, block_ids, rules):
    status, stats = support(xy, block_ids, rules)
    stats["status"] = status
    if status != "eligible":
        return stats
    centred = xy - np.mean(xy, axis=0)
    design = np.column_stack((centred, np.ones(len(xy))))
    coeff = np.linalg.lstsq(design, z, rcond=None)[0]
    for _ in range(rules["irls_iterations"]):
        residual = np.abs(z - design @ coeff)
        w = np.sqrt(np.minimum(1, rules["huber_m"] / np.maximum(residual, 1e-12)))
        coeff = np.linalg.lstsq(w[:, None] * design, w * z, rcond=None)[0]
    residual = np.abs(z - design @ coeff)
    keep = residual <= rules["inlier_m"]
    stats.update(
        median_abs_residual_m=float(np.median(residual)),
        p90_abs_residual_m=float(np.quantile(residual, 0.9)),
        inlier_fraction=float(keep.mean()),
    )
    if (
        stats["median_abs_residual_m"] > rules["max_median_abs_residual_m"]
        or stats["p90_abs_residual_m"] > rules["max_p90_abs_residual_m"]
        or stats["inlier_fraction"] < rules["min_inlier_fraction"]
    ):
        stats["status"] = "residual_gate"
        return stats
    status, stats["inlier_support"] = support(xy[keep], block_ids[keep], rules)
    if status != "eligible":
        stats["status"] = "inlier_" + status
        return stats
    stats.update(
        check_pitch_deg=float(slope_degrees(*coeff[:2])), check_gradient=coeff[:2].tolist()
    )
    return stats


def summarize(rows):
    eligible = [r for r in rows if r["status"] == "paired"]
    out = {
        "archived_faces": len(rows),
        "full_check_eligible_faces": sum(r["full_check"]["status"] == "eligible" for r in rows),
        "paired_faces": len(eligible),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "eroded_heldout_face_pixels": sum(r["full_check"]["pixels"] for r in rows),
        "paired_heldout_face_pixels": sum(r["paired_check"]["pixels"] for r in eligible),
    }
    out["errors_deg"] = {}
    for method in ("dsm", "flat", "rgb"):
        values = [r["absolute_errors_deg"][method] for r in eligible]
        out["errors_deg"][method] = {
            "mae": float(np.mean(values)) if values else None,
            "median": float(np.median(values)) if values else None,
        }
    return out


def evaluate_site(root, site, binding, rules):
    record = read(root / "structure" / f"{site}.json")
    heights = np.load(root / "elevation" / f"{site}.npy", allow_pickle=False)
    size, gsd = binding["size"], binding["gsd_m"]
    xx, yy = surface.grid(size, gsd)
    test = surface.check_blocks(size, gsd) & np.isfinite(heights)
    rr, cc = np.where(test)
    x, y, z = xx[test], yy[test], heights[test]
    block = np.floor((np.arange(size) + 0.5) * gsd / 2).astype(int)
    ids = block[rr] * (block[-1] + 1) + block[cc]
    rgb = np.full(len(x), np.nan)
    covers = np.zeros(len(x), dtype=int)
    if record["rgb"]["status"] == "image_proposal":
        for f in record["rgb"]["features"]:
            if f["kind"] == "face":
                mask = contains_xy(shape(f["geometry"]), x, y)
                rgb[mask] = slope_degrees(*f["plane"][:2])
                covers[mask] += 1
    rows = []
    for idx, face in enumerate((record["measured"] or {}).get("features", [])):
        if face["kind"] != "face":
            continue
        geom = shape(face["geometry"])
        inside = contains_xy(geom.buffer(-rules["erode_m"]), x, y)
        xy = np.column_stack((x[inside], y[inside]))
        full = check_plane(xy, z[inside], ids[inside], rules)
        row = {
            "feature_index": idx,
            "plane_id": face["plane_id"],
            "face_area_m2": geom.area,
            "dsm_pitch_deg": float(slope_degrees(*face["plane"][:2])),
            "full_check": full,
        }
        rows.append(row)
        if full["status"] != "eligible":
            row["status"] = "full_" + full["status"]
            continue
        unique_rgb = (covers[inside] == 1) & np.isfinite(rgb[inside])
        row["unique_rgb_fraction"] = float(unique_rgb.mean())
        if row["unique_rgb_fraction"] < rules["min_rgb_coverage_fraction"]:
            row["status"] = "insufficient_rgb_coverage"
            continue
        common = inside & (covers == 1) & np.isfinite(rgb)
        paired = check_plane(xy[unique_rgb], z[common], ids[common], rules)
        row["paired_check"] = paired
        if paired["status"] != "eligible":
            row["status"] = "paired_" + paired["status"]
            continue
        pitch = paired["check_pitch_deg"]
        row.update(
            status="paired",
            absolute_errors_deg={
                "dsm": abs(row["dsm_pitch_deg"] - pitch),
                "flat": pitch,
                "rgb": float(np.abs(rgb[common] - pitch).mean()),
            },
        )
    detection = read(root / "detections" / f"{site}.json")["predictions"]["dual_prompt"]
    target = (
        contains_xy(surface.local_geometry(shape(detection["geometry"]), size, gsd), x, y)
        if detection
        else np.zeros(len(x), dtype=bool)
    )
    return {
        "site": site,
        "finite_heldout_detected_roof_pixels": int(target.sum()),
        "rgb_status": record["rgb"]["status"],
        "measured_status": (record["measured"] or {}).get("status"),
        "summary": summarize(rows),
        "faces": rows,
    }


def run(action, root, out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    registration = preregistration(root)
    if action == "freeze":
        if path.exists():
            if read(path) != registration:
                raise ValueError(f"Existing frozen protocol differs at {path}")
        else:
            with path.open("x") as f:
                json.dump(registration, f, indent=2, allow_nan=False)
                f.write("\n")
        print(f"Frozen {path} sha256={digest(path)}")
        return
    frozen = read(path)
    if frozen != registration:
        raise ValueError("Frozen protocol, code or inputs changed")
    sites = [
        evaluate_site(root, site, binding, frozen["protocol"])
        for site, binding in frozen["sites"].items()
    ]
    overall = summarize([r for site in sites for r in site["faces"]])
    included = [s for s in sites if s["summary"]["paired_faces"]]
    overall["finite_heldout_detected_roof_pixels"] = sum(
        s["finite_heldout_detected_roof_pixels"] for s in sites
    )
    overall["sites_with_archived_dsm"] = len(sites)
    overall["sites_with_paired_faces"] = len(included)
    overall["equal_site_mae_deg"] = {
        m: float(np.mean([s["summary"]["errors_deg"][m]["mae"] for s in included]))
        if included
        else None
        for m in ("dsm", "flat", "rgb")
    }
    atomic_json(
        out / "scores.json",
        {
            "protocol_sha256": digest(path),
            "scope": frozen["protocol"]["scope"],
            "overall": overall,
            "sites": sites,
        },
    )
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.action, args.root, args.out)
