"""Apply a frozen local Vicmap image model to registered addr outline centres."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ..tiles import lonlat_to_tile_xy
from . import tree_aerial as air
from . import tree_height_data as data
from .check_tree_heights import height_bands
from .tree_heights import metrics, paired, prior


def bound_file(path, expected):
    if data.sha(path) != expected:
        raise ValueError(f"Changed artifact: {path.name}")
    return path


def read_model(path, report):
    if (
        report["version"] != air.VERSION
        or report["north"] != list(air.NORTH)
        or report["heightVerified"]
        or report["features"] != air.BASIC + air.photo.FEATURES
        or report["code"]["tree_aerial_features.py"] != data.sha(Path(air.photo.__file__))
    ):
        raise ValueError("Incompatible aerial model")
    result = {}
    for name in ("geometry", "aerial"):
        weights = bound_file(path / f"{name}.npz", report["weights"][name])
        with np.load(weights, allow_pickle=False) as f:
            result[name] = dict(f)
    return result


def targets(directory, manifest, model_dir, model):
    # The northwest is withheld afresh from BOTH the aerial learner and its
    # control, even where those cells used to be training cells for survey fits.
    held = {}
    for key in data.SPLITS:
        for r in data.part(directory, manifest, key):
            role = "north" if air.north(r["cell"]) else key
            if role in ("north", "transfer", "east"):
                if r["ufi"] in held:
                    raise ValueError("Duplicate aerial target")
                held[r["ufi"]] = (role, r)
    for name in ("train", "validation"):
        path = bound_file(model_dir / f"{name}.jsonl", model["inputs"][name]["sha256"])
        for line in path.read_bytes().splitlines():
            item = json.loads(line)
            if item["ufi"] in held or air.north(item["cell"]):
                raise ValueError("Geographic leak into aerial fitting")
    return held


def application(archive, report, weights, rows):
    """Only accept outline inputs. All methods fall back on the same cases."""
    out = []
    vectors = []
    selected = []
    low, high = report["radiusRange"]
    for i, row in enumerate(rows):
        item = {k: row[k] for k in ("scene", "id", "prior")}
        out.append(item)
        if row.get("scale") is None:
            item["fallback"] = "insufficient context"
            continue
        if not 0.65 < row["scale"] < 1.51 or row["others"] < 5:
            raise ValueError("Invalid outline calibration")
        features = row["inputs"]
        radius = features["radius"] * row["scale"]
        if not low <= radius <= high:
            item["fallback"] = "size outside training range"
            continue
        image = archive.window(**row["centre"])
        if image is None:
            item["fallback"] = "incomplete imagery"
            continue
        vectors.append(air.vector({**features, "radius": radius}, image))
        selected.append(i)
        if len(selected) % 1000 == 0:
            print("Sampled", len(selected), "outlines", flush=True)
    if selected:
        x = np.stack(vectors)
        estimates = {"scaleOnly": prior(x[:, 0])}
        for key, pack in weights.items():
            estimates[key] = air.infer(pack, x[:, : report["columns"][key]])
        for j, idx in enumerate(selected):
            out[idx].update({key: float(est[j]) for key, est in estimates.items()})
    return out


def compare(rows):
    # Results include all declared pairs, including abstentions.
    cells = [r["cell"] for r in rows]
    y = np.array([r["height"] for r in rows])
    estimates = {
        k: np.array([r.get(k, r["prior"]) for r in rows])
        for k in ("prior", "scaleOnly", "geometry", "aerial")
    }
    result = {k: metrics(v, y) for k, v in estimates.items()}
    result["n"] = len(rows)
    result["cells"] = len(set(cells))
    result["estimated"] = sum("aerial" in r for r in rows)
    result["heightBands"] = height_bands(y, estimates)
    result["gain95"] = {
        k: paired(cells, abs(v - y), abs(estimates["aerial"] - y))
        for k, v in estimates.items()
        if k != "aerial"
    }
    result["supported"] = result["cells"] >= 10 and all(
        q[0] > 0 and result["aerial"]["p90"] <= result[k]["p90"]
        for k, q in result["gain95"].items()
    )
    return result


def repeatability(outlines, predictions, repeats, unmatched):
    """One height range per repeated point, independent of the survey height.

    Keep all views including fallbacks. Use the scene and object identifiers
    because sampling sorts the inputs geographically, unlike the map export.
    """
    views = {(r["scene"], r["id"]): r for r in predictions}
    primary = {(r["scene"], r["id"]) for r in outlines if r.get("referenceId")}
    repeated = set()
    ranges = {key: [] for key in ("prior", "scaleOnly", "geometry", "aerial")}
    for group in repeats:
        keys = {tuple(key) for key in group}
        if (
            len(group) < 2
            or len({scene for scene, _ in group}) != len(group)
            or not keys <= views.keys()
            or not keys.isdisjoint(repeated)
            or len(keys & primary) != 1
        ):
            raise ValueError("Invalid repeated-view group")
        repeated.update(keys)
        for name, values in ranges.items():
            heights = [views[k].get(name, views[k]["prior"]) for k in keys]
            values.append(round(max(heights) - min(heights), 1))
    matched = repeated | primary
    if len(views) != len(outlines) or len(views) - len(matched) != unmatched:
        raise ValueError("Incomplete repeated-view coverage")
    return {
        "points": len(repeats),
        "views": len(repeated),
        "unmatchedViews": unmatched,
        "estimatedUnmatched": sum(
            "aerial" in row for key, row in views.items() if key not in matched
        ),
        "rangeMetres": {
            k: {
                "mean": float(np.mean(v)),
                "median": float(np.median(v)),
                "p90": float(np.quantile(v, 0.9)),
                "over2m": sum(d > 2 for d in v),
            }
            for k, v in ranges.items()
            if v
        },
    }


def score(held, outlines, predictions):
    seen = set()
    groups = {"north": [], "east": [], "transfer": []}
    for row, pred in zip(outlines, predictions, strict=True):
        if (row["scene"], row["id"]) != (pred["scene"], pred["id"]):
            raise ValueError("Unbound aerial estimate")
        uid = row.get("referenceId")
        if uid not in held:
            continue
        role, r = held[uid]
        if uid in seen:
            raise ValueError("A reference was repeated in aerial evaluation")
        seen.add(uid)
        # The crop must stay in the same physical cell as the held reference.
        # The survey set has a 26 m guard and these chips use a 16 m half width.
        if "aerial" in pred:
            x, y = lonlat_to_tile_xy(**row["centre"], z=17)
            if (
                r["cell"] != f"z17:{int(x)}:{int(y)}"
                or min(x % 1, 1 - x % 1, y % 1, 1 - y % 1) * 240 < 16.5
            ):
                raise ValueError("Aerial check crosses a split boundary")
        groups[role].append({**pred, "height": r["height"], "cell": r["cell"]})
    if not groups["north"]:
        raise ValueError("No independent northern outlines")
    return {key: compare(rows) for key, rows in groups.items() if rows}


def run(directory, model_dir, map_dir, archive_path):
    report = json.loads((model_dir / "report.json").read_bytes())
    check = json.loads((map_dir / "report.json").read_bytes())
    manifest = json.loads(
        bound_file(directory / "corpus.json", report["corpusSha256"]).read_bytes()
    )
    transfer = json.loads(
        bound_file(map_dir / "observations.json", check["observationsSha256"]).read_bytes()
    )
    if (
        transfer["corpusSha256"] != report["corpusSha256"]
        or transfer["modelSha256"] != check["modelSha256"]
        or manifest["sourceSha256"] != report["sourceSha256"]
    ):
        raise ValueError("Mixed map and training runs")
    weights = read_model(model_dir, report)
    held = targets(directory, manifest, model_dir, report)
    archive = air.photo.Archive(archive_path)
    if archive.source != report["imagery"]:
        raise ValueError("Aerial archive changed")
    original_tiles = json.loads(
        bound_file(model_dir / "tiles.json", report["tilesSha256"]).read_bytes()
    )
    indexed = dict(archive.index.values())
    if any(indexed.get(name) != sha for name, sha in original_tiles.items()):
        raise ValueError("Aerial training tiles have changed in the archive")
    cv2.setNumThreads(1)
    rows = transfer["outlines"]
    if len(rows) != transfer["summary"]["complete"] or len(
        {(r["scene"], r["id"]) for r in rows}
    ) != len(rows):
        raise ValueError("Unbound or repeated outline")
    # Visit neighbouring locations together to avoid repeated archive reads.
    ordered = sorted(
        rows,
        key=lambda r: (
            int(r.get("centre", {}).get("lon", 0) * 1000),
            r.get("centre", {}).get("lat", 0),
        ),
    )
    predictions = application(archive, report, weights, ordered)
    summary = score(held, ordered, predictions)
    if "repeats" in transfer:
        summary["repeatability"] = repeatability(
            ordered, predictions, transfer["repeats"], transfer["summary"]["unmatched"]
        )
    output = model_dir / "map-checks"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        estimates = stage / "predictions.jsonl"
        with estimates.open("xb") as f:
            f.writelines(map(data.encode, predictions))
        (stage / "tiles.json").write_bytes(data.encode(archive.used))
        summary.update(
            {
                "status": "development-only",
                "heightVerified": False,
                "estimated": sum("aerial" in r for r in predictions),
                "fallback": dict(Counter(r["fallback"] for r in predictions if "fallback" in r)),
                "modelSha256": data.sha(model_dir / "report.json"),
                "observationsSha256": check["observationsSha256"],
                "tilesSha256": data.sha(stage / "tiles.json"),
                "predictionsSha256": data.sha(estimates),
                "checkerSha256": data.sha(Path(__file__)),
                "metricsSha256": data.sha(Path(__file__).with_name("check_tree_heights.py")),
            }
        )
        (stage / "report.json").write_bytes(data.encode(summary))
        dest = data.publish(stage, output)
    print(json.dumps(summary["north"], indent=2))
    print(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--check", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=air.ARCHIVE)
    args = parser.parse_args()
    run(args.model.parent.parent, args.model, args.check, args.archive)
