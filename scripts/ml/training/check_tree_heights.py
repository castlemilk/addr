"""Check a frozen height model on addr outlines. Never feed these rows into training."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import tree_height_data as data
from .tree_heights import VERSION, compare, metrics, paired, predict, prior


def height_bands(target, estimates):
    """Post-hoc diagnostics only. True height is unavailable at prediction time.

    Report the same cut points by existing map estimate as well. High historical
    targets and large detected crowns can have very different error patterns.
    """

    def grouped(by):
        groups = []
        for low, high in [(0, 8), (8, 15), (15, 20), (20, None)]:
            mask = by >= low
            if high is not None:
                mask &= by < high
            if mask.any():
                mae = {
                    k: float(np.abs(values[mask] - target[mask]).mean())
                    for k, values in estimates.items()
                }
                groups.append(
                    {"minM": low, "maxExclusiveM": high, "n": int(mask.sum()), "mae": mae}
                )
        return groups

    return {"reference": grouped(target), "currentMap": grouped(estimates["prior"])}


def score_rows(model, rows):
    baseline = np.array([r["prior"] for r in rows])
    inputs = [r["inputs"] for r in rows]
    corrected = []
    for row in rows:
        scale = row["scale"]
        if (row["others"] < model["mapScale"]["minOthers"]) != (scale is None) or (
            scale is not None and not 0.65 < scale < 1.51
        ):
            raise ValueError("Invalid scale or insufficient other trees")
        features = row["inputs"]
        corrected.append({**features, "radius": features["radius"] * (scale or 0)})

    estimate, low, high = predict(model, corrected)
    # Keep all cases in the score, including insufficient context and fallback.
    supported = np.isfinite(low)
    estimate = np.where(supported, estimate, baseline)
    for i, row in enumerate(rows):
        actual = row["prediction"]
        if actual is None:
            if supported[i]:
                raise ValueError("Missing in-range prediction")
        elif not np.allclose(
            [actual["height"], actual["low"], actual["high"]],
            [estimate[i], low[i], high[i]],
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError("Map and training predictions differ")
    result = compare(rows, baseline, estimate, low, high)
    # Separate the effect of correcting scale from fitting new height curves.
    target = np.array([r["height"] for r in rows])
    naive, raw_low, _ = predict(model, inputs)
    result["withoutScale"] = metrics(np.where(np.isfinite(raw_low), naive, baseline), target)
    scaled = prior(np.array([r["radius"] for r in corrected]))
    scaled = np.where(supported, scaled, baseline)
    result["scaleOnly"] = metrics(scaled, target)
    result["heightBands"] = height_bands(
        target, {"prior": baseline, "scaleOnly": scaled, "model": estimate}
    )
    result["gainOverScale95"] = paired(
        [r["cell"] for r in rows], abs(scaled - target), abs(estimate - target)
    )
    result["sparse"] = sum(r["scale"] is None for r in rows)
    return result


def check(directory, transfer):
    model = json.loads((directory / "model.json").read_bytes())
    corpus = json.loads((directory / "corpus.json").read_bytes())
    report = json.loads((directory / "report.json").read_bytes())
    if (
        model["version"] != VERSION
        or data.sha(directory / "model.json") != report["modelSha256"]
        or transfer["modelSha256"] != report["modelSha256"]
        or data.sha(directory / "corpus.json") != report["corpusSha256"]
        or transfer["corpusSha256"] != report["corpusSha256"]
        or model["trainSha256"] != corpus["splits"]["train"]["sha256"]
    ):
        raise ValueError("Wrong model or transfer corpus")
    held = {
        name: {r["ufi"]: r for r in data.part(directory, corpus, name)}
        for name in ("transfer", "east")
    }
    identifiers = set()
    rows = []
    for row in transfer["observations"]:
        uid = row["match"]["ufi"]
        ref = held.get(row["split"], {}).get(uid)
        if (
            not ref
            or uid in identifiers
            or ref["cell"] != row["cell"]
            or ref["height"] != row["match"]["height"]
            or (row["demo"] and row["split"] != "transfer")
        ):
            raise ValueError("Unregistered or repeated target")
        identifiers.add(uid)
        rows.append({**row, "height": ref["height"]})
    primary = [r for r in rows if r["split"] == "east"]
    if len({r["cell"] for r in primary}) < 10 or len(rows) != transfer["summary"]["unique"]:
        raise ValueError("Insufficient or incomplete geographic transfer coverage")
    result = {"primary": score_rows(model, primary)}
    for name, sample in [
        ("diagnostic", [r for r in rows if r["split"] == "transfer" and not r["demo"]]),
        ("exampleArea", [r for r in rows if r["demo"]]),
        ("small", [r for r in primary if r["inputs"]["radius"] < 2.5]),
        ("medium", [r for r in primary if 2.5 <= r["inputs"]["radius"] < 5]),
        ("large", [r for r in primary if r["inputs"]["radius"] >= 5]),
        ("estimatedOnly", [r for r in primary if r["prediction"] is not None]),
    ]:
        if sample:
            result[name] = score_rows(model, sample)
    result["summary"] = transfer["summary"]
    result["modelSha256"] = report["modelSha256"]
    result["status"] = "development-only"
    result["beatsCurrent"] = report["east"]["overall"]["improved"] and result["primary"]["improved"]
    score = result["primary"]
    result["beatsScaleOnly"] = (
        score["gainOverScale95"][0] > 0 and score["model"]["p90"] <= score["scaleOnly"]["p90"]
    )
    return result


def run(directory, source):
    output = directory / "map-checks"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        raw = stage / "observations.json"
        subprocess.run(
            [
                "node",
                "scripts/check-tree-height-transfer.mjs",
                "--run",
                directory,
                "--source",
                source,
                "--out",
                raw,
            ],
            check=True,
        )
        summary = check(directory, json.loads(raw.read_bytes()))
        summary["observationsSha256"] = data.sha(raw)
        summary["code"] = {
            p.name: data.sha(p)
            for p in (
                Path(__file__),
                Path("scripts/check-tree-height-transfer.mjs"),
                Path(__file__).with_name("tree_heights.py"),
                Path(data.__file__),
            )
        }
        (stage / "report.json").write_bytes(data.encode(summary))
        dest = data.publish(stage, output)
    print(json.dumps(summary["primary"], indent=2))
    print("Improvement over the map supported:", summary["beatsCurrent"])
    print("Improvement over scale correction alone supported:", summary["beatsScaleOnly"])
    print(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=data.SOURCE)
    args = parser.parse_args()
    run(args.run, args.source)
