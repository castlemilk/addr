"""Run frozen valley models on new aerials, then score the sealed drawings separately."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image
from shapely.geometry import Polygon, box

from .. import (
    connected_pitch_study,
    paired_valley_junctions,
    roof_cover_registration,
    roof_form_router,
    valley_plane_context,
)
from . import mooroolbark_vicmap_corpus as local
from .roof_cover_drawings import pitched_input
from .terrace_rim_learning import photographed
from .train_paired_valley_junctions import initialise_runtime

WORK = Path(".run/wider-valley-validation")
OUT = Path("docs/mooroolbark-residential/wider-valley-validation")
MODES = {"before": "valley-planes", "after": "paired-valleys"}
CITIES = ("Lugano", "Bellinzona", "LaChauxDeFonds", "Sarnen")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def fingerprints():
    folder = Path("scripts/ml/data/fold-model")
    weights = {
        name + ext: digest(folder / (name + ext))
        for name in ("valley-plane-context-v1", "paired-valley-junctions-v1")
        for ext in (".json", ".npz")
    }
    for module in (
        connected_pitch_study,
        roof_form_router,
        roof_cover_registration,
        paired_valley_junctions,
        valley_plane_context,
    ):
        script = Path(module.__file__)
        weights[script.name] = digest(script)
    return weights


def local_rows():
    for row in local.records(local.REPORT / "corpus.jsonl"):
        if row["scope"] not in ("unlabelled-address", "signed-fold-test"):
            continue
        path = local.WORK / "chips" / (row["id"] + ".png")
        if digest(path) != row["chipSha256"]:
            raise ValueError(f"Vicmap chip changed on {row['id']}")
        item = dict(
            id=row["id"],
            group=row["scope"],
            region="Mooroolbark",
            tile=row["cell"],
            address=row.get("address"),
            fieldwork=row.get("item"),
            disposition=row.get("disposition"),
            metresPerPixel=row["g"],
            image=dict(path=str(path), sha256=row["chipSha256"]),
            eave=None,
            skip=None,
        )
        if row["rings"]:
            item["eave"] = dict(ring=row["rings"][0], holes=row["rings"][1:])
            roof = Polygon(row["rings"][0], row["rings"][1:])
            with Image.open(path) as im:
                frame = box(0, 0, *im.size)
            if (
                not roof.is_valid
                or not frame.covers(roof)
                or not 15 <= roof.area * row["g"] ** 2 <= 2500
            ):
                item["skip"] = "invalid or incomplete dwelling outline"
            elif roof.boundary.distance(frame.boundary) * row["g"] < 0.12:
                item["skip"] = "outline touches image border"
        else:
            item["skip"] = "awaiting dwelling outline"
        yield item


def compact(graph):
    structural = {
        k: graph.get(k, []) for k in ("roofFaces", "apexes", "roofAttachments", "terraceSteps")
    }
    return dict(
        lines=[{k: line[k] for k in ("id", "kind", "points")} for line in graph["lines"]],
        family=graph.get("roofForm", {}).get("family"),
        branch=graph.get("roofForm", {}).get("branch"),
        faces=len(structural["roofFaces"]),
        apexes=len(structural["apexes"]),
        structureHash=hashlib.sha256(json.dumps(structural, sort_keys=True).encode()).hexdigest(),
        eave=graph.get("eaveKeypoints", {}).get("ring"),
    )


def predict(task):
    row, folder = task
    if row.get("skip"):
        return row["skip"]
    roof, g, photo, optics, _ = photographed(row)
    source = row["image"]["sha256"]
    frame = dict(g=g, photo=source, **row["eave"])

    def pitched():
        return roof_cover_registration.resolve(
            photo, roof, g, pitched_input(frame, photo, roof), optics=optics
        )

    from shapely.errors import GEOSException

    result = dict(id=row["id"], photo=source)
    for arm, mode in MODES.items():
        try:
            graph = roof_form_router.draw(
                photo, roof, g, pitched, optics=optics, include_wing_spans=mode, source_photo=source
            )
        except GEOSException as exc:
            result[arm] = {"error": str(exc)}
            continue
        result[arm] = compact(graph)
        if arm == "after":
            result["decisions"] = graph.get("pairedValleyJunctions", {})
    write(folder / (row["id"] + ".json"), result)
    return "failed" if any("error" in result[a] for a in MODES) else "drawn"


def draw(group, workers):
    if group == "local":
        rows = list(local_rows())
    elif group == "originals":
        rows = [
            dict(
                id="edit-" + r["id"],
                group="signed-original",
                region="Mooroolbark",
                tile=r["scene"],
                **{k: r[k] for k in ("image", "eave", "metresPerPixel")},
            )
            for r in local.records(local.SURVEY / "human-evaluation.jsonl")
        ]
    else:
        rows = [r for city in CITIES for r in read(WORK / city / "inputs.json")]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicated building in roster")
    folder = WORK / group
    (folder / "seal.json").unlink(missing_ok=True)
    write(folder / "roster.json", rows)
    weights = fingerprints()
    write(folder / "models.json", weights)
    counts = Counter()
    with ProcessPoolExecutor(workers, initializer=initialise_runtime) as pool:
        for i, result in enumerate(pool.map(predict, ((r, folder) for r in rows)), 1):
            counts[result] += 1
            if i % 20 == 0:
                print(group, i, dict(counts), flush=True)
    if weights != fingerprints():
        raise ValueError("Weights changed during prediction")
    hashes = {r["id"]: digest(folder / (r["id"] + ".json")) for r in rows if not r.get("skip")}
    write(
        folder / "seal.json",
        dict(models=weights, roster=digest(folder / "roster.json"), drawings=hashes),
    )
    print(group, len(rows), dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("local", "survey", "originals"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    initialise_runtime()
    draw(args.group, args.workers)
