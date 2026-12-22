"""Run one registered face model on the suburb's previously address-matched roof roster."""

import argparse
import csv
import hashlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import cv2
from shapely.geometry import Polygon

from .. import roof_face_release as release
from .. import scene_roof_network as scenes
from ..scene_training import atomic_json
from . import evaluate_roof_faces as trial
from . import roof_face_confirmation as confirmation
from .prepare_parallel_folds import compressed, saved

ROSTER = trial.OUT.parent / "parallel-folds-v15/mooroolbark-addresses.csv"
ROOT = Path("data/scenes")
OUT = trial.OUT
CACHE = trial.panel.WORK / "mapped"


def inputs():
    by = {}
    with ROSTER.open() as src:
        for row in csv.DictReader(src):
            target = parse_qs(urlparse(row["drawing"]).query)
            sid = target["scene"][0]
            uid = target["object"][0]
            by.setdefault(sid, []).append((uid, row["address"], row["pfi"]))
    return sorted(by.items(), key=lambda v: -len(v[1]))


def tile(job):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    cv2.setNumThreads(1)
    registered, scene, targets = job
    directory = ROOT / scene
    meta = trial.old.read(directory / "latest.json")
    if meta["id"] != scene:
        raise ValueError("Source scene changed")
    model = release if registered else trial.model
    ident = trial.old.digest(model.CARD)
    raw = hashlib.sha256(repr(targets).encode()).hexdigest()
    source = meta["image_sha256"]
    signed = meta["model_signature"]
    path = CACHE / (
        scene
        + "-"
        + ident[:12]
        + "-"
        + signed[:12]
        + "-"
        + source[:12]
        + "-"
        + raw[:12]
        + ".json.gz"
    )
    if path.exists():
        return saved(path)
    im = scenes.read_source(directory, meta)
    g = scenes.grid(meta)[1]
    lookup = {r["id"]: r for r in meta["objects"] if r["kind"] == "building"}
    results = []
    for uid, address, pfi in targets:
        loc = lookup.get(uid)
        result = dict(
            scene=scene, object=uid, address=address, pfi=pfi, image=source, snapshot=signed
        )
        if loc is None:
            result["status"] = "mapped object unavailable"
        else:
            roof = Polygon(loc["ring"], loc.get("holes") or [])
            if (
                roof.is_empty
                or not roof.is_valid
                or roof.area * g * g < 1
                or min(roof.bounds[:2]) <= 1
                or roof.bounds[2] >= im.width - 1
                or roof.bounds[3] >= im.height - 1
            ):
                result["status"] = "outline or image margin needs review"
            else:
                graph = model.predict(im, roof, g)
                audit = graph["faceAudit"]
                result.update(
                    status=audit["status"],
                    coverage=audit["coverage"],
                    faces=len(graph["roofFaces"]),
                    apexes=len(graph["apexes"]),
                    open=audit["openFolds"],
                    untyped=audit["uncertainBoundaries"],
                    **{
                        k: sum(fold["kind"] == k for fold in graph["lines"])
                        for k in trial.model.KINDS
                    },
                )
        results.append(result)
    compressed(path, results)
    print(scene, len(results), flush=True)
    return results


def run(workers, registered=False):
    dest_dir = confirmation.OUT if registered else OUT
    active = release if registered else trial.model
    registration = trial.old.digest(active.CARD)
    with ProcessPoolExecutor(workers) as ex:
        rows = [
            r
            for group in ex.map(tile, ((registered, scene, t) for scene, t in inputs()))
            for r in group
        ]
    keys = [
        "address",
        "pfi",
        "scene",
        "object",
        "status",
        "faces",
        "ridge",
        "hip",
        "valley",
        "apexes",
        "open",
        "untyped",
        "coverage",
        "image",
        "snapshot",
        "drawing",
    ]
    result = io.StringIO()
    w = csv.DictWriter(result, fieldnames=keys)
    w.writeheader()
    for row in sorted(rows, key=lambda r: r["address"]):
        url = "http://127.0.0.1:3008/scenes?" + urlencode(
            dict(
                scene=row["scene"],
                object=row["object"],
                layer="model",
                valleys="segments" if registered else "faces",
                frame="all",
                lots="all",
                status="all",
            )
        )
        w.writerow({**row, "drawing": url})
    dest = dest_dir / "mooroolbark-addresses.csv"
    dest.write_text(result.getvalue())
    atomic_json(
        dest_dir / "mooroolbark-batch.json",
        dict(
            registration=registration,
            roster=trial.old.digest(ROSTER),
            output=trial.old.digest(dest),
            mapped=len(rows),
            measured=sum(r.get("coverage") == 1 for r in rows),
            multiple=sum(r.get("faces", 0) > 1 for r in rows),
            withOpen=sum(r.get("open", 0) > 0 for r in rows),
            withUntyped=sum(r.get("untyped", 0) > 0 for r in rows),
            regions=sum(r.get("faces", 0) for r in rows),
        ),
    )
    print("Mapped", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--release", action="store_true")
    a = p.parse_args()
    run(a.workers, a.release)
