"""Build weak local training examples on separate photographs outside all signed and blind roofs."""

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import roof_crest_detail as model
from .. import scene_roof_network as network
from ..scene_fold_evidence import measure, observed_segments
from ..scene_training import atomic_json
from .edit_crest_weights import WORK, proximity
from .evaluate_roof_crests import OUT as V9
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest


def position(scene, roof):
    centre = scene["centroid"]
    frame = np.asarray(scene["pixel_to_meters"])
    local = np.array(roof.centroid.coords[0]) @ frame[:2] + frame[2]
    # Local tangent coordinates in this small study area for conservative grouping/embargo distance.
    return (
        np.array([centre["lon"] * 111320 * np.cos(np.deg2rad(-37.78)), centre["lat"] * 111320])
        + local
    )


def build():
    import cv2

    cv2.setNumThreads(1)
    engine = model.valley.session(WORK / "encoder.onnx")
    blind = read(V9 / "fieldwork-blind.json")
    reserved = [(r["scene"], r["object"]) for r in read(V9 / "local.json")["roofs"]]
    reserved += [tuple(r["physicalRoof"].split("/")) for r in blind["items"].values()]
    reserved.append(("mooroolbark-50011498-17-118443-80406", "197c06aee5740fb9"))
    excluded, photos = [], set()
    directory = Path("data/scenes")
    area = Path("data/roof-network")
    for sid, oid in reserved:
        scene = read(directory / sid / "latest.json")
        obj = next(o for o in scene["objects"] if o["id"] == oid)
        excluded.append(position(scene, Polygon(obj["ring"])))
        photos.add(scene["image_sha256"])
    manifest = read(V9.parent / "cambridge-hips/detector-input.json")
    photos.add(manifest["sourceFullSha256"])
    excluded = np.array(excluded)
    chosen = []
    ids = []
    xs = []
    ys = []
    audit = []
    groups = defaultdict(int)
    for path in sorted(
        area.glob("*/*.json"), key=lambda p: hashlib.sha256(p.parent.name.encode()).digest()
    ):
        scene_dir = directory / path.parent.name
        doc = read(scene_dir / "latest.json")
        if doc["image_sha256"] in photos or not (
            145.27 < doc["centroid"]["lon"] < 145.36 and -37.83 < doc["centroid"]["lat"] < -37.73
        ):
            continue
        saved = read(path)
        if (
            saved["identity"]["signature"] != doc["model_signature"]
            or saved["identity"]["image"] != doc["image_sha256"]
        ):
            continue
        objs = {o["id"]: o for o in doc["objects"] if o["kind"] == "building"}
        photo = None
        g = network.grid(doc)[1]
        for oid, graph in saved["objects"].items():
            lines = graph.get("revised") or graph.get("before") or []
            if oid not in objs or not any(line["kind"] in ("ridge", "hip") for line in lines):
                continue
            o = objs[oid]
            poly = Polygon(o["ring"], o.get("holes") or [])
            if not poly.is_valid or not (45 < poly.area * g * g < 1350):
                continue
            p = position(doc, poly)
            if np.linalg.norm(excluded - p, axis=1).min() < 180 or any(
                np.linalg.norm(z - p) < 25 for z in chosen
            ):
                continue
            ix, iy = np.rint(p / 200).astype(int)
            if groups[(ix, iy)] >= 5:
                continue
            if photo is None:
                photo = network.read_source(scene_dir, doc)
            origin, segs = observed_segments(photo, poly, g)
            measured = measure(lines, segs, origin, g)
            matches = {
                a["id"]
                for a in measured["lines"]
                if a["lengthM"] > 1.8 and a["supportedM"] >= 0.68 * a["lengthM"]
            }
            if not matches:
                continue
            dat = model.evidence(photo, poly, g, engine)
            if not dat[0]:
                continue
            cand, h, ctx = dat[0]
            labels = np.column_stack(
                [
                    proximity(
                        cand,
                        [
                            line["points"]
                            for line in lines
                            if line["id"] in matches and line["kind"] == k
                        ],
                        g,
                    )
                    for k in ("ridge", "hip", "valley")
                ]
            )
            clear = labels.sum(1) == 1
            if not (labels[clear, :2]).any():
                continue
            xs.append(np.column_stack((h[clear], ctx[clear])).astype("f"))
            ys.append(labels[clear, :2].astype("f"))
            ids.append(doc["id"] + "/" + oid)
            chosen.append(p)
            groups[(ix, iy)] += 1
            audit.append(
                dict(
                    roof=ids[-1],
                    source=doc["image_sha256"],
                    distanceFromReservedM=round(
                        float(np.linalg.norm(excluded - p, axis=1).min()), 2
                    ),
                    ridge=int(ys[-1][:, 0].sum()),
                    hip=int(ys[-1][:, 1].sum()),
                )
            )
            if len(ids) >= 240:
                break
        if len(ids) >= 240:
            break
    if not ids:
        raise ValueError("No eligible local training roofs")
    output = WORK / "train" / "australian-weak.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        line=np.concatenate(xs),
        y=np.concatenate(ys),
        point=np.empty((0, 34), "f"),
        py=np.empty(0, "f"),
        ids=ids,
    )
    atomic_json(
        WORK / "australian-sources.json",
        dict(roofCount=len(ids), reservedClearanceM=180, rows=audit, fileSha256=digest(output)),
    )
    print(len(ids), len(np.concatenate(xs)), np.concatenate(ys).sum(0), flush=True)


if __name__ == "__main__":
    build()
