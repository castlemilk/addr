"""Run optical roof-line review across saved captures without changing model snapshots or human reviews."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import signal
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
from shapely.errors import GEOSException

from . import scene_roof_network as network
from .scene_training import atomic_text

BUDGET_SECONDS = 30


def deadline(signum, frame):
    raise TimeoutError("Per-roof fit exceeded the review budget")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(path, json.dumps(value, separators=(",", ":"), allow_nan=False))


def recipe_hash():
    # Include the implementation and model used to seed roofs which have only an outline.
    ml = Path(__file__).resolve().parent
    sources = sorted(set(ml.glob("roof_*.py")) | set((ml / "experiments/roof_benchmark").glob("*.py"))
                     | {ml / f for f in ("scene_roof.py", "scene_roof_network.py", "rooflines.py", "segmentation.py",
                                         "reference_agreement.py", "optical_layers.py")})
    model = Path(os.environ.get("ROOF_FORM_MODEL", str(ml / "models/roof-form.json")))
    if model.is_file():
        sources.append(model)
    sources.append(ml / "data" / "fold-model" / "single-plane-aerial-v1.json")
    sources.append(ml / "data" / "fold-model" / "notched-main-faces-v2.json")
    sources.append(ml / "data" / "fold-model" / "interior-terrace-rims-v1.json")
    h = hashlib.sha256()
    h.update(platform.python_version().encode() + cv2.__version__.encode())
    for library in ("numpy", "scipy", "shapely", "pillow", "py-straight-skeleton"):
        try:
            h.update(library.encode() + b"=" + version(library).encode())
        except PackageNotFoundError:
            h.update(library.encode() + b"=unavailable")
    for file in sources:
        h.update(file.name.encode() + b"\0" + file.read_bytes())
    return h.hexdigest()


def process_scene(args):
    latest, out, recipe = args
    raw = latest.read_bytes()
    scene = json.loads(raw)
    if scene["id"] != latest.parent.name or not network.ID.fullmatch(scene["id"]) or not network.SHA.fullmatch(scene["model_signature"]):
        raise ValueError("Invalid scene identity")
    objects = [o for o in scene["objects"] if o["kind"] == "building"]
    identity = {"version": network.VERSION, "recipe": recipe, "scene": scene["id"],
                "signature": scene["model_signature"], "image": scene["image_sha256"],
                "snapshotSha256": hashlib.sha256(raw).hexdigest()}
    output = out / scene["id"] / (scene["model_signature"] + ".json")
    photo = network.read_source(latest.parent, scene)
    if output.exists():
        try:
            prev = json.loads(output.read_bytes())
        except json.JSONDecodeError:
            prev = {}
        if prev.get("identity") == identity and set(prev.get("objects", {})) == {o["id"] for o in objects}:
            return scene["id"], Counter(v["status"] for v in prev["objects"].values())
    rows = {}
    cv2.setNumThreads(1)
    previous = signal.signal(signal.SIGALRM, deadline)
    try:
        for obj in objects:
            try:
                signal.alarm(BUDGET_SECONDS)
                rows[obj["id"]] = network.inspect_roof(scene, obj, photo)
            except TimeoutError:
                rows[obj["id"]] = {"status": "needs_longer_fit"}
            except (ValueError, RuntimeError, ArithmeticError, GEOSException, cv2.error) as error:
                rows[obj["id"]] = {"status": "needs_geometry_review", "reason": str(error)[:180]}
            finally:
                signal.alarm(0)
    finally:
        signal.signal(signal.SIGALRM, previous)
    if len(rows) != len(objects):
        raise ValueError("Duplicate roof identity in snapshot")
    save(output, {"identity": identity, "objects": rows})
    return scene["id"], Counter(v["status"] for v in rows.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes", type=Path, default=Path("data/scenes"))
    p.add_argument("--out", type=Path, default=Path("data/roof-network"))
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if args.jobs < 1:
        p.error("Use at least one worker")
    files = sorted(args.scenes.glob("*/latest.json"), key=lambda f: -f.stat().st_size)
    if not files:
        p.error("No saved scene snapshots")
    recipe = recipe_hash()
    counts = Counter()
    total = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(process_scene, (f, args.out, recipe)) for f in files]
        for future in concurrent.futures.as_completed(futures):
            scene, stats = future.result()
            counts.update(stats)
            total += 1
            if total % 25 == 0 or total == len(files):
                print(f"{total}/{len(files)} captures, {sum(counts.values())} roof observations", flush=True)
    summary = {"version": network.VERSION, "recipe": recipe, "scenes": total, "observations": sum(counts.values()), "statuses": counts}
    save(args.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
