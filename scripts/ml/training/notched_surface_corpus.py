"""A versioned, source-bound roof-surface annotation corpus with physically disjoint splits."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .. import scene_roof_network as network
from ..evaluate_valleys import human_cases, reviewed_segments
from . import flat_square_trial as prior
from . import notched_surface_trial as trial
from .flat_square_layouts import mesh_file, surveyed
from .small_eave_returns import digest, read

IMAGE_BANK = Path("data/roof-surface-images")
KINDS = ("ridge", "hip", "valley")


def encoded(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def checksum(b):
    return hashlib.sha256(b).hexdigest()


def store_image(file, expected):
    if digest(file) != expected:
        raise ValueError(f"Source crop changed: {file}")
    out = IMAGE_BANK / expected[:2] / (expected + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    # The source crops can be regenerated in place. Keep a detached, verified copy in the
    # image bank, including when migrating a previously hard-linked pair of files.
    if not out.exists() or out.stat().st_nlink > 1:
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            shutil.copyfile(file, staged)
            if digest(staged) != expected:
                raise ValueError("Image changed while archiving")
            os.replace(staged, out)
        finally:
            staged.unlink(missing_ok=True)
    if digest(out) != expected:
        raise ValueError("Image bank content changed")
    with Image.open(out) as im:
        size = im.size
    return dict(sha256=expected, path=str(out), width=size[0], height=size[1])


def swiss(job, role):
    group, folder, r = job
    uid = r["id"]
    g = r["g"]
    refs, steps, one, family = surveyed(r, folder)
    source = mesh_file(folder)[uid]
    # Keep the actual measured facets for future scoring at different tolerances.
    survey = dict(
        sourceTile=r["tile"],
        sourceMeshSha256=checksum(encoded(source["mesh"])),
        pixelOrigin=source["pixelOrigin"],
        triangles=source["mesh"],
    )
    im = store_image(folder / (uid + ".png"), r["photo"])
    peer = (
        store_image(folder / (uid + "-paired.png"), r["pair"]["sha256"])
        if r["pair"]["accepted"]
        else None
    )
    features = [
        dict(kind=k, points=(np.asarray(line) / g).round(6).tolist())
        for k, values in {**refs, "terrace-step": steps}.items()
        for line in values
    ]
    return dict(
        id=uid,
        group=group,
        spatialGroup=r["tile"],
        split=role,
        source="Swiss roof survey",
        coordinates="source pixels",
        metresPerPixel=g,
        image=im,
        registeredPhoto=peer,
        registration=r["pair"],
        eave=dict(ring=r["ring"], holes=r.get("holes", [])),
        roofFamily=family,
        singlePlane=bool(one),
        internalLines=features,
        annotationScope="survey-derived folds and terrace steps",
        survey=survey,
    )


def line_key(mark):
    kind, points = mark
    return kind, tuple(sorted(tuple(p) for p in points))


def source_pixel_lines(lines, offset, inverse):
    return [
        dict(kind=k, points=((np.asarray(points) - offset) @ inverse).round(6).tolist())
        for k, points in lines
        if k in KINDS
    ]


def signed():
    for rec, scene, obj, marks, complete, _ in human_cases(Path("data")):
        im = store_image(
            Path("data/scenes") / rec["scene"] / (rec["sourceSha256"] + ".png"), rec["sourceSha256"]
        )
        frame = np.asarray(scene["pixel_to_meters"])
        inverse = np.linalg.inv(frame[:2])
        g = network.grid(scene)[1]
        review = read(Path("data/scenes") / rec["scene"] / "review.json")
        edit = next(
            o["roof_line_edits"] for o in review["objects"] if o["id"] == rec["reviewObject"]
        )
        independent = reviewed_segments(edit)

        chosen = {line_key(mark) for mark in independent}
        yield dict(
            id=obj["id"],
            scene=rec["scene"],
            group="Mooroolbark human edits",
            split="human-evaluation",
            spatialGroup=rec["scene"],
            source="Independent signed human roof drawing",
            image=im,
            registeredPhoto=None,
            metresPerPixel=g,
            coordinates="source pixels",
            eave=dict(ring=obj["ring"], holes=obj.get("holes", [])),
            reviewSha256=rec["reviewSha256"],
            reviewObject=rec["reviewObject"],
            sourceModelSignature=rec["signature"],
            singlePlane=None,
            foldsComplete=bool(complete),
            annotationScope="marked roof folds",
            internalLines=source_pixel_lines(independent, frame[2], inverse),
            inheritedLines=source_pixel_lines(
                (m for m in marks if line_key(m) not in chosen), frame[2], inverse
            ),
        )


def publish(include_fresh=True):
    # The independent evaluation answers are published only after the drawings are frozen.
    if include_fresh and not (trial.WORK / "frozen.json").is_file():
        raise ValueError("Freeze the predictions before publishing fresh references")
    sources = trial.samples.bank.source_sets()
    jobs = {
        "train": list(trial.training()),
        "calibration": list(prior.learning(prior.CALIBRATE)),
        "regression": [
            j
            for j in trial.evaluation()
            if j[0] not in (trial.FRESH, trial.CHALLENGE, trial.CONFIRM, trial.FINAL)
        ],
    }
    if include_fresh:
        jobs["test"] = [
            j
            for j in trial.evaluation()
            if j[0] in (trial.FRESH, trial.CHALLENGE, trial.CONFIRM, trial.FINAL)
        ]
    if include_fresh:
        gold = {j[2]["id"] for j in [*jobs["test"], *jobs["regression"]]}
        sealed = {
            q["id"]
            for q in read(trial.WORK / "frozen.json")["drawings"]
            if q["group"] != "human-evaluation"
        }
        if sealed != gold:
            raise ValueError("The sealed drawings must cover every survey reference")
    root = trial.CORPUS
    root.mkdir(parents=True, exist_ok=True)
    all_ids = set()
    image_owners = {}
    splits = {}
    tile_ids = set()
    with tempfile.TemporaryDirectory(dir=root) as temp:
        tmp = Path(temp) / "snapshot"
        tmp.mkdir()
        for role in [*jobs, "human-evaluation"]:
            rows = (
                list(signed())
                if role == "human-evaluation"
                else [swiss(j, role) for j in jobs[role]]
            )
            rows.sort(key=lambda r: r["id"])
            file = tmp / (role + ".jsonl")
            with file.open("wb") as dst:
                for r in rows:
                    if r["id"] in all_ids:
                        raise ValueError("Building identity crosses an annotation split")
                    all_ids.add(r["id"])
                    for capture in (r["image"], r["registeredPhoto"]):
                        if capture:
                            previous = image_owners.setdefault(capture["sha256"], role)
                            if previous != role:
                                raise ValueError("An exact image crosses an annotation split")
                    if r.get("survey"):
                        tile_ids.add(r["spatialGroup"])
                    dst.write(encoded(r))
            splits[role] = dict(
                file=file.name,
                sha256=digest(file),
                roofs=len(rows),
                singlePlane=sum(r["singlePlane"] is True for r in rows),
                markedLines=sum(len(r["internalLines"]) for r in rows),
            )
        catalogue = {
            tile: {
                k: v
                for k, v in sources[tile].items()
                if k in ("primary", "second", "survey", "year", "secondYear")
            }
            for tile in sorted(tile_ids)
            if tile in sources
        }
        historic = trial.OUT.parent
        for tile, item in read(historic / "valley-endpoint-choice/test-sources.json").items():
            if tile in tile_ids and tile not in catalogue:
                catalogue[tile] = {
                    k: v
                    for k, v in item.items()
                    if k in ("primary", "second", "survey", "year", "secondYear")
                }
        thun = read(historic / "stepped-eave-review/thun-sources.json")
        second = read(historic / "stepped-eave-review/second-aerial-sources.json")
        for tile in tile_ids - set(catalogue):
            catalogue[tile] = dict(
                primary=thun["tiles"][tile], survey=thun["buildings"], second=second["tiles"][tile]
            )
        origin = tmp / "sources.json"
        origin.write_bytes(encoded(catalogue))
        record = dict(
            schema=1,
            cohort="roof-surfaces",
            sourcesSha256=digest(origin),
            splits=splits,
            roofs=len(all_ids),
            imageCount=len(image_owners),
            imageBank=str(IMAGE_BANK),
            trainRosterSha256=digest(trial.ROSTER),
        )
        ver = checksum(encoded(record))[:16]
        record["version"] = ver
        (tmp / "manifest.json").write_bytes(encoded(record))
        target = root / ver
        check = {p.name: digest(p) for p in tmp.iterdir()}
        if not target.exists():
            try:
                tmp.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
        if any(digest(target / name) != sha for name, sha in check.items()):
            raise ValueError("A versioned corpus file differs")
    # Update the shared pointer only for a fully judged release.
    pointer = trial.WORK / ("corpus.json" if include_fresh else "training-corpus.json")
    pointer.write_bytes(encoded(record))
    if include_fresh:
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            tmp.write(encoded(record))
        os.replace(tmp.name, root / "latest.json")
    print(ver, {k: v["roofs"] for k, v in splits.items()}, record["imageCount"], flush=True)
    return record


def load_split(manifest, split):
    desc = manifest["splits"][split]
    file = trial.CORPUS / manifest["version"] / desc["file"]
    if digest(file) != desc["sha256"]:
        raise ValueError("Annotation split changed")
    with file.open() as stream:
        yield from map(json.loads, stream)


if __name__ == "__main__":
    import sys

    publish(include_fresh="--judged" in sys.argv)
    os._exit(0)
