"""Replay the aerial contact check on the frozen roof-surface test split and local edits."""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_valley_contacts as model
from ..roof_form_router import envelope_ok, step_readers
from ..roof_terrace_evidence import RoofImage
from .notched_surface_corpus import load_split
from .small_eave_returns import PICTURED, digest, read, write
from .valley_span_metrics import measure

CORPUS = Path("data/training/roof-surfaces")
RUN = CORPUS / "runs/b79a684e9e78b9ba"
OUT = Path("docs/mooroolbark-residential/eave-valley-contacts")


def opened(photo):
    path = Path(photo["path"])
    if digest(path) != photo["sha256"]:
        raise ValueError("The archived aerial has changed")
    with Image.open(path) as source:
        return source.convert("RGB")


def predict(row, graph):
    g = row["metresPerPixel"]
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    valleys = [q for q in graph["lines"] if q["kind"] == "valley"]
    candidates = sum(any(model.alternatives(roof, g, graph["lines"], q)) for q in valleys)
    revised = graph
    if candidates:
        im = opened(row["image"])
        peers = [opened(row["registeredPhoto"])] if row.get("registeredPhoto") else []
        views = step_readers(
            RoofImage(im, roof, g),
            im,
            roof,
            g,
            dict(image=im, views=peers, factor=1, origin=(0, 0)),
        )
        revised = model.revise(graph, views, roof, g)
        if revised is not graph and not envelope_ok(revised, roof, g):
            raise ValueError("The revised drawing crossed its own eave")
    exterior = roof.simplify(0.32 / g).exterior
    shell = np.asarray(exterior.coords[:-1])
    sides = np.roll(shell, -1, axis=0) - shell
    sides /= np.maximum(np.linalg.norm(sides, axis=1)[:, None], 1e-8)
    prev = np.roll(sides, 1, axis=0)
    turns = (prev[:, 0] * sides[:, 1] - prev[:, 1] * sides[:, 0]) * (1 if exterior.is_ccw else -1)
    return dict(
        id=row["id"],
        stepped=bool((turns < -0.55).any()),
        paired=bool(row.get("registeredPhoto")),
        competingPaths=candidates,
        checks=revised.get("valleyContactCheck", {}).get("checks", []),
        before=[q["points"] for q in valleys],
        after=[q["points"] for q in revised["lines"] if q["kind"] == "valley"],
    )


def metrics(reference, paths, g, complete):
    r = measure(reference, [(np.asarray(p) * g).tolist() for p in paths])
    unmatched = r["drawn"] - len(r["matches"])
    return dict(
        marked=r["marked"],
        drawn=r["drawn"],
        missed=r["marked"] - len(r["matches"]),
        false=unmatched if complete else 0,
        unverified=0 if complete else unmatched,
        coveredM=r["coveredM"],
        markedM=r["markedM"],
    )


def main():
    cv2.setNumThreads(1)
    manifest = read(CORPUS / "c4bb1dc7b0c99fad/manifest.json")
    seal = {s["id"]: s for s in read(RUN / "frozen.json")["drawings"]}
    with gzip.open(RUN / "drawings.jsonl.gz", "rt") as f:
        archive = {r["id"]: r["graphs"] for r in map(json.loads, f)}
    rows = [
        r
        for part in ("test", "human-evaluation")
        for r in load_split(manifest, part)
        if r["id"] != PICTURED
    ]
    predictions = []
    for row in rows:
        stamp = seal[row["id"]]
        key = stamp["drawings"]["after"]
        base = archive[row["id"]][key]
        blob = (json.dumps(base, separators=(",", ":")) + "\n").encode()
        if (
            hashlib.sha256(blob).hexdigest() != key
            or row["image"]["sha256"] != stamp["photo"]
            or (row.get("registeredPhoto") or {}).get("sha256") != stamp["pairedPhoto"]
        ):
            raise ValueError("The drawing and the registered inputs do not match")
        predictions.append(predict(row, base))
    frozen = hashlib.sha256(json.dumps(predictions, sort_keys=True).encode()).hexdigest()
    summary = {}
    for row, p in zip(rows, predictions, strict=True):
        human = row["split"] == "human-evaluation"
        groups = ["Mooroolbark other human edits"] if human else ["survey test"]
        if not human and p["stepped"]:
            groups.append("stepped survey test")
        g = row["metresPerPixel"]
        truth = [
            (np.asarray(q["points"]) * g).tolist()
            for q in row["internalLines"]
            if q["kind"] == "valley"
        ]
        for group in groups:
            s = summary.setdefault(
                group,
                dict(
                    roofs=0,
                    paired=0,
                    competingPaths=0,
                    changedRoofs=0,
                    flaggedRoofs=0,
                    before=Counter(),
                    after=Counter(),
                ),
            )
            s["roofs"] += 1
            s["paired"] += p["paired"]
            s["competingPaths"] += p["competingPaths"]
            s["flaggedRoofs"] += bool(p["checks"])
            s["changedRoofs"] += p["before"] != p["after"]
            for arm in ("before", "after"):
                s[arm].update(metrics(truth, p[arm], g, not human or row["foldsComplete"]))
    for s in summary.values():
        for arm in ("before", "after"):
            s[arm] = {k: round(v, 3) for k, v in s[arm].items()}
    write(
        OUT / "comparison.json",
        dict(
            version=model.VERSION,
            modelSha256=digest(Path(model.__file__)),
            parentRun=RUN.name,
            corpus=manifest["version"],
            testSetSha256=manifest["splits"]["test"]["sha256"],
            drawingSha256=frozen,
            groups=summary,
            flagged=[{"id": p["id"], "checks": p["checks"]} for p in predictions if p["checks"]],
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
