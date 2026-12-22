"""Test whether original photo edges predict Fieldwork rework on geographically separated development sites."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import STRtree, get_coordinates, line_interpolate_point

from . import fieldwork_review as fw
from .experiments.roof_benchmark import review_learning as review
from .mooroolbark_roof_matcher import read, source_model
from .review_edit_diffs import pixel_size_m
from .scene_roof_diagnostics import canny_edges, edge_distance
from .scene_training import atomic_json
from .segmentation import iter_polygons

EDGE_FEATURES = ("proposed_edge_distance_m", "proposed_edge_support_025m", "edge_distance_change_m")


def image_features(document, pixels, gsd):
    if not gsd > 0 or not np.isfinite(gsd):
        raise ValueError("Missing source resolution")
    with Image.open(io.BytesIO(pixels)) as im:
        if im.size != (document["source"]["width"], document["source"]["height"]):
            raise ValueError("Different photo grid")
        dist = edge_distance(canny_edges(np.asarray(im.convert("L"))))

    def residual(label):
        points = []
        for g in iter_polygons(review.outline(document, label)):
            for ring in (g.exterior, *g.interiors):
                n = max(4, int(np.ceil(ring.length)))
                points.append(
                    get_coordinates(
                        line_interpolate_point(ring, (np.arange(n) + 0.5) / n, normalized=True)
                    )
                )
        xy = np.floor(np.concatenate(points)).astype(int)
        # A vertex on the bottom/right image border belongs to its nearest visible pixel.
        vals = (
            dist[np.clip(xy[:, 1], 0, dist.shape[0] - 1), np.clip(xy[:, 0], 0, dist.shape[1] - 1)]
            * gsd
        )
        return float(np.mean(np.minimum(vals, 2.0))), float(np.mean(vals <= 0.25))

    prior, _ = residual("current")
    after, within = residual("proposed")
    return [after, within, after - prior]


def run(corpus, decisions_path, queue, out, root=Path(".")):
    base = read(corpus)
    archive = read(corpus.with_name("report.json"))
    decisions = read(decisions_path)
    origin = fw.DEFAULT_REMOTE_URL
    if (
        base["cursor"] != archive["cursor"]
        or archive["origin"] != origin
        or archive["project"] != fw.DEFAULT_PROJECT
        or decisions["origin"] != origin
        or decisions["projectId"] != fw.DEFAULT_PROJECT
        or decisions["source"] != "human:fieldwork"
    ):
        raise ValueError("Different source project or development pool")
    if fw.sha_file(review.HOLDOUT) != archive["protected_portion_manifest_sha256"] or any(
        fw.sha_file(root / review.TRAIN / path) != sha
        for path, sha in archive["split_file_hashes"].items()
    ):
        raise ValueError("Training pool or protected geography changed")
    live = {r["itemId"]: r for r in decisions["decisions"]}
    with queue.open(newline="") as stream:
        frames = {r["original_scene"]: r for r in csv.DictReader(stream)}
    protected = STRtree([review.frame_polygon(source_model(root, r)) for r in frames.values()])
    receipts = root / review.SYNC / fw.DEFAULT_PROJECT / "review/items"
    scenes = root / "data/scenes"
    geometry = []
    optical = []
    excluded = []
    for r in base["rows"]:
        event = live.get(r["item"], {})
        receipt = review.checked_receipt(receipts, r["item"], origin)
        document = receipt["document"]
        if (
            fw.sha_file(receipts / (r["item"] + ".json")) != r["receipt_sha256"]
            or event.get("word") != r["word"]
            or event.get("proposedRingSha") != r["ring"]
            or event.get("fieldwork", {}).get("humanRevision") != r["human_revision"]
            or not review.human_event(event, decisions["cursor"], origin)
        ):
            raise ValueError("Unbound human decision " + r["item"])
        meta = document["metadata"]["addr"]
        if (
            document["source"]["imageSha256"] != r["crop"]
            or meta["base"]["imageSha256"] != r["image"]
            or not np.allclose(review.features(document), r["features"], rtol=1e-10, atol=1e-10)
        ):
            raise ValueError("Published geometry or crop has changed")
        model = review.scene_model(scenes, r["scene"], meta["base"]["modelSignature"])
        if len(protected.query(review.frame_polygon(model), predicate="intersects")):
            excluded.append(r["item"])
            continue
        features = image_features(
            document, review.original_crop(document, scenes), pixel_size_m(model)
        )
        geometry.append(dict(r))
        optical.append(dict(r, features=r["features"] + features))
    before, geometry_model = review.replay(geometry)
    after, model = review.replay(optical)
    if not model:
        raise ValueError("Insufficient independent development groups to fit the model")
    if any(a["fold"] != b["fold"] for a, b in zip(geometry, optical, strict=True)):
        raise ValueError("The two comparisons used different geographic splits")
    out.mkdir(parents=True, exist_ok=True)
    weights = {
        "scope": "review prioritisation only",
        "features": list(review.FEATURES) + list(EDGE_FEATURES),
        "model": model,
        "development_corpus_sha256": fw.sha_file(corpus),
        "pilot_queue_sha256": fw.sha_file(queue),
        "fit_items": [r["item"] for r in optical],
    }
    atomic_json(out / "review-priority-weights.json", weights)
    atomic_json(
        out / "shape-priority-weights.json",
        {**weights, "features": list(review.FEATURES), "model": geometry_model},
    )
    report = {
        "cursor": decisions["cursor"],
        "excluded_overlapping_pilot_frames": len(excluded),
        "geometry_only": before,
        "geometry_and_photo": after,
        "held_out_per_item": [
            {
                "item": a["item"],
                "group": a["group"],
                "fold": a["fold"],
                "label": a["label"],
                "geometry_score": a["held_out_score"],
                "photo_score": b["held_out_score"],
            }
            for a, b in zip(geometry, optical, strict=True)
        ],
        "weights_sha256": fw.sha_file(out / "review-priority-weights.json"),
        "usage": "development cross-validation, fixed quarter review budget",
    }
    atomic_json(out / "review-priority-validation.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "decisions", "queue", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    a = cli.parse_args()
    r = run(a.corpus, a.decisions, a.queue, a.out)
    for mode in ("geometry_only", "geometry_and_photo"):
        print(
            mode,
            r[mode]["rows"],
            r[mode]["spatial_groups"],
            r[mode]["candidate"]["changes_found"],
            r[mode]["candidate"]["reviewed"],
        )
