"""Fail closed on per-roof changes to the shadow stage. Never refresh expectations on replay."""

import argparse
import gzip
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon, shape

from .predict_shadow_eaves import OUT, ROOT, digest, image, model, propose, read, write

PRIOR = OUT.parent / "shadow-eaves"
LOCK = "6dcbf59216362831172f0147010d553501cb1a25156d7d098e287443284262af"


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError("Frozen input changed: " + path.name)


def stream(path):
    with gzip.open(path) as f:
        yield from map(json.loads, f)


def check_splits(lock, fresh, archived):
    folder = OUT / "development"
    verify(folder / "manifest.json", lock["development"])
    ids = {r["id"] for r in fresh + archived}
    photos = {r["image"]["sha256"] for r in fresh + archived}
    tiles = {r["tile"] for r in fresh}
    verify(PRIOR / "cases.jsonl.gz", read(PRIOR / "comparison.json")["casesSha256"])
    tiles.update(r["tile"] for r in stream(PRIOR / "cases.jsonl.gz"))
    for split, spec in read(folder / "manifest.json").items():
        file = folder / (split + ".jsonl.gz")
        verify(file, spec["sha256"])
        seen = set()
        count = 0
        for sample in stream(file):
            label = sample["reference"]
            row = sample["input"]
            uid, tile, sha = label["id"], label["tile"], label["photo"]
            if (
                label["usage"] != split
                or uid in ids
                or sha in photos
                or tile in tiles
                or uid != row["id"]
                or tile != row["tile"]
                or sha != row["image"]["sha256"]
                or label["policy"] not in {"intact", "separate"}
            ):
                raise ValueError("Training or validation split contaminated: " + uid)
            ids.add(uid)
            photos.add(sha)
            seen.add(tile)
            count += 1
        if count != spec["retained"] or seen != set(spec["tiles"]):
            raise ValueError("Wrong sample in " + split)
        tiles.update(seen)


def load():
    verify(OUT / "lock.json", LOCK)
    lock = read(OUT / "lock.json")
    verify(OUT / "manifest.json", lock["manifest"])
    verify(OUT / "parents.jsonl.gz", lock["archive"])
    verify(PRIOR / "drawings.json", lock["prior"])
    meta = read(OUT / "manifest.json")
    verify(OUT / "inputs.json.gz", meta["inputs"])
    verify(OUT / "annotations.jsonl.gz", meta["labels"])
    fresh = json.loads(gzip.decompress((OUT / "inputs.json.gz").read_bytes()))
    prior = read(PRIOR / "drawings.json")["roofs"]
    archived = list(stream(OUT / "parents.jsonl.gz"))
    ids = {r["id"] for r in fresh}
    photos = {r["image"]["sha256"] for r in fresh}
    if (
        len(ids) != len(photos)
        or len(ids) != len(fresh)
        or len(ids) != meta["count"]
        or ids.intersection(prior)
        or len(archived) != len(prior)
        or {r["id"] for r in archived} != prior.keys()
        or photos.intersection(r["image"]["sha256"] for r in archived)
    ):
        raise ValueError("Incomplete or overlapping test sets")
    check_splits(lock, fresh, archived)
    return lock, fresh, archived, prior


def same_drawing(result, expected):
    """OpenCV 4.11 and 5 differ by <0.001 on photometric scores only.
    Do not round any corner, fold, face, alignment, class, or review status.
    """
    if result == expected:
        return True
    if not result.get("shadowEave") or not expected.get("shadowEave"):
        return False
    adjusted = deepcopy(result)
    for section, keys in (
        ("lines", ("score",)),
        ("apexes", ("score",)),
        ("shadowEave", ("edgeSupport", "hipSupport")),
    ):
        a, b = adjusted.get(section), expected.get(section)
        if section == "shadowEave":
            a, b = [a], [b]
        if not a or not b or len(a) != len(b):
            return False
        for x, y in zip(a, b, strict=True):
            for key in keys:
                if (
                    key not in x
                    or key not in y
                    or np.shape(x[key]) != np.shape(y[key])
                    or not np.allclose(x[key], y[key], rtol=0, atol=0.001)
                ):
                    return False
                x[key] = y[key]
    return adjusted == expected


def replay(row, prior):
    """Re-run selection, map registration, folds, segmentation and the review safeguards."""
    uid = row["id"]
    original = row["graph"]
    expected = original
    if prior.get("proposal"):
        path = PRIOR / "proposals" / (uid + ".json")
        verify(path, prior["proposal"])
        frozen = read(path)
        if (
            frozen["source"] != row["image"]["sha256"]
            or frozen["before"] != original
            or frozen["id"] != uid
            or frozen["g"] != row["g"]
        ):
            raise ValueError("Different archived input " + uid)
        expected = frozen["after"]
    poly = Polygon(row["shape"]["ring"], row["shape"]["holes"])
    graph = deepcopy(original)
    result = model.apply(graph, image(row), poly, row["g"])
    # A mutation would also corrupt a before/after comparison in the review UI.
    if graph != original:
        return "modified the source drawing"
    if not same_drawing(result, expected):
        if expected is original:
            return "changed an archived drawing"
        if result == original:
            return "lost an accepted separation"
        return "changed the accepted geometry or its evidence"


def grade(row, label, prediction):
    """Bound the shape change in map coordinates. Ambiguous layers never get an IoU target."""
    g = row["metresPerPixel"]
    if (
        label["photo"] != row["image"]["sha256"]
        or label["id"] != row["id"]
        or label["g"] != g
        or label["usage"] != "evaluation-only"
    ):
        raise ValueError("Wrong reference for " + row["id"])
    role = label["policy"]
    if role == "review":
        return {}, "changed an unresolved level" if prediction else None
    if role not in ("intact", "separate"):
        raise ValueError("Unknown reference policy")
    target = shape(label["levels"][0]["outline"])
    base = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    result = Polygon(prediction["ring"]) if prediction else base
    if result.is_empty or not result.is_valid or not result.area:
        return {}, "invalid footprint"

    def measure(p):
        return dict(
            iou=p.intersection(target).area / p.union(target).area,
            omitted=target.difference(p).area * g * g,
            outside=p.difference(target).area * g * g,
        )

    a = measure(base)
    b = measure(result) if prediction else a
    stats = dict(before=a, after=b)
    if not prediction:
        return stats, None
    if role == "intact":
        return stats, "cut an intact roof"
    if b["omitted"] > a["omitted"] + 1e-6:
        return stats, "cut into the upper roof"
    if b["iou"] <= a["iou"] or b["outside"] >= a["outside"]:
        return stats, "did not reduce excess outline"
    return stats, None


def replay_all(portable=False):
    code = digest(Path(model.__file__))
    lock, fresh, archived, prior = load()
    if portable:
        keep = set(lock["portable"])
        fresh = [r for r in fresh if r["id"] in keep]
        archived = [r for r in archived if r["id"] in keep]
        if len(fresh) + len(archived) != len(keep):
            raise ValueError("Incomplete portable set")
        for r in fresh + archived:
            r["image"]["path"] = str(OUT / "photos" / (r["id"] + ".png"))
    predictions = {r["id"]: propose(r) for r in fresh}
    failures = {}
    for r in archived:
        issue = replay(r, prior[r["id"]])
        if issue:
            failures[r["id"]] = issue
    labels = {r["id"]: r for r in stream(OUT / "annotations.jsonl.gz")}
    if len(labels) != read(OUT / "manifest.json")["count"]:
        raise ValueError("Missing or duplicate labels")
    stats = {}
    for row in fresh:
        uid = row["id"]
        label, p = labels[uid], predictions[uid]
        measured, issue = grade(row, label, p)
        if issue:
            failures[uid] = issue
        elif p != lock["approvedNewCuts"].get(uid):
            failures[uid] = (
                "new improved proposal needs review" if p else "lost an approved proposal"
            )
        detail = {}
        if label["policy"] == "separate" and label["light"]["darkExtension"]:
            shell = Polygon(row["eave"]["ring"], row["eave"]["holes"])
            detail["frames"] = sum(1 for _ in model.frames(shell, label["g"]))
        stats[uid] = dict(
            **detail,
            policy=label["policy"],
            darkExtension=label["light"]["darkExtension"],
            hips=len(label["folds"]["hip"]),
            proposal=p,
            **measured,
        )
    if digest(Path(model.__file__)) != code:
        raise ValueError("Detector changed during replay")
    return dict(
        opencv=cv2.__version__,
        scope="portable" if portable else "full",
        model=code,
        baseline=lock["baseline"],
        archived=len(archived),
        fresh=len(fresh),
        proposed=sum(p is not None for p in predictions.values()),
        cases=Counter(v["policy"] for v in stats.values()),
        issues=failures,
        stats=stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--portable", action="store_true", help="Use only the bundled actual photos"
    )
    args = parser.parse_args()
    report = replay_all(args.portable)
    path = ROOT / (report["scope"] + "-results.json")
    write(path, report)
    print(
        f"{report['archived']} archived drawings, {report['fresh']} new outlines, "
        f"{report['proposed']} new cuts, {len(report['issues'])} differences"
    )
    dark = [row for row in report["stats"].values() if "frames" in row]
    print(
        f"{sum(r['proposal'] is not None for r in dark)}/{len(dark)} dark extensions proposed, "
        f"{sum(r['frames'] == 0 for r in dark)} without a candidate outline"
    )
    if report["issues"]:
        print(list(report["issues"].items())[:12])
        raise SystemExit(f"Review differences in {path}")


if __name__ == "__main__":
    main()
