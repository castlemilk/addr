"""Backtest review-only eave separation on three frozen aerial sets."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import cv2
from shapely.geometry import Polygon, shape

from .. import roof_eave_strips as engine
from . import backtest_shadow_eaves as gate
from .predict_shadow_eaves import digest, image, read, write
from .predict_shadow_eaves import model as prior

OUT = gate.OUT.parent / "eave-strips"
WORK = Path(".run/eave-strips")
LOCK = "60ef6e6c8349c4bd580a3f18a9715403d26671029e6ce589c5c3552bb76d1e62"


def footprint(z):
    return Polygon(z["ring"], z.get("holes", []))


def predict(r):
    roof = footprint(r["eave"])
    g = r["metresPerPixel"]
    photo = image(r)
    existing = prior.detect(photo, roof, g)
    if existing is not None:
        return dict(
            reason="existing correction",
            baseline=dict(ring=(existing["ring"] / g).tolist()),
            proposal=None,
            candidates=0,
        )
    return engine.scan(photo, roof, g)


def inputs():
    _, old, archive, prior_drawings = gate.load()

    ids = {r["id"] for r in archive + old}
    hashes = {r["image"]["sha256"] for r in archive + old}
    tiles = {r["tile"] for r in old} | {
        r["tile"] for r in gate.stream(gate.PRIOR / "cases.jsonl.gz")
    }
    for part in ("train", "validation"):
        file = OUT / (part + "-extra.jsonl.gz")
        gate.verify(file, read(OUT / "additional.json")[part]["sha"])
        used = set(read(gate.OUT / "development" / "manifest.json")[part]["tiles"])
        if used & tiles:
            raise ValueError("Overlapping development tile")
        tiles.update(used)
        for f in (file, gate.OUT / "development" / (part + ".jsonl.gz")):
            for d in gate.stream(f):
                r, label = d["input"], d["reference"]
                if (
                    r["id"] in ids
                    or r["image"]["sha256"] in hashes
                    or r["tile"] not in used
                    or label["usage"] != part
                    or label["photo"] != r["image"]["sha256"]
                    or label["id"] != r["id"]
                    or label["tile"] != r["tile"]
                ):
                    raise ValueError("Wrong split " + r["id"])
                ids.add(r["id"])
                hashes.add(r["image"]["sha256"])
    groups = {"benchmark": old}
    for name in ("confirmation", "audit"):
        rows = list(gate.stream(OUT / (name + "-inputs.jsonl.gz")))
        for r in rows:
            if r["id"] in ids or r["image"]["sha256"] in hashes or r["tile"] in tiles:
                raise ValueError("Overlapping test roof " + r["id"])
            ids.add(r["id"])
            hashes.add(r["image"]["sha256"])
        if not rows:
            raise ValueError("Empty test cohort")
        tiles.update(r["tile"] for r in rows)
        groups[name] = rows
    return groups, archive, prior_drawings


def predict_all(groups, archive, prior_drawings):
    cv2.setNumThreads(1)
    cases = {}
    for name, rows in groups.items():
        cases[name] = {r["id"]: predict(r) for r in rows}
        print(name, len(rows), Counter(c["reason"] for c in cases[name].values()), flush=True)
    # Prior accepted cuts have priority. Other drawings can only yield a suggestion.
    archived = {}
    for row in archive:
        uid = row["id"]
        previous = prior_drawings[uid]
        if not previous.get("active") or previous.get("proposal"):
            continue
        graph = deepcopy(row["graph"])
        p = engine.review(graph, image(row), footprint(row["shape"]), row["g"])
        if graph != row["graph"]:
            raise ValueError("Mutated parent " + uid)
        if p:
            archived[uid] = p
    print(len(archived), "unscored archive suggestions", flush=True)
    predictions = dict(cases=cases, archive=archived)
    predictions["peers"] = second_views(groups, predictions)
    write(WORK / "predictions.json", predictions)
    return predictions


def measure(prediction, target, g):
    return dict(
        overlap=prediction.intersection(target).area / prediction.union(target).area,
        lost=target.difference(prediction).area * g * g,
        excess=prediction.difference(target).area * g * g,
    )


def grade(r, z, b):
    g = r["metresPerPixel"]
    if (
        z["id"] != r["id"]
        or z["tile"] != r["tile"]
        or z["photo"] != r["image"]["sha256"]
        or z["usage"] != "evaluation-only"
        or z["g"] != g
        or z["policy"] not in ("intact", "review", "separate")
    ):
        raise ValueError("Mismatched label " + r["id"])
    role = z["policy"]
    p = b["proposal"]
    base = footprint(b.get("baseline", r["eave"]))
    result = footprint(p["upper"]) if p else base
    if p:
        lower = footprint(p["lower"])
        if (
            not p.get("reviewOnly")
            or not result.is_valid
            or not lower.is_valid
            or result.intersection(lower).area * g * g > 1e-6
            or result.union(lower).symmetric_difference(base).area * g * g > 1e-6
        ):
            raise ValueError("Invalid partition " + r["id"])
    info = dict(
        role=role,
        dark=role == "separate" and z["light"]["darkExtension"],
        hips=len(z["folds"]["hip"]),
        reason=b["reason"],
        candidate=bool(b["candidates"]),
    )
    if role == "review":
        return dict(info, outcome="uncertain" if p else "unchanged")
    target = shape(z["levels"][0]["outline"])
    a = measure(base, target, g)
    c = measure(result, target, g) if p else a
    if not p:
        status = "unchanged"
    elif role == "intact":
        status = "intact cut"
    elif c["lost"] > a["lost"] + 1e-6:
        status = "upper loss"
    elif c["overlap"] <= a["overlap"] or c["excess"] >= a["excess"]:
        status = "no gain"
    else:
        status = "improved"
    return dict(info, before=a, after=c, outcome=status)


def aggregate(rows):
    stats = dict(
        n=len(rows),
        candidates=sum(s["candidate"] for s in rows),
        outcomes=dict(Counter(r["outcome"] for r in rows)),
    )
    graded = [r for r in rows if "before" in r]
    for key in ("before", "after"):
        if graded:
            stats[key] = dict(
                overlap=round(sum(r[key]["overlap"] for r in graded) / len(graded), 6),
                excessM2=round(sum(r[key]["excess"] for r in graded), 3),
                lostM2=round(sum(r[key]["lost"] for r in graded), 3),
            )
    return stats


def score(groups, report, *, unguarded=False):
    summary = {}
    results = {}
    for name, rows in groups.items():
        labels = (
            gate.OUT / "annotations.jsonl.gz"
            if name == "benchmark"
            else OUT / (name + "-labels.jsonl.gz")
        )
        truth = {z["id"]: z for z in gate.stream(labels)}
        predictions = report["cases"][name]
        if not truth.keys() == predictions.keys() == {r["id"] for r in rows}:
            raise ValueError("Mismatched population " + name)
        table = {}
        for r in rows:
            uid = r["id"]
            b = predictions[uid]
            if unguarded and "rejected" in b:
                b = dict(b, proposal=b["rejected"], reason="review")
            table[uid] = grade(r, truth[uid], b)
        results[name] = table
        vals = list(table.values())
        dark = [s for s in vals if s["dark"]]
        summary[name] = {
            "all": aggregate(vals),
            "dark": aggregate(dark),
            "darkFourHips": aggregate([s for s in dark if s["hips"] == 4]),
            "otherExtensions": aggregate(
                [s for s in vals if s["role"] == "separate" and not s["dark"]]
            ),
            "intact": aggregate([s for s in vals if s["role"] == "intact"]),
            "uncertain": aggregate([s for s in vals if s["role"] == "review"]),
        }
        if not unguarded:
            print(
                name,
                "outcomes",
                summary[name]["all"]["outcomes"],
                "dark",
                summary[name]["dark"]["outcomes"],
            )
    return dict(stats=results, summary=summary)


def second_views(groups, report):
    """Check for the same lower region in a registered second capture, without survey answers."""
    peers = {}
    for name in ("confirmation", "audit"):
        rows = groups[name]
        folders = {Path(r["image"]["path"]).parent for r in rows}
        meta = {q["id"]: q for folder in folders for q in read(folder / "inputs.json")}
        for r in rows:
            uid = r["id"]
            row = meta[uid]
            b = report["cases"][name][uid]
            if not (b["proposal"] or b.get("rejected")) or not row["pair"]["accepted"]:
                continue
            path = Path(r["image"]["path"]).with_name(uid + "-paired.png")
            source = dict(path=str(path), sha256=row["pair"]["sha256"])
            if row["photo"] != r["image"]["sha256"] or source["sha256"] == row["photo"]:
                raise ValueError("Wrong photo pair " + uid)
            other = predict(dict(r, image=source))
            a = footprint((b["proposal"] or b["rejected"])["lower"])
            q = other["proposal"]
            overlap = 0
            if q:
                lower = footprint(q["lower"])
                overlap = a.intersection(lower).area / a.union(lower).area
            peers[uid] = dict(
                source=source,
                reason=other["reason"],
                second=q,
                overlap=round(overlap, 6),
                agrees=overlap >= 0.5,
            )
    return peers


def snapshot(report):
    """Freeze each selected, rejected or inherited split, including every vertex."""
    groups = {}
    for name, rows in report["cases"].items():
        groups[name] = {
            uid: {k: v for k, v in b.items() if k in ("baseline", "proposal", "rejected", "reason")}
            for uid, b in rows.items()
            if b.get("baseline") or b["proposal"] or b.get("rejected")
        }
    stored = dict(cases=groups, archive=report["archive"], peers=report["peers"])
    return json.loads(json.dumps(stored, allow_nan=False))


def check_snapshot(got, expected):
    sets = {"archive": got["archive"], "peers": got["peers"], **got["cases"]}
    frozen = {"archive": expected["archive"], "peers": expected["peers"], **expected["cases"]}
    if sets.keys() != frozen.keys():
        raise ValueError("Different evaluation groups")
    for name, items in sets.items():
        wanted = frozen[name]
        for uid in items.keys() | wanted.keys():
            if items.get(uid) != wanted.get(uid):
                raise ValueError("Changed eave recommendation for " + name + " " + uid)


def blockers(results):
    return {
        uid: s["outcome"]
        for table in results["stats"].values()
        for uid, s in table.items()
        if s["outcome"] not in {"improved", "unchanged"}
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="Fail on unresolved or harmful review suggestions",
    )
    args = parser.parse_args()
    gate.verify(OUT / "lock.json", LOCK)
    lock = read(OUT / "lock.json")
    for filename, sha in lock["inputs"].items():
        gate.verify(OUT / filename, sha)
    path = engine.MODEL.with_suffix(".json")
    gate.verify(path, lock["card"])
    card, _ = engine.model()
    gate.verify(OUT / "additional.json", card["additional"])
    gate.verify(gate.OUT / "development" / "manifest.json", card["original"])
    start = digest(Path(engine.__file__))
    groups, archive, previous = inputs()
    proposals = predict_all(groups, archive, previous)
    # Load the references only after writing all predictions.
    report = score(groups, proposals)
    raw = score(groups, proposals, unguarded=True)
    held = blockers(report)
    write(WORK / "report.json", dict(**report, blocked=held, unguarded=raw["summary"]))
    if start != digest(Path(engine.__file__)):
        raise ValueError("Model changed mid-run")
    check_snapshot(snapshot(proposals), lock["predictions"])
    if report["summary"] != lock["summary"] or raw["summary"] != lock["unguarded"]:
        raise ValueError("Different eave scores. Inspect .run/eave-strips/report.json")
    print(
        "Review replay matched. Outstanding checks",
        dict(Counter(held.values())),
        "plus",
        len(proposals["archive"]),
        "unscored archive suggestions",
    )
    if args.require_clean and (held or proposals["archive"]):
        raise SystemExit("Check unresolved suggestions before using this model automatically")


if __name__ == "__main__":
    main()
