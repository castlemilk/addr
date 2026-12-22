"""Compare frozen visual traces with the eave-step replay and Fieldwork edits.

The native scene is used for review alone. Never update a model, label or scene.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from . import check_eave_steps as replay
from . import mooroolbark_vicmap_corpus as vic
from .audit_eave_steps import mismatch
from .backtest_shadow_eaves import verify
from .mooroolbark_eave_pairs import HISTORY
from .predict_shadow_eaves import read

OUT = Path("docs/mooroolbark-residential/eave-personal")
ROOT = replay.prior.prior.OUT
TRACES = "57c4969b649521b75eaf14ecd326065b3c985833dbf213bd28e25d74df218040"
SOURCE = "6cb534cdd16dab01b22baf949934e0a52a394b7d7501d9ceeb96218106729e47"
TITLES = {
    "163": "37A Swinburne Avenue",
    "123": "Unit 3, 63 Cambridge Road",
    "117": "Unit 5, 208 Hull Road",
    "121": "Unit 3, 51 Cambridge Road",
}


def check_trace(record):
    if record.get("holes") or len(record["ring"]) != len(record["edgeReview"]):
        raise ValueError("Incomplete review")
    if set(record["edgeReview"]) - {"supported", "unresolved"}:
        raise ValueError("Uninspected edge")
    poly = Polygon(record["ring"])
    if poly.is_empty or not poly.is_valid or poly.area <= 0:
        raise ValueError("Invalid trace")
    return poly


def frame_info(doc, row, ref):
    """Project local image points only from metadata. Never optimise against a label."""
    a = doc["metadata"]["addr"]
    uid = row["id"]
    sha = row["sourceFrame"]
    if (doc["id"], doc["revision"], a["sceneId"], a["crop"]["sourceImageSha256"]) != (
        uid,
        ref["revision"],
        row["scene"],
        sha,
    ):
        raise ValueError("Changed scene or reference")
    photo = Path("data/scenes") / row["scene"] / (sha + ".png")
    verify(photo, sha)
    f = vic.frame(row["scene"], a["base"]["modelSignature"], sha)
    off = np.array(row["bounds"][:2])
    grid = vic.world([[0, 0], [100, 0], [0, 100]], f) - off
    origin = grid[0]
    linear = (grid[1:] - origin).T / 100
    ann = next(z for z in doc["annotations"] if z["id"] == ref["annotation"])
    if ann["properties"]["addr"]["fieldworkReview"]["origin"] != "fieldwork-user-feedback":
        raise ValueError("Missing feedback provenance")
    mapped = [vic.world(r, f) - off for r in vic.norm_geometry(ann, a)]
    if not Polygon(mapped[0], mapped[1:]).equals_exact(replay.prior.footprint(ref), 0.00002):
        raise ValueError("Mismatched saved edit")
    # Source photographs can be larger than the initial chips.
    return dict(
        src="../../../" + str(photo),
        sha256=sha,
        size=[f["image_width"], f["image_height"]],
        matrix=[*linear.T.ravel().tolist(), *origin.tolist()],
    )


def score(p, ref, g):
    s = replay.prior.metric(ref, p, g)
    missed, extra = mismatch(ref, p, g)
    if (len(missed), len(extra)) != (s["misses"], s["extras"]):
        raise ValueError("Inconsistent pairing")
    return dict(
        **s,
        missedPoints=missed,
        extraPoints=extra,
        excess=p.difference(ref).area * g**2,
        omitted=ref.difference(p).area * g**2,
        ring=list(p.exterior.coords[:-1]),
        holes=[list(r.coords[:-1]) for r in p.interiors],
    )


def aggregate(rows, variant):
    def collect(which):
        items = [r[which] for r in rows]
        return dict(
            meanIoU=float(np.mean([s["iou"] for s in items])),
            **{
                m: sum(s[m] for s in items)
                for m in ["misses", "extras", "hits", "marked", "excess", "omitted"]
            },
        )

    a = collect("model")
    b = collect(variant)
    return dict(
        count=len(rows),
        model=a,
        trace=b,
        traceWins=sum(r[variant]["iou"] > r["model"]["iou"] for r in rows),
        deltaPoints=100 * (b["meanIoU"] - a["meanIoU"]),
    )


def group_ids():
    verify(OUT / "traces.json", TRACES)
    verify(OUT / "source-traces.json", SOURCE)
    vicmap = read(OUT / "traces.json")
    original = read(OUT / "source-traces.json")
    for obj in [vicmap, original]:
        if not obj["reviewOnly"] or obj["trainingEligible"] or obj["humanReviewed"]:
            raise ValueError("Invalid review provenance")
    first = {q["id"]: q for q in vicmap["items"]}
    with (replay.OUT / "local.csv").open() as f:
        frozen = {r["id"]: r for r in csv.DictReader(f) if r["group"] == "edited"}
    benchmark = {
        k: ("changed" if r["changed"] == "True" else "lost")
        for k, r in frozen.items()
        if r["changed"] == "True" or int(r["lost_after_detection"] or 0)
    }
    if {k: q["group"] for k, q in first.items()} != benchmark:
        raise ValueError("Different initial comparison")
    candidates = {k for k in frozen if "-corner-" in k} - first.keys()
    extra = sorted(
        candidates,
        key=lambda k: hashlib.sha256(("addr-personal-source-audit-v1/" + k).encode()).hexdigest(),
    )[:5]
    selected = list(first) + extra
    frames = original["items"]
    if [k.split("-")[-2] for k in selected] != [q["n"] for q in frames]:
        raise ValueError("Different review sample")
    return first, dict(zip(selected, frames, strict=True)), frozen


def compare():
    first, selected, roster = group_ids()
    manifest = read(ROOT / "local.json")
    for k, path in (
        ("history", HISTORY),
        ("inputs", ROOT / "local-inputs.json"),
        ("labels", ROOT / "local-labels.json"),
    ):
        verify(path, manifest[k])
    verify(replay.OUT / "lock.json", replay.LOCK)
    decisions = read(replay.OUT / "lock.json")["decisions"]["local"]
    local = read(replay.WORK / "local-drawings.json")
    labels = replay.prior.labels("local")
    inputs = {r["id"]: r for r in read(ROOT / "local-inputs.json")}
    history = read(HISTORY)
    docs = {
        c["id"]: c["document"]
        for c in history["changes"]
        if c["id"] in selected and "document" in c
    }
    results = []
    for k, q in selected.items():
        doc = docs[k]
        ref = labels[k]
        n = q["n"]
        row = inputs[k]
        g = row["metresPerPixel"]
        if (
            decisions[k] != replay.prior.signature(local[k])
            or ref["photo"] != row["image"]["sha256"]
        ):
            raise ValueError("Model or chip changed")
        truth = replay.prior.footprint(ref)
        model = replay.prior.footprint(local[k]["after"])
        base = check_trace(q)
        name = doc["title"].split(" · ")[3]
        if name.startswith(("mooroolbark-", "win-")):
            name = "Corner " + n
        w, h = np.array(row["bounds"][2:]) - row["bounds"][:2]
        rec = dict(
            n=n,
            id=k,
            group=q["group"],
            name=TITLES.get(n, name),
            revision=doc["revision"],
            annotation=ref["annotation"],
            status=ref["status"],
            link=roster[k]["fieldwork"],
            scene=row["scene"],
            source=frame_info(doc, row, ref),
            size=[int(w), int(h)],
            metresPerPixel=g,
            model=score(model, truth, g),
            manual=score(base, truth, g),
            truth=dict(ring=ref["ring"], holes=ref["holes"]),
            note=q["note"],
            unresolved=[i for i, s in enumerate(q["edgeReview"]) if s == "unresolved"],
        )
        rec["manual"]["vsModel"] = replay.prior.metric(model, base, g)["iou"]
        if k in first:
            v = first[k]
            img = ROOT / "photos" / (k + ".png")
            verify(img, v["sha256"])
            if ref["photo"] != v["sha256"] or rec["size"] != v["size"] or v["group"] != q["group"]:
                raise ValueError("Wrong aerial")
            alt = check_trace(v)
            rec["vicmap"] = score(alt, truth, g)
            rec["vicmap"]["vsModel"] = replay.prior.metric(model, alt, g)["iou"]
            rec["vicmapNote"] = v["evidence"] + " " + v["limit"]
            rec["chip"] = dict(
                src="../eave-choice/photos/" + img.name,
                sha256=v["sha256"],
                size=v["size"],
                matrix=[1, 0, 0, 1, 0, 0],
            )
        results.append(rec)
    return results


def main():
    cases = compare()
    groups = {g: [r for r in cases if r["group"] == g] for g in ("changed", "lost", "extra")}
    stats = {
        g: {v: aggregate(rows, v) for v in (("manual",) if g == "extra" else ("manual", "vicmap"))}
        for g, rows in groups.items()
    }
    data = dict(stats=stats, cases=cases)
    (OUT / "review.js").write_text(
        "const reviewData = " + json.dumps(data, allow_nan=False, separators=(",", ":")) + ";\n"
    )
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    rows = []
    for r in cases:
        for key in ("model", "manual", "vicmap"):
            if key not in r:
                continue
            a = r[key]
            rows.append(
                dict(
                    item=r["id"],
                    name=r["name"],
                    group=r["group"],
                    drawing=key,
                    reference_revision=r["revision"],
                    annotation=r["annotation"],
                    status=r["status"],
                    overlap_pct=round(a["iou"] * 100, 4),
                    overlap_with_model_pct=round(a["vsModel"] * 100, 4) if "vsModel" in a else "",
                    misses=a["misses"],
                    extras=a["extras"],
                    marked=a["marked"],
                    excess_m2=round(a["excess"], 4),
                    omitted_m2=round(a["omitted"], 4),
                    link=r["link"],
                )
            )
    with (OUT / "measurements.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(cases), "roofs", len(rows), "drawings")


if __name__ == "__main__":
    main()
