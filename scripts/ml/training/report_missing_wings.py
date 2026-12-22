"""Assemble the inspectable, offline comparison without updating accepted outlines."""

import csv
import json
import os
from collections import Counter

from shapely.geometry import Polygon

from .redraw_uncertain_roofs import REPORT, RUN
from .roof_redraw import LOCAL, OUT, digest, photo_path, read, source, write
from .roof_review_checks import agreement
from .train_redrawn_eaves import DRAWINGS


def diagnostic(prediction, base, label):
    """Use truth only here to explain skipped alternatives after scoring."""
    missing = Polygon(label["ring"], label.get("holes", [])).difference(
        Polygon(base["ring"], base.get("holes", []))
    )
    good = []
    for patch in prediction["proposals"]:
        p = Polygon(patch["points"])
        captured = p.intersection(missing).area
        if captured / p.area < 0.65:
            continue
        scale = prediction["g"] ** 2
        good.append(
            dict(**patch, inside=captured * scale, outside=max(0, p.area - captured) * scale)
        )
    return max(good, key=lambda z: z["inside"] - z["outside"], default=None)


def audit_agreement(rows, cases, proposals):
    """Assess the risk of accepting a proposal on the strength of two AI traces."""
    checked = []
    # These five overlays had another photo pass after seeing overlap deltas.
    # Exclude them along with drafts already exposed to reference outlines.
    rechecked = {169, 194, 224, 241, 311}
    for v in cases:
        k = v["id"]
        r = rows[k]
        if k not in proposals or v["retained"] or r.get("referenceSeen") or v["n"] in rechecked:
            continue
        a, b = r["annotations"][v["index"]], v["drawn"]
        if "low" in (a["confidence"], b["confidence"]) or "shared extent" in b["risks"]:
            continue
        common = Polygon(a["ring"]).intersection(Polygon(b["ring"]))
        supported = []
        for patch in proposals[k]["proposals"]:
            p = Polygon(patch["points"])
            if p.intersection(common).area >= 0.95 * p.area:
                supported.append(patch)
        checked.append(
            dict(
                n=v["n"],
                id=k,
                scope=r["scope"],
                diagnosticOnly=True,
                strongest=max(supported, key=lambda z: z["score"], default=None),
            )
        )
    write(REPORT / "agreement-check.json", checked)


def build():
    proposed = read(REPORT / "redraws.json")
    if proposed["source"] != digest(OUT / "current.json") or proposed["traces"] != digest(
        REPORT / "traces.txt"
    ):
        raise ValueError("Stale review")
    with (OUT / "register.csv").open() as f:
        titles = {int(r["number"]): r["title"] for r in csv.DictReader(f)}
    rows = {r["id"]: r for r in read(OUT / "current.json")["cases"]}
    labels = {q["id"]: q for q in read(LOCAL / "local-labels.json")}
    raw = read(DRAWINGS)
    draft = []
    models = []
    metrics = {}
    for v in proposed["cases"]:
        k, n = v["id"], v["n"]
        r = rows[k]
        previous = r["annotations"][v["index"]]
        trial = v["drawn"]
        a = Polygon(previous["ring"])
        b = Polygon(trial["ring"])
        if a.equals(b) != v["retained"]:
            raise ValueError("Trace status mismatch")
        src = RUN / v["src"]
        if digest(src) != v["context"]:
            raise ValueError("Aerial changed")
        d = dict(
            code=v["code"],
            title=titles[n],
            group="review",
            src=os.path.relpath(src, REPORT),
            size=v["size"],
            offset=v["offset"],
            before=previous["ring"],
            after=trial["ring"],
            comment=v["comment"],
            retained=v["retained"],
            confidence=trial["confidence"],
            grades=[e["confidence"] for e in trial["edges"]],
            parts=[p["ring"] for p in r.get("parts", []) if p.get("ring") and v["retained"]],
            risks=trial["risks"],
        )
        if k in labels:
            q = labels[k]
            truth = Polygon(q["ring"], q.get("holes", []))
            d.update(
                ref=q["ring"],
                refHoles=q.get("holes", []),
                scores=[agreement(p, truth, r["g"])["iou"] for p in (a, b)],
                evaluated=q["group"],
            )
        draft.append(d)
    for group in ["edited", "accepted"]:
        vals = [v["scores"] for v in draft if v.get("evaluated") == group]
        metrics[group] = dict(
            n=len(vals),
            better=sum(a < b for a, b in vals),
            worse=sum(a > b for a, b in vals),
            before=sum(a for a, _ in vals) / len(vals),
            after=sum(b for _, b in vals) / len(vals),
        )
    edges = Counter(level for r in draft for level in r["grades"])
    report = dict(
        n=len(draft),
        uniqueRecords=len({r["id"] for r in proposed["cases"]}),
        changed=sum(not r["retained"] for r in draft),
        confidence=dict(Counter(r["confidence"] for r in draft)),
        edges=dict(edges),
        flagged=sum("low" in r["grades"] for r in draft),
        referenceSeen=sum(bool(rows[r["id"]].get("referenceSeen")) for r in proposed["cases"]),
        comparison=metrics,
    )
    write(REPORT / "review-summary.json", report)
    print(report)
    inputs = {v["id"]: v for v in read(LOCAL / "local-inputs.json")}
    results = read(REPORT / "results.json")
    if digest(RUN / "local-frozen.json") != results["frozen"]:
        raise ValueError("Stale predictions")
    proposals = read(RUN / "local-frozen.json")["predictions"]
    audit_agreement(rows, proposed["cases"], proposals)
    for r in sorted(read(REPORT / "local.json"), key=lambda v: (not v["changed"], v["n"])):
        k, n = r["id"], r["n"]
        q = labels[k]
        a = raw[k]["after"]
        im, _ = source(dict(id=k, store="local", sha256=inputs[k]["image"]["sha256"]))
        note = "The model left this outline unchanged."
        if r["changed"]:
            note = f"The added {r['selected']['kind']} extends {r['after']['excessM2'] - r['before']['excessM2']:.2f} m² beyond the saved shape."
        elif r["scope"] == "accepted":
            note = "The saved control matches the starting model by design."
        elif r["bestAreaPrecision"] >= 0.65:
            note = "One or more proposals fell mostly inside missing roof area. None passed the automatic decision."
        models.append(
            dict(
                code=str(n) + ("b" if k not in rows else ""),
                title=titles[n] + (" · alternate crop" if k not in rows else ""),
                group=r["scope"],
                src=os.path.relpath(photo_path("local") / (k + ".png"), REPORT),
                offset=[0, 0],
                size=list(im.shape[1::-1]),
                before=a["ring"],
                holes=a.get("holes", []),
                after=r["ring"],
                ref=q["ring"],
                refHoles=q.get("holes", []),
                scores=[r["before"]["iou"], r["after"]["iou"]],
                comment=note,
                patch=r["selected"],
                skipped=diagnostic(proposals[k], a, q) if not r["changed"] else None,
                useful=r["bestAreaPrecision"] >= 0.65,
            )
        )
    write(
        REPORT / "skipped.json",
        [dict(code=r["code"], diagnosticOnly=True, **r["skipped"]) for r in models if r["skipped"]],
    )
    gallery = dict(draft=draft, models=models, summary=results["local"])
    (REPORT / "data.js").write_text(
        "const gallery = "
        + json.dumps(gallery, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + ";\n"
    )


if __name__ == "__main__":
    build()
