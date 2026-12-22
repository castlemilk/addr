"""Make an offline, reference-separated viewer and experiment ledger."""

import csv
import json
import os
import re
import shutil

import numpy as np
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon

from .roof_redraw import (
    BASE,
    DATA,
    LOCAL,
    OUT,
    WORK,
    digest,
    photo_path,
    read,
    vic,
    write,
)
from .roof_review_checks import compare, footprint, save_checks, save_screen, screen_corners


def review_attachments(row, extra, ring):
    """Keep secondary covers outside the main footprint, including on replay."""
    parts = extra.get("parts", [])
    if extra["sourceSha256"] != row["sha256"] or any(p["trainingEligible"] for p in parts):
        raise ValueError("Inferred geometry must stay with its review source")
    roof = Polygon(ring)
    covers = []
    for part in parts:
        if part.get("role") != "attachment":
            continue
        points = part["ring"]
        shape = Polygon(points)
        i = part["edge"]
        eave = LineString([ring[i], ring[(i + 1) % len(ring)]])
        seam = LineString([points[0], points[-1]])
        if not shape.is_valid or not eave.buffer(1e-5).covers(seam):
            raise ValueError("Cover must meet the reviewed eave")
        if roof.intersection(shape).area > 1e-6 or any(
            shape.intersection(Polygon(c["ring"])).area > 1e-6 for c in covers
        ):
            raise ValueError("Cover overlaps the roof or another cover")
        covers.append(part)
    return covers


def export():
    raw = read(DATA / "annotations.json")
    alignment = {s["id"]: s for s in read(OUT / "alignment.json")["individual"]}
    anchors = {
        r["id"]: r
        for r in read(LOCAL / "local-labels.json")
        + read(BASE / "eave-returns/adjacent-labels.json")
    }
    frozen = read(WORK.parent / "eave-steps/local-drawings.json")
    trial = read(WORK / "candidate-detail.json")
    roles = read(OUT / "detail/roles.json")
    metrics = {r["id"]: r for r in read(OUT / "detail/per-roof.json")}
    zoom = read(DATA / "detail.json")
    follow = read(DATA / "review.json")
    weights = read(OUT / "detail/ranker.json")
    items, _ = vic.history_items(None)
    checks = []
    display = []
    ledger = []
    current = []
    for r in raw["cases"]:
        n = r["n"]
        k = r["id"]
        item = items.get(r["item"], {})
        title = r["address"] or item.get("title", "").split(" · ")[0] or r["scene"]
        if title.endswith(" MOOROOLBARK 3138"):
            title = re.sub(
                r"[A-Z]{2,}", lambda q: q.group().title(), title.split(" MOOROOLBARK")[0]
            )
        if n == 261:
            title = "24 Cambridge Road"
        extra = follow.get(str(n), {})
        ctx = extra.get("context", r.get("context"))
        path = (
            WORK / "chips" / (ctx["id"] + ".png")
            if ctx
            else photo_path(r["store"]) / (r["id"] + ".png")
        )
        if digest(path) != (ctx["chipSha256"] if ctx else r["sha256"]):
            raise ValueError(k)
        b = ctx["bounds"] if ctx else r["bounds"]
        offset = np.subtract(r["bounds"][:2], b[:2])
        size = np.subtract(b[2:], b[:2])
        before = r["annotations"]
        final = [extra["annotation"]] if "annotation" in extra else before
        if str(n) in zoom:
            final = zoom[str(n)]["annotations"]
        if extra and roles[k] == "fit":
            raise ValueError("Post-reference example in fit")
        score = metrics.get(k, {})
        truth = anchors.get(k)
        proposal = frozen[k]["after"] if k in frozen else None

        def paths(q):
            return [q["ring"], *q.get("holes", [])] if q else []

        matched = None
        if truth and final:
            ai = Polygon(final[0]["ring"])
            ref = Polygon(truth["ring"], truth.get("holes", []))
            matched = round(ai.intersection(ref).area / ai.union(ref).area, 6)
        if k in alignment and final:
            dx, dy = alignment[k]["dx"], alignment[k]["dy"]
            z = translate(ref, dx, dy)
            alignment[k]["reviewedOverlap"] = ai.intersection(z).area / ai.union(z).area
        trained = weights["used"].get(k, [])
        risks = sorted({v for a in final for v in a["risks"]})
        url = (
            "https://fieldwork-annotations.ben-ebsworth.workers.dev/?project="
            + item["projectId"]
            + "&item="
            + r["item"]
            if item
            else ""
        )
        view = dict(
            n=n,
            alignment=alignment.get(k),
            key=k,
            title=title,
            url=url,
            scope=r["scope"],
            img=os.path.relpath(path, OUT),
            size=size.tolist(),
            offset=offset.tolist(),
            final=final,
            first=before if "annotation" in extra or str(n) in zoom else [],
            detailed=str(n) in zoom,
            ref=paths(truth),
            model=paths(proposal),
            candidate=([trial[k], *proposal.get("holes", [])] if proposal else []),
            role=roles[k],
            trained=trained,
            confidence=final[0]["confidence"] if final else "unassigned",
            grade=matched,
            initial=score.get("visual"),
            base=score.get("model"),
            trial=score.get("trial"),
            notes=extra.get("reason", r.get("reason", "")),
            category=r.get("category", ""),
            risks=risks,
            reviewed=bool(extra),
        )
        if "priorReview" in extra:
            view["priorReview"] = extra["priorReview"]
            view["covers"] = review_attachments(r, extra, final[0]["ring"])
        followup = extra.get("batch") == "canopy-followup"
        view["followup"] = followup
        if followup:
            if (
                extra["revision"] != r["revision"]
                or extra["id"] != k
                or extra["contextSha256"] != ctx["chipSha256"]
                or extra["sourceFrame"] != r["frame"]
                or r["scope"] != "unlabelled-address"
                or truth
                or extra["referenceSeen"]
                or not extra["reviewOnly"]
                or extra["trainingEligible"]
                or extra["priorReview"] != before[0]
            ):
                raise ValueError(f"Invalid second aerial recheck: {k}")
        if extra.get("batch") == "canopy-and-covers":
            if (
                extra["revision"] != r["revision"]
                or extra["id"] != k
                or extra["contextSha256"] != ctx["chipSha256"]
                or extra["sourceFrame"] != r["frame"]
                or roles[k] != "evaluation"
                or not truth
                or not extra["reviewOnly"]
                or extra["trainingEligible"]
            ):
                raise ValueError(f"Review binding changed: {k}")
            proposed = extra.get("option", extra)
            covers = review_attachments(
                r, {**extra, "parts": proposed["parts"]}, proposed["annotation"]["ring"]
            )
            changed = extra["decision"] == "revised"
            if changed != ("option" not in extra) or (
                changed and extra["priorReview"] != before[0]
            ):
                raise ValueError("Review decision and current polygon disagree")
            bounds = footprint(r, item["metadata"]["addr"])
            check = compare(r, ref, proposed["annotation"], covers, bounds, changed)
            checks.append(check)
            view["check"] = check
            if not changed:
                view["option"] = proposed
        display.append(view)
        copy = dict(
            r,
            annotations=final,
            passType="second aerial review"
            if followup
            else "larger crop"
            if str(n) in zoom
            else "reference seen"
            if "annotation" in extra
            else "first pass",
            referenceSeen=extra.get("referenceSeen", bool(extra)),
            experimentRole=roles[k],
            fitEdges=trained,
            notes=view["notes"],
            parts=extra.get("parts", []),
        )
        if ctx:
            copy["context"] = ctx
        view["flags"] = screen_corners(
            copy, before if followup else final, ref if truth and final else None
        )
        current.append(copy)
        ledger.append(
            dict(
                number=n,
                title=title,
                id=k,
                scope=r["scope"],
                outlines=len(final),
                initial_confidence=before[0]["confidence"] if before else "",
                current_confidence=view["confidence"],
                rechecked=bool(extra),
                risks=", ".join(risks),
                role=roles[k],
                fit_edges=len(trained),
                model_iou=score.get("model"),
                initial_iou=score.get("visual"),
                current_iou=matched,
                trial_iou=score.get("trial"),
                notes=view["notes"],
                detail_pass=str(n) in zoom,
                fieldwork=url,
                source_sha256=r["sha256"],
            )
        )
    write(
        OUT / "current.json",
        dict(
            raw,
            cases=current,
            previous=digest(DATA / "annotations.json"),
            detail=digest(DATA / "detail.json"),
            review=digest(DATA / "review.json"),
            experiment=digest(OUT / "detail/ranker.json"),
        ),
    )
    with (OUT / "register.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ledger[0]))
        w.writeheader()
        w.writerows(ledger)
    (OUT / "review.js").write_text(
        "const roofs = "
        + json.dumps(display, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    save_checks(checks)
    save_screen(display)
    confidence_audit(raw["cases"], anchors)
    for name in ("placements.json", "annotations.json", "review.json", "detail.json"):
        shutil.copyfile(DATA / name, OUT / name)


def confidence_audit(rows, anchors):
    """Keep first-pass ratings fixed. Measure length against saved eaves independently."""
    evidence = []
    for r in rows:
        if r["scope"] != "edited":
            continue
        q = anchors[r["id"]]
        truth = Polygon(q["ring"], q["holes"]).boundary
        near = truth.buffer(0.25 / r["g"])
        for ann in r["annotations"]:
            ps = ann["ring"]
            for e in ann["edges"]:
                i = e["start"]
                line = LineString([ps[i], ps[(i + 1) % len(ps)]])
                evidence.append(
                    dict(
                        id=r["id"],
                        edge=i,
                        confidence=e["confidence"],
                        metres=line.length * r["g"],
                        near=line.intersection(near).length * r["g"],
                    )
                )
    summary = {}
    for grade in ["high", "medium", "low"]:
        group = [e for e in evidence if e["confidence"] == grade]
        metres = sum(e["metres"] for e in group)
        total = sum(e["near"] for e in group)
        summary[grade] = dict(
            edges=len(group), metres=metres, within25cm=total, fraction=total / metres
        )
    write(OUT / "confidence.json", dict(firstPass=True, summary=summary, edges=evidence))


if __name__ == "__main__":
    export()
