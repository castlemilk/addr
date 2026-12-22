"""Offline, native-frame comparison of local outlines and surveyed surface assignments."""

import hashlib
import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon

from . import gallery_eave_layers as base
from . import gate_eave_height as guard
from . import judge_eave_height as judge
from .reserve_eave_height import OLD, OUT, PRIOR, WORK, digest, prior, read, save

NOTES = {
    308: (
        "22 Cambridge Road · Rear cover",
        "The first contour and the aerial support another 1.89 m under the tree. This recovers 6.90 m². The largest remaining gap is at the right side of the main roof. The height of the rear panel is unresolved.",
    ),
    232: (
        "232 · Cream roof beside the car park",
        "One supported side continues past the old stop. The estimate extends by one roof width (5.59 m). The aerial suggests a farther stop, and the human edit ends inside the cream band. Select Alternative to compare the full run.",
    ),
    211: (
        "211 · Corner under foliage",
        "The two long eaves now meet behind the tree. This recovers 3.07 m² of roof and adds 0.48 m² outside the edit. The corner is inferred.",
    ),
    244: (
        "244 · Corner beside the adjoining roof",
        "Only the upper-left corner was restored. The rest of the boundary stays fixed, including the narrow strip between the roofs.",
    ),
    227: (
        "227 · Earlier assembly",
        "The existing outline and the saved surface boundaries were protected.",
    ),
    238: ("238 · Garage", "The earlier garage correction is unchanged."),
}


def photo(p, sha):
    info = base.photo(p, sha)
    return dict(**{k: info[k] for k in ("w", "h")}, src=os.path.relpath(p, OUT))


def local():
    packet = read(OUT / "packet.json")
    out = OUT / "blind.json"
    rows = read(out if out.exists() else WORK / "reader.json")
    if {s["code"] for s in rows} != set(packet) or len(rows) != len(packet):
        raise ValueError("Incomplete blind review")
    save(out, rows)
    readers = {packet[r["code"]]["code"]: r for r in rows}
    ids = {z["code"]: z for z in read(PRIOR / "extent.json")["audit"]}
    frames = read(prior.archive.parts.PREV / "predictions.json")["rows"]
    wide = read(OLD / "wide.json")["id"]
    data = read(judge.trial.LOCAL)
    refs = prior.score.local_targets()
    scores = read(judge.trial.score.REPORT)["local"]
    for r, (_, y, t), score in zip(data, refs, scores, strict=True):
        k = r["code"]
        if k != score["code"] or t["code"] != k:
            raise ValueError("Wrong case")
        n = ids[k]["number"]
        path = prior.original(r, frames, wide)
        blind = readers.get(k)
        if blind:
            with Image.open(path) as im:
                sha = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            if sha != blind["sha"] or sha != packet[blind["code"]]["rgb"]:
                raise ValueError("Reader frame mismatch")
        v = score["values"]
        q = Polygon(r.get("full", r["before"]), r["holes"])
        p = Polygon(r["before"], r["holes"])
        changed = "full" in r
        note = (
            "The accepted outline is unchanged."
            if t["group"] == "accepted"
            else "The evidence did not support a change to this footprint."
        )
        title, note = NOTES.get(
            n, (f"{n} · {ids[k]['title']}" if n else "Additional review record", note)
        )
        status = "Within 35 cm" if v["after"]["maxM"] <= 0.35 else "Needs review"
        if t["group"] == "accepted":
            status = "Unchanged control"
        alt = None
        if r.get("detail", {}).get("long"):
            status = "Estimated end"
            alt = dict(
                rings=[r["detail"]["long"]],
                score=v["long"],
                note="The aerial suggests a stop 10.8 m beyond the earlier end. This runs past the edit and puts 54.22 m² outside it. The line remains a review proposal.",
            )
        joins = None
        if r["route"] in ("bounded run", "supported run"):
            # The old boundary intersecting the new area is the former stop.
            section = q.difference(p)
            parts = p.boundary.intersection(section.buffer(-0.001).buffer(0.002))
            lines = (
                [parts] if parts.geom_type == "LineString" else list(getattr(parts, "geoms", []))
            )
            joins = [
                list(z.coords)
                for z in lines
                if z.geom_type == "LineString" and z.length * r["g"] > 0.4
            ]
        yield dict(
            uid=str(n or k),
            title=title,
            note=note,
            status=status,
            alert=v["after"]["maxM"] > 0.35,
            before=v["before"],
            after=v["after"],
            old=base.rings(p),
            now=base.rings(q),
            ref=base.rings(y),
            refName="Human edit" if t["group"] == "edited" else "Accepted outline",
            blind=blind,
            draft=alt,
            changed=changed,
            joins=joins or None,
            gap=base.worst_gap(q, y, v["after"], r["g"]),
            **photo(path, r["sha"]),
        )


def examples():
    fd = read(judge.trial.PRED)
    metrics = read(judge.DETAIL)
    initial = read(judge.trial.first.batch.FORECAST)
    initial["cities"] = fd["initial"]
    tested = read(judge.trial.assess.CASES)
    tested["cities"] = metrics["levels"]["citiesFirst"]
    for group, forecasts in fd["levels"].items():
        scores = {v["code"]: v for v in metrics["levels"][group]}
        alt_scores = {v["code"]: v["values"]["after"] for v in tested[group]}
        for r, a, ex in zip(forecasts, initial[group], judge.targets(group), strict=True):
            k = r["code"]
            idx = k[3:11]
            if k not in scores:
                continue
            m = scores[k]["values"]
            first = alt_scores[k]
            if not any(t["split"] for t in (*m.values(), first)):
                continue
            x = ex["input"]
            top, full = prior.score.fit.truth(ex)
            p = Polygon(x["eave"]["ring"], x["eave"]["holes"])

            def high(z, p=p):
                return prior.pieces(
                    p,
                    {
                        **z,
                        "status": "split"
                        if z.get("route") == "split" or z.get("status") == "split"
                        else "review",
                    },
                )[0]

            b = high(r["before"])
            q = high(r["after"])
            other = high(a["after"])
            alt = None
            if not other.equals(q):
                alt = dict(
                    rings=base.rings(other),
                    score=first,
                    note="Initial level model before requiring evidence at both ends. The surveyed upper surface is shown in yellow.",
                )
            status = "Level confirmed" if m["after"]["found"] else "Partial split"
            note = "The metric compares the upper surface. The lower surface stays inside the full footprint."
            if m["after"]["wrong"]:
                status = "Wrong level"
                note = f"The model assigned {m['after']['outside']:.2f} m² to a lower level outside the surveyed lower surface. The full footprint remains intact."
            elif idx == "40E02634":
                status = "Dark wing retained"
                note = "A long dark arm looked like a lower level. The step signal faded when sampled one pixel away. The survey puts this wing on the main level."
            elif m["before"]["found"] and not m["after"]["split"]:
                status = "Real step lost"
                note = f"The earlier outline separated {m['before']['covered']:.2f} m² of the lower roof. The trial assigned it back to the upper roof in deep shade. Both outlines keep the same footprint."
            elif not m["after"]["split"]:
                status = "Split held"
                note = "The trial withheld a proposed split. " + (
                    "This missed a real lower section."
                    if scores[k]["policy"] == "separate"
                    else "The survey confirms one level."
                )
            elif m["after"]["found"]:
                note = f"The split accounts for {m['after']['covered']:.2f} m² of the surveyed lower level. The outer footprint stays intact."
            title = ex["reference"]["town"] or "Tile " + x["tile"]
            yield dict(
                uid=idx,
                title=f"{title} · {idx}",
                status=status,
                alert=status in ("Wrong level", "Split held", "Real step lost"),
                note=note,
                level=True,
                old=base.rings(b),
                now=base.rings(q),
                ref=base.rings(top),
                refName="Surveyed upper roof",
                draft=alt,
                changed=not b.equals(q),
                before=m["before"],
                after=m["after"],
                **photo(Path(x["image"]["path"]), r["sha"]),
            )


def matched_dark():
    # Routing can remove the dark flag. Freeze membership before the new decision.
    first = read(judge.trial.assess.CASES)
    final = read(judge.DETAIL)["levels"]
    first["cities"] = final["citiesFirst"]
    results = {}
    for name, groups in {
        "replay": prior.SETS + prior.REPLAY,
        "other": tuple(judge.trial.GROUPS),
        "cities": ("cities",),
    }.items():
        early, late = [], []
        for group in groups:
            for a, b in zip(first[group], final[group], strict=True):
                if a["code"] != b["code"] or a["values"]["before"] != b["values"]["before"]:
                    raise ValueError("Mismatched dark cohort")
                if a["dark"]:
                    early.append(a)
                    late.append(b)
        results[name] = dict(
            originalCheck=judge.trial.assess.stats(early),
            guardedCheck=judge.trial.assess.stats(late),
            roster=[r["code"] for r in late],
            changed=[r for r in late if r["values"]["before"] != r["values"]["after"]],
        )
    return results


def main():
    if digest(judge.REPORT) != guard.PIN or judge.trial.signature() != read(judge.trial.LOCK):
        raise ValueError("Wrong comparison")
    if (
        digest(judge.DETAIL) != read(judge.REPORT)["details"]
        or digest(judge.trial.assess.CASES) != read(judge.trial.assess.REPORT)["records"]
    ):
        raise ValueError("Changed case details")
    save(OUT / "matched-dark.json", dict(report=guard.PIN, groups=matched_dark()))
    local_rows = list(local())
    extra = list(examples())
    order = ["308", "232", "211", "244", "40E02634", "25E90555", "6BB87CA9", "227", "238"]
    rows = sorted(
        local_rows + extra,
        key=lambda v: (
            order.index(v["uid"]) if v["uid"] in order else len(order),
            v["status"] != "Wrong level",
            not v["changed"],
            -v["after"]["maxM"],
        ),
    )
    if len(set(r["uid"] for r in rows)) != len(rows):
        raise ValueError("ID collision")
    root = Path(base.__file__).parent
    css = (root / "show_eave_ownership.html").read_text().split("<style>")[1].split("</style>")[0]
    template = (
        (root / "show_eave_layers.html")
        .read_text()
        .replace("First pass", "Alternative")
        .replace("Full footprint", "Earlier upper roof")
        .replace("Earlier edge at join", "Previous edge")
    )
    summary = f"48 of 56 edits remain outside 35 cm, down from 50. All 134 controls stayed unchanged. The {len(extra)} survey examples show upper roofs separately."
    output = (
        template.replace("__STYLES__", css)
        .replace("__RESULTS__", summary)
        .replace(
            "__ROWS__",
            json.dumps(rows, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace(
                "</", "<\\/"
            ),
        )
    )
    (OUT / "index.html").write_text(output)
    print(len(rows), [v["uid"] for v in rows if v.get("level") and v["changed"]][:12])


if __name__ == "__main__":
    main()
