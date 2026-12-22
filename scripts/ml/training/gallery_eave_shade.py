"""Inspect fixed local and survey results. Participant traces never influence a prediction."""

import hashlib
import json
import os
from pathlib import Path

from PIL import Image
from shapely import Polygon
from shapely.geometry import shape

from . import export_eave_shade as finish
from . import gallery_eave_layers as ui
from . import gate_eave_shade as gate
from .reserve_eave_shade import OUT, WORK, archive, digest, read, save

judge = gate.judge
run = judge.run


def readers():
    originals = read(OUT / "packet.json")
    path = OUT / "blind.json"
    blind = read(path if path.exists() else WORK / "reader.json")
    if len(blind) != len(originals) or {r["code"] for r in blind} != set(originals):
        raise ValueError("Incomplete read")
    result = {}
    for r in blind:
        s = originals[r["code"]]
        with Image.open(s["src"]) as im:
            if (
                list(im.size) != s["size"]
                or hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() != r["sha"]
                or r["sha"] != s["rgb"]
            ):
                raise ValueError("Unbound read")
        result[s["code"]] = r
    save(path, blind)
    return result


def photo(src, r, blind):
    size = ui.photo(src, r["sha"])
    return dict(
        w=size["w"], h=size["h"], src=os.path.relpath(src, OUT), blind=blind.get(r["code"])
    )


def local(blind, metrics):
    info = {r["code"]: r for r in read(archive.PRIOR / "extent.json")["audit"]}
    frames = read(archive.prior.archive.parts.PREV / "predictions.json")["rows"]
    wide = read(archive.OLD / "wide.json")["id"]
    for r, (_, y, label), m in zip(
        read(run.LOCAL), archive.prior.score.local_targets(), metrics["local"], strict=True
    ):
        k = r["code"]
        if label["code"] != k or m["code"] != k:
            raise ValueError("Reference mismatch")
        f = run.original(r, frames, wide)
        n = info[k]["number"]
        title = f"{n} · {info[k]['title']}" if n else "Additional local review"
        p = Polygon(r["before"], r["holes"])
        q = Polygon(r["after"], r["holes"])
        v = m["values"]
        alert = v["after"]["maxM"] > 0.35
        status = "Check gap" if alert else "Within 35 cm"
        note = "The previous outline was retained."
        draft = None
        if m["group"] == "accepted":
            status = "Unchanged control"
        if m["frame"] != "local":
            note = "The photo registration needs a check. The model left the earlier outline in place."
        if n == 228:
            title = "228 · Recess beside the courtyard"
            note = "Both new edges have stronger contrast. Cutting back the corner removes 2.70 m² of excess and 0.12 m² inside the human edit. The remaining gap is close to the 35 cm limit."
        if n == 308:
            note = "The earlier correction under the tree is unchanged. The right return of the main roof still differs from the saved edit."
        if n == 232:
            note = "Both versions keep the earlier provisional stop on the cream strip. Its physical endpoint remains unclear."
        if r.get("draft"):
            status = "Review only"
            note = "The pavement and roof have similar brightness. The model withheld the corner cut. Select Alternative to compare the draft with the edit."
            draft = dict(
                rings=[r["draft"]],
                score=v["guide"],
                note="The draft agrees closely with the edit. The exterior score of 0.15 did not reach 0.70, so this gain is excluded from the result.",
            )
        yield dict(
            uid=str(n or k),
            title=title,
            old=ui.rings(p),
            now=ui.rings(q),
            ref=ui.rings(y),
            refName="Human edit" if m["group"] == "edited" else "Accepted outline",
            changed=m["changed"],
            draft=draft,
            before=v["before"],
            after=v["after"],
            status=status,
            note=note,
            alert=alert,
            gap=ui.worst_gap(q, y, v["after"], r["g"]),
            **photo(f, r, blind),
        )


def surveys(blind, details):
    if (
        read(finish.REPORT)["lock"] != digest(finish.LOCK)
        or digest(finish.FILE) != read(finish.LOCK)[str(finish.FILE)]
    ):
        raise ValueError("Wrong export")
    saved = read(finish.FILE)
    adjustments = read(finish.REPORT)["changes"]
    challenge = {(r["code"], r["kind"]): r for r in details["challenge"]}
    risks = {r["code"]: r for r in read(run.RISK) if r["route"] == "open return"}
    for group, rows in read(run.LEVELS).items():
        cases = {v["code"]: v for v in details["scores"][group]}
        for r, s in zip(rows, judge.targets(group), strict=True):
            code = r["code"]
            uid = code[3:11]
            focus = code in blind or uid in ("6BB87CA9", "40E02634", "010E2B45")
            extra = group == "additional" and code in risks
            if not (focus or extra or code in saved or r["before"] != r["after"]):
                continue
            x, y = s["input"], s["reference"]
            if x["id"] != code:
                raise ValueError("Wrong roof")
            tag = y.get("town") or x["tile"]
            top, full = archive.prior.score.fit.truth(s)
            src = Path(x["image"]["path"])
            if extra:
                t = risks[code]
                ans = challenge.get((code, t["kind"]))
                v = ans["values"] if ans else {}
                wrong = bool(ans and v["after"]["falseCut"])
                yield dict(
                    uid="stress-" + uid,
                    title=f"{tag} · {uid} · Simulated corner",
                    status="Bad cut" if wrong else "Restored recess" if ans else "Unscored",
                    alert=wrong or not ans,
                    old=[t["before"]],
                    now=[t["after"]],
                    changed=True,
                    ref=ui.rings(full) if ans else [],
                    refName="Survey footprint" if ans else "Original aerial",
                    before=v.get("before"),
                    after=v.get("after"),
                    note="The test fed a misleading recess to an intact roof."
                    if t["kind"] == "intact"
                    else "The test filled a real recess in the starting geometry. The original photo stayed unchanged.",
                    stress=True,
                    **photo(src, r, blind),
                )
                if r["before"] == r["after"] and not focus and code not in saved:
                    continue
            p = Polygon(x["eave"]["ring"], x["eave"]["holes"])

            def pair(a, p=p):
                return archive.prior.pieces(
                    p, {**a, "status": "split" if a["route"] == "split" else "review"}
                )

            a, b = pair(r["before"])
            c, d = pair(r["after"])
            number_fix = False
            if code in saved:
                uc, lc = shape(saved[code]["upper"]), shape(saved[code]["lower"])
                number_fix = uc.hausdorff_distance(c) > 1e-5 or lc.hausdorff_distance(d) > 1e-5
                if (
                    r["before"] == r["after"]
                    and not focus
                    and not number_fix
                    and code not in adjustments
                ):
                    continue
                c, d = uc, lc
            scored = code in cases
            v = cases[code]["values"] if scored else {}
            after = v.get("after")
            changed = r["before"] != r["after"] or number_fix
            if code in adjustments:
                after = dict(after, maxM=adjustments[code]["now"])
            note = "The exterior outline stays fixed. Scores compare the upper surface."
            status = "Unchanged"
            alert = False
            if not scored:
                alert = True
                status = "Unscored"
                note = "The archive marks this case for review. The proposed level is unverified and excluded from the figures."
            elif after["wrong"]:
                alert = True
                status = "Wrong split"
                note = f"The trial assigns {after['outside']:.2f} m² outside the surveyed lower roof to a different level. The outer outline stays the same."
            elif r["before"] == r["after"] and number_fix:
                status = "Reversal removed"
                note = "The level assignment stayed the same. The exported outline no longer doubles back on itself."
            elif changed:
                status = "Lower roof recovered" if after["found"] else "Partial split"
                note = f"The new partition matches {after['covered']:.2f} m² of the lower roof. The exterior stays fixed."
            elif uid == "40E02634":
                status = "Dark wing retained"
                note = "The dark wing continues sideways well beyond the join. The survey supports one continuous level."
            if uid == "25E90555":
                note = "The lower section matches 69.29 m² of the survey. It extends 0.20 m² beyond the surveyed lower roof. Removing a doubled-back edge reveals a 0.52 m gap at the right end of the join."
            if uid == "941C0439":
                note = "Both models put a same-level wing on a lower roof. Removing the doubled-back edge exposes a 4.54 m gap that had measured 1.76 m."
            yield dict(
                uid=uid,
                gap=ui.worst_gap(c, top, after, r["g"]) if uid == "25E90555" else None,
                title=f"{tag} · {uid}",
                old=ui.rings(a),
                now=ui.rings(c),
                low=ui.rings(d),
                oldLow=ui.rings(b),
                lowRef=ui.rings(full.difference(top)) if scored else [],
                ref=ui.rings(top) if scored else [],
                refName="Surveyed upper roof" if scored else "Original aerial",
                changed=changed,
                level=True,
                before=v.get("before"),
                after=after,
                note=note,
                status=status,
                alert=alert,
                **photo(src, r, blind),
            )


def main():
    if read(gate.RESULT) != gate.verify():
        raise ValueError("Changed release decision")
    blind = readers()
    result = read(judge.REPORT)
    rows = [*local(blind, result), *surveys(blind, read(judge.DETAIL))]
    order = [
        "25E90555",
        "40E02634",
        "228",
        "311",
        "6F2E8F8E",
        "E137A919",
        "328E2949",
        "stress-359492B5",
        "stress-68D3876F",
        "308",
        "232",
        "227",
        "238",
    ]
    rows.sort(
        key=lambda x: (
            order.index(x["uid"]) if x["uid"] in order else len(order),
            not x["changed"],
            x["status"] == "Unscored",
            -(x["after"] or {}).get("maxM", 0),
        )
    )
    if len({x["uid"] for x in rows}) != len(rows):
        raise ValueError("Duplicate ID")
    root = Path(ui.__file__).parent
    css = (root / "show_eave_ownership.html").read_text().split("<style>")[1].split("</style>")[0]
    page = (root / "show_eave_layers.html").read_text()
    subst = {
        "Roof footprints and levels": "Roof edges in shadow",
        "First pass": "Alternative",
        "Full footprint": "Earlier upper roof",
        "Upper estimate": "Revised upper roof",
        "const fmt=v=>": "const fmt=v=>!v?'Unscored':",
        "const stats=v=>": "const stats=v=>!v?'No eligible reference':",
        "const joins=r.joins&&!draft?lines(r.joins,colour.d,'4 4',false):''": """const layer = a=>!a?.length?'':a.map(x=>'<path style="fill:#59d7ff;fill-opacity:.21;stroke:#8feaff;stroke-width:2" stroke-dasharray="5 3" d="M'+x.map(pt=>pt.join(',')).join('L')+'Z"/>').join('')
  const joins=layer(r.low)""",
        "lines(r.old,colour.a)": "layer(r.oldLow)+lines(r.old,colour.a)",
        "lines(r.ref,colour.c),blind?": "layer(r.lowRef)+lines(r.ref,colour.c),!score?'No eligible survey comparison':blind?",
        "Earlier edge at join": "Lower roof",
        "blind?'Saved outline on the same aerial'": "blind?'Reference in the original frame'",
        "...r.old,...r.now,...r.ref": "...r.old,...r.now,...r.ref,...(r.low||[]),...(r.oldLow||[]),...(r.lowRef||[])",
        "__STYLES__": css,
        "__RESULTS__": "The Baden roof regained 69.29 m² on its lower level. The 56 local edits went from 48 to 47 misses. All 134 controls stayed unchanged. Blue shading marks lower roofs.",
        "__ROWS__": json.dumps(
            rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("</", "<\\/"),
    }
    for old, new in subst.items():
        if old not in page:
            raise ValueError(old)
        page = page.replace(old, new)
    save(
        OUT / "inspection.json",
        [
            dict(id=x["uid"], scored=bool(x["after"]), changed=x["changed"], status=x["status"])
            for x in rows
            if x.get("level") or x.get("stress")
        ],
    )
    (OUT / "index.html").write_text(page)
    print(len(rows), sum(bool(x.get("blind")) for x in rows))


if __name__ == "__main__":
    main()
