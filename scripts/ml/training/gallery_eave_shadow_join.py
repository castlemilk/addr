"""Build the review on native pixels. Levels and complete building outlines use distinct labels."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon

from . import audit_eave_shadow_join as audit
from . import gallery_eave_layers as ui
from .collect_eave_shadow_join import OUT, archive, old, parent, read, save

extra = audit.extra
first = audit.first
judge = audit.judge


def image(path, r):
    return {**ui.photo(path, r["sha"]), "src": os.path.relpath(path, OUT)}


def focus(p, q):
    box = p.symmetric_difference(q).bounds
    return list(box) if np.isfinite(box).all() else None


def local(report, checks, independent):
    names = {r["code"]: r for r in read(archive.PRIOR / "extent.json")["audit"]}
    frames = read(first.FRAMES)["rows"]
    wide = read(archive.OLD / "wide.json")["id"]
    flags = read(OUT / "dense.json")
    for pred, (_, y, v), m in zip(
        read(first.LOCAL), archive.prior.score.local_targets(), report["local"], strict=True
    ):
        k = pred["code"]
        if v["code"] != k or k != m["code"]:
            raise ValueError("Source mismatch")
        n = names[k]["number"]
        title = f"{n} · {names[k]['title']}" if n else "Additional local review"
        src = old.original(pred, frames, wide)
        reader = independent.get(str(n))
        if reader:
            with Image.open(src) as im:
                if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() != reader["sha"]:
                    raise ValueError("Changed reader photo")
        p = Polygon(pred["before"], pred["holes"])
        q = Polygon(pred["after"], pred["holes"])
        before, after = m["values"]["before"], m["values"]["after"]
        edit = v["group"] == "edited"
        state = "Within 35 cm" if edit else "Unchanged control"
        note = "Original coordinates retained."
        flag = flags.get(k)
        desc = ""
        if flag:
            desc = {
                "consistent": "The aerials support an offset.",
                "mixed": "Texture and edge estimates disagree.",
                "unresolved": "The aerials do not establish a common offset.",
            }[flag["decision"]]
            desc += f" A whole-roof move would reduce overlap to {checks[k]['values']['move']['iou']:.2%}."
        if after["maxM"] > 0.35:
            state = "Check boundary"
        if m["changed"]:
            state = "Improved · held for review"
            note = f"The side of the step moved {pred['evidence']['delta']:.2f} m. Three original corners stayed fixed. The independent edge test withheld this cut."
        if n == 232:
            note = (
                "Both drawings keep the provisional end of the cream strip beside the car park."
            )
        if n == 209:
            note = "A blue covering curves inwards. Check for a shade sail before fitting a rigid outline."
        if n == 217:
            note = "The centre falls on foliage. The narrow white roof lies to its left. Confirm the target before redrawing."
        if n == 250:
            note = "Trees and adjoining roof sections at the back need a new perimeter check."
        yield dict(
            uid=str(n or k),
            title=title,
            group="Local edit" if edit else "Control",
            state=state,
            note=note,
            registration=desc,
            blind=reader,
            old=ui.rings(p),
            now=ui.rings(q),
            ref=ui.rings(y),
            held=m["changed"],
            offset=dict(m=flag["delta"], px=[round(-d / pred["g"], 3) for d in flag["delta"]])
            if flag
            else None,
            reference="Human edit" if edit else "Accepted outline",
            before=before,
            after=after,
            zoom=focus(p, q),
            **image(src, pred),
        )


def surveys(detail):
    cases = {r["code"]: r for r in detail["levels"]}
    stress = read(extra.OUTPUT)
    old_preds = read(old.LEVELS)
    names = {
        "25E90555": "The true lower section still covers 69.29 m² of the surveyed level. The right end of the join is 52 cm out.",
        "40E02634": "This dark wing stays on the main roof. Both models retained it.",
        "40999AE8": "The context model alone would have removed this real section. The combined rule keeps 17.77 m².",
        "010E2B45": "This genuine lower section stayed intact.",
    }
    for key, items in read(first.SURVEY).items():
        errors = {
            a["code"]: a
            for a in stress.get(key, [])
            if a["kind"] == "intact" and a["second"] != "unnecessary"
        }
        for pred, base, ref in zip(items, old_preds[key], judge.prior.targets(key), strict=True):
            code = pred["code"]
            uid = code[3:11]
            x = ref["input"]
            if code != x["id"] or code != base["code"]:
                raise ValueError("Different surveys")
            src = Path(x["image"]["path"])
            p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
            if code in errors:
                bad = errors[code]
                q = Polygon(bad["after"])
                kept = bad["second"] == "allow"
                v = judge.prior.local(bad, p)["values"]
                yield dict(
                    uid="stress-" + uid,
                    title=f"{uid} · Misleading guide",
                    group="Stress test",
                    state="Still a false cut" if kept else "False cut stopped",
                    held=not kept,
                    note="The aerial is unaltered. The test supplied an incorrect inner edge 40 cm into an intact step. The reference is the original outline.",
                    old=ui.rings(p),
                    now=ui.rings(q),
                    ref=ui.rings(p),
                    reference="Original outline",
                    before=v["before"],
                    after=v["after"],
                    zoom=focus(p, q),
                    **image(src, pred),
                )
            case = cases.get(code)
            if not case or not (pred["veto"] or uid in names or case["values"]["after"]["wrong"]):
                continue
            top, full = archive.prior.score.fit.truth(ref)

            def upper(out, p=p):
                if out.get("route") == "split":
                    return parent.emit(p, out)
                return p, Polygon()

            a, b = upper(base["after"])
            c, d = upper(pred["after"])
            state = "Continuous roof" if pred["veto"] else "Level retained"
            note = names.get(
                uid,
                "The dark band looks like shadow. The survey shows a continuous roof. The revised estimate keeps the roof continuous. The outer footprint is unchanged.",
            )
            if case["values"]["after"]["wrong"]:
                state = "Incorrect split"
                note = "The earlier level assignment remains incorrect. The new shadow check did not remove this split."
            tag = ref["reference"].get("town") or x["tile"]
            yield dict(
                uid=uid,
                title=f"{tag} · {uid}",
                group="Survey",
                state=state,
                note=note,
                old=ui.rings(a),
                now=ui.rings(c),
                ref=ui.rings(top),
                low=[ui.rings(z) for z in (b, d, full.difference(top))],
                reference="Surveyed upper roof",
                before=case["values"]["before"],
                after=case["values"]["after"],
                zoom=focus(a, c),
                **image(src, pred),
            )


def main():
    if audit.check() != read(audit.DECISION):
        raise ValueError("Changed verdict")
    checks = {z["code"]: z for z in read(audit.DECISION)["rows"]}
    records = [
        *local(read(judge.REPORT), checks, read(OUT / "reader.json")),
        *surveys(read(judge.SCORES)),
    ]
    priority = [
        "312",
        "310",
        "328E2949",
        "E137A919",
        "25E90555",
        "40999AE8",
        "40E02634",
        "stress-92984472",
        "stress-E353C78E",
        "217",
        "209",
    ]
    records.sort(
        key=lambda r: (
            priority.index(r["uid"]) if r["uid"] in priority else len(priority),
            not r.get("registration"),
            r["group"],
            r["uid"],
        )
    )
    if len({r["uid"] for r in records}) != len(records):
        raise ValueError("Duplicates")
    root = Path(__file__).parent
    css = (root / "show_eave_ownership.html").read_text().split("<style>")[1].split("</style>")[0]
    html = (root / "show_eave_shadow_join.html").read_text()
    text = json.dumps(
        records, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).replace("</", "<\\/")
    (OUT / "index.html").write_text(html.replace("__CSS__", css).replace("__DATA__", text))
    save(
        OUT / "inventory.json",
        [dict(uid=r["uid"], title=r["title"], state=r["state"]) for r in records],
    )
    print(len(records))


if __name__ == "__main__":
    main()
