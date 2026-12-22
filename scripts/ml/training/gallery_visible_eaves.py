"""Write a local comparison. Original Vicmap images are referenced without resampling."""

import json
import os
from pathlib import Path

from PIL import Image

from . import judge_visible_eaves as first
from . import returns_visible_eaves as step
from . import score_visible_eaves as second
from .collect_eave_shadow_join import digest, read
from .diagnose_visible_eaves import DIAG
from .reserve_visible_eaves import OUT

NOTES = {
    220: "The upper eave continues under the tree. The long sides meet at four corners, with the smaller red roof on the left kept separate. The lower right corner is inferred.",
    223: "The driveway stays open. Two opposite eaves suggest a step of 0.88 m. The return beside the tree on the left is less certain than the visible one on the right.",
}
SAVED = {
    220: "One 7.73 m straight run now replaces the detour under the canopy. The right edge of this mark follows the old image boundary. Switch to the wider view for the physical end.",
    223: "The marked section already passes. Its right-hand edge ends at the old crop. Both proposed returns are evaluated only in the wider view.",
    224: "The first proposal pushed an already long outline farther into the garden. The adjacent eave does not support it.",
    250: "The open section between the rear covers at Sweetland must stay open. The earlier repair joined them.",
    74: "This appears to be a shade cover. Its curved edge should stay curved.",
    75: "The edge of the white cover bows inward. The original shape is preserved.",
    227: "The canopy hides the back corner. The input is preserved, including the distinction between roof levels.",
    238: "Unchanged. The lower section needs separate evidence of a join before any extension.",
    212: "Two views cover one building. The cropped edge does not prove where the roof ends.",
    213: "The neighbouring view of 212 shows another part of this roof. Both records are kept for the original comparison.",
}


def index(path):
    return {x["code"]: x for x in read(path)["local"]}


def build():
    if read(step.LOCK) != step.inputs() or read(second.run.LOCK) != second.run.files():
        raise ValueError("Prediction mismatch")
    residual = {x["number"]: x for x in read(DIAG)["rows"]}
    results = read(second.REPORT)
    if digest(second.SCORES) != results["files"][str(second.SCORES)]:
        raise ValueError("Score mismatch")
    source = read(first.DETAIL)
    prev = {x["code"]: x for k in ("edited", "accepted") for x in source[k]}
    survey = read(second.SCORES)
    photography = {x["code"]: x for x in source["photo"]}
    alternative = {x["code"]: x for x in read(step.REPORT)["results"]["photo"]["changes"]}
    p, q, f = index(first.frozen.PRED), index(second.run.PRED), index(step.PRED)
    rows = []
    for group in ["edited", "accepted"]:
        for item in survey[group]:
            code = item["code"]
            n = item["number"]
            a, b = p[code], q[code]
            img = Path(os.path.normpath(a["photo"]["path"]))
            if digest(img) != a["photo"]["sha256"]:
                raise ValueError("Wrong original")
            with Image.open(img) as im:
                w, h = im.size
            saved = dict(truth=dict(poly=item["truth"]))
            for k in ["before", "after"]:
                saved[k] = dict(poly=b["shapes"][k], **item["values"][k])
            saved["early"] = dict(poly=a["shapes"]["inside"], **prev[code]["values"]["inside"])
            photo = None
            if a["review"]["view"] == "fitted extension":
                result = alternative.get(code, photography[code])
                photo = dict(truth=dict(poly=result["truth"]))
                for k, v in [
                    ("before", "before"),
                    ("after", "steps" if code in alternative else "wide"),
                ]:
                    photo[k] = dict(
                        poly=f[code]["shapes"]["steps" if k == "after" else "before"],
                        **result["values"][v],
                    )
            display = {
                "no continuation": "No supported extension",
                "withheld": "Possible change withheld",
                "straight": "Straight eave recovered",
                "corner": "Corner recovered",
            }
            rows.append(
                dict(
                    id=n if n is not None else code,
                    group="Human edit" if group == "edited" else "Accepted control",
                    w=w,
                    h=h,
                    src=os.path.relpath(img, OUT),
                    saved=saved,
                    dual=photo is not None,
                    photo=photo,
                    frame=a["frame"],
                    reason=display[b["reason"]],
                    error=residual.get(n),
                    note=NOTES.get(n),
                    savedNote=SAVED.get(n),
                    changed=item["values"]["after"]["changed"],
                )
            )
    order = list(NOTES) + [224, 250, 74, 75, 227, 238, 212, 213]
    rows.sort(
        key=lambda r: (
            order.index(r["id"]) if r["id"] in order else 1000,
            r["group"] != "Human edit",
            str(r["id"]).zfill(6),
        )
    )
    m = results["metrics"]
    edits = m["edited"]["after"]
    summary = (
        f"{m['edited']['before']['misses']} → {edits['misses']} misses across 56 edits · "
        f"{edits['falseAdd']} new false additions · {134 - m['accepted']['after']['changed']} of 134 controls unchanged"
    )
    data = json.dumps(
        dict(records=rows, summary=summary), ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    return (
        Path(__file__).with_name("show_visible_eaves.html").read_text().replace("__ROWS__", data)
    )


if __name__ == "__main__":
    (OUT / "index.html").write_text(build())
