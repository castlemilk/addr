"""Link the original aerials to the fixed predictions. No aligned view is used by the judge."""

import json
import os
from pathlib import Path

from PIL import Image

from . import score_eave_realign as final
from .reserve_eave_realign import OUT, digest, read, source

TEMPLATE = Path(__file__).with_name("show_eave_realign.html")
HTML = OUT / "index.html"
REVIEWS = OUT / "visual.json"


def build():
    if (
        read(final.run.LOCK) != final.run.signature()
        or digest(final.DETAIL) != read(final.REPORT)["files"][str(final.DETAIL)]
    ):
        raise ValueError("Changed results")
    cases = read(final.DETAIL)
    register = read(source.REG)
    notes = read(REVIEWS)["records"]
    result = read(final.REPORT)
    models = [
        {r["code"]: r for r in read(t.PRED)["local"]}
        for t in [final.run, final.run.masks, final.run.masks.start]
    ]
    order = [236, 250, 231, 161, 198, 220, 223, 227, 238, 74, 75]
    rows = []
    for group in ("edited", "accepted"):
        for r in cases[group]:
            code = r["code"]
            n = r["number"] if r["number"] is not None else code
            current, dual, one = [j[code] for j in models]
            f = register[code]
            native = Path(os.path.normpath(current["image"]["path"]))
            if digest(native) != f["sha"] or f["sha"] != current["image"]["sha256"]:
                raise ValueError("Aerial mismatch")
            review = notes.get(str(n))
            if review and (
                review["code"] != code
                or review["original"] != f["source"]
                or review["native"] != current["image"]
            ):
                raise ValueError("Different review")
            photo = None
            if "source" in f:
                original = Path("data/scenes") / f["scene"] / (f["source"] + ".png")
                if digest(original) != f["source"]:
                    raise ValueError(original)
                photo = dict(
                    src=os.path.relpath(original, OUT),
                    size=f["size"],
                    matrix=sum(f["transform"], []),
                )
            q = current["shapes"]
            with Image.open(native) as im:
                size = list(im.size)
            rows.append(
                dict(
                    n=str(n),
                    name="21A Sweetland Road"
                    if n == 250
                    else ("Human edit" if group == "edited" else "Accepted control"),
                    group=group,
                    src=os.path.relpath(native, OUT),
                    size=size,
                    photo=photo,
                    check=f.get("status"),
                    shift=f.get("px"),
                    paths=dict(
                        before=q["before"],
                        after=q["after"],
                        truth=r["truth"],
                        camera=one["shapes"]["learned"],
                        proposal=q["proposal"],
                        layer=dual["shapes"]["main"],
                        raw=q["perimeter"],
                        trim=dual["shapes"]["suggestion"],
                    ),
                    status=r["status"],
                    values={k: r["values"][k] for k in ["before", "after"]},
                    note=review,
                    priority=order.index(n) if n in order else 20 if group == "edited" else 30,
                )
            )
    rows.sort(key=lambda r: (r["priority"], -r["values"]["before"]["extra"]))
    packet = dict(
        rows=rows,
        metrics={
            k: {t: v for t, v in result["metrics"][k].items() if t in ["before", "after"]}
            for k in ["edited", "accepted"]
        },
    )
    return TEMPLATE.read_text().replace(
        "__PACKET__", json.dumps(packet, separators=(",", ":")).replace("</", "<\\/")
    )


if __name__ == "__main__":
    html = build()
    if HTML.exists() and HTML.read_text() != html:
        raise ValueError("Existing gallery")
    HTML.write_text(html)
    print(HTML, digest(HTML))
