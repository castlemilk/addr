"""Reproduce the local comparison gallery and its inference-independent interpretation atlas."""

import json
import os
from pathlib import Path

from PIL import Image

from . import gallery_connected_eaves as earlier
from . import result_local_returns as score
from .reserve_local_returns import OUT, SPLIT, digest, read

HTML = OUT / "index.html"
PAGE = Path(__file__).with_name("show_local_returns.html")
LABELS = score.grade.run.inp.trainer.LABELS
COMMENTS = {
    250: (
        "21A Sweetland Road",
        "The patio and bottom-right corner are intact. The new step removes 3.73 m² of excess. The main opening under the tree is still partly bridged. The first trial also clipped a supported patio corner.",
    ),
    236: (
        "Side wing and lower cover",
        "The top edge still crosses the yard. Follow the main hip down to the lower L-shaped cover and keep the side wing separate. The free fit follows the driveway and loses part of the cover.",
    ),
    231: (
        "Raised rear roof",
        "The raised rectangle ends at an internal seam. The other capture has panels and a different side cover. Moving the whole drawing would leave a shape error.",
    ),
    213: (
        "Tree beside a real roof edge",
        "The first trial cut 1.03 m² of marked roof near the tree. The final rule rejects that cut. The wing on the other side still ends early.",
    ),
    79: (
        "Disputed garden edge",
        "The first cut removed 3.37 m² from the accepted control. The aerial suggests that part of the accepted line crosses the garden. This needs an independent review.",
    ),
    227: (
        "Rear cover",
        "The tree hides part of the rear edge. The earlier outline stays in place.",
    ),
    238: (
        "Possible garage",
        "The earlier outline retains the probable garage. Its use is uncertain.",
    ),
}


def photo(path, sha):
    path = Path(os.path.normpath(path))
    if digest(path) != sha:
        raise ValueError(path)
    with Image.open(path) as im:
        size = im.size
    return dict(size=size, src=os.path.relpath(path, OUT))


def package():
    stats = read(score.REPORT)
    for f, h in stats["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    coupled = read(score.frozen.PRED)["local"]
    reviewed = read(earlier.previous.REVIEWS)["records"]
    frames = read(earlier.source.REG)
    data = read(score.DETAIL)
    byid = {s["code"]: (k, s) for k in ("edited", "accepted") for s in data[k]}
    result = []
    for z in coupled:
        code = z["code"]
        k, r = byid.pop(code)
        n = r["number"] if r["number"] is not None else code
        name, comment = COMMENTS.get(
            n, ("Accepted control" if k == "accepted" else "Human edit", "")
        )
        t = frames[code]
        if t["sha"] != z["photo"]["sha256"]:
            raise ValueError(code)
        original = None
        if "source" in t:
            path = Path("data/scenes") / t["scene"] / (t["source"] + ".png")
            original = dict(**photo(path, t["source"]), matrix=sum(t["transform"], []))
        note = reviewed.get(str(n)) if n in (250, 236, 231) else None
        if note and (
            note["code"] != code
            or note["native"] != z["photo"]
            or note["original"] != t["source"]
        ):
            raise ValueError(code)
        result.append(
            dict(
                n=str(n),
                name=name,
                text=comment,
                photo=original,
                group=k,
                note=note,
                shapes=dict(**z["shapes"], truth=r["truth"], primary=z["primary"]),
                values=r["values"],
                **photo(z["photo"]["path"], t["sha"]),
            )
        )
    if byid:
        raise ValueError("Missing image")
    order = list(map(str, COMMENTS))
    result.sort(
        key=lambda z: (
            order.index(z["n"]) if z["n"] in order else 20 if z["group"] == "edited" else 30,
            -z["values"]["after"]["maxM"],
        )
    )
    labels = []
    sources = read(SPLIT)["rows"]
    for key, r in read(LABELS)["rows"].items():
        if not r["eligible"]:
            continue
        info = sources[r["source"]]

        def rings(geo):
            if geo["type"] == "Polygon":
                return [geo["coordinates"][0]]
            return [a[0] for a in geo["coordinates"]]

        attached = [a for obj in r["attached"] for a in rings(obj)]
        labels.append(
            dict(
                name=key,
                role=r["role"],
                grade=r["confidence"],
                main=rings(r["primary"])[0],
                covers=attached,
                points=r["fullCorners"],
                text=r["note"],
                **photo(info["photo"], r["sha"]),
            )
        )
    return dict(
        rows=result,
        metrics={k: stats["groups"][k] for k in ("edited", "accepted")},
        annotations=labels,
    )


def build():
    return PAGE.read_text().replace(
        "__PACKET__", json.dumps(package(), separators=(",", ":")).replace("</", "<\\/")
    )


if __name__ == "__main__":
    HTML.write_text(build())
    print(digest(HTML))
