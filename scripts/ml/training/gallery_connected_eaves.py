"""One source pixel frame per row. Every displayed score uses the unchanged reference."""

import json
import os
from pathlib import Path

from PIL import Image
from shapely.affinity import translate

from . import diagnose_connected_eaves as position
from . import final_connected_eaves as audit
from . import gallery_eave_realign as previous
from .reserve_connected_eaves import OUT, digest, read

TEMPLATE = Path(__file__).with_name("show_connected_eaves.html")
HTML = OUT / "index.html"
source = audit.run.source
TEXT = {
    236: "The main hip ends above a lower L-shaped cover. The side wing is visible on the right. The fitted level line picks up the wing but leaves yard above it and loses part of the cover below. The trial kept the earlier outline.",
    250: "The model kept the narrow rear patio and the lower-right corner. It still bridges the opening under the tree. The full refit follows the opening more closely but adds unsupported area near the opposite eaves.",
    231: "The raised block runs to the top of the image. The dashed seam follows its lower edge. The other capture shows solar panels and a different side cover. A shift alone cannot match all four sides.",
    224: "The two image fits agree that the earlier outline ran beyond the eaves. The partial repair removes the area they agree on. A slanted section remains at the lower left.",
    243: "Two captures share identical pixels. The corner was blocked as a neighbour. Joining both ends of the left eave brought this outline inside 35 cm. Squaring the entire building would have added unsupported area on the right.",
    227: "The rear and garden-side covers stay together. The trial leaves this tree-obscured outline alone.",
    238: "The possible garage remains in the earlier footprint. Its use is unconfirmed.",
}


def build():
    result = read(audit.REPORT)
    if digest(audit.DETAIL) != result["files"][
        str(audit.DETAIL)
    ] or audit.run.signature() != read(audit.run.LOCK):
        raise ValueError("Different results")
    records = read(audit.DETAIL)
    notes = read(previous.REVIEWS)["records"]
    register = read(source.REG)
    diagnosis = read(position.REPORT)["records"]
    cases = {r["code"]: r for r in audit.run.merge()["local"]}
    rows = []
    order = [236, 250, 231, 243, 224, 227, 238, 220, 223, 312, 74, 75]
    for k in ["edited", "accepted"]:
        for r in records[k]:
            code = r["code"]
            n = r["number"] if r["number"] is not None else code
            a = cases.pop(code)
            f = register[code]
            native = Path(os.path.normpath(a["photo"]["path"]))
            if digest(native) != f["sha"] or a["photo"]["sha256"] != f["sha"]:
                raise ValueError("Vicmap input changed")
            with Image.open(native) as im:
                size = im.size
            note = notes.get(str(n)) if n in [236, 250, 231] else None
            if note and (
                note["code"] != code
                or note["native"] != a["photo"]
                or note["original"] != f["source"]
            ):
                raise ValueError("Drift in review capture")
            original = None
            if "source" in f:
                path = Path("data/scenes") / f["scene"] / (f["source"] + ".png")
                if digest(path) != f["source"]:
                    raise ValueError("Original capture")
                original = dict(
                    src=os.path.relpath(path, OUT), size=f["size"], matrix=sum(f["transform"], [])
                )
            paths = {
                name: a["shapes"][name]
                for name in ("before", "after", "cover", "native", "joint")
            }
            paths.update(seam=a["seam"], truth=r["truth"])
            fit = diagnosis[str(n)]["after"] if str(n) in diagnosis else None
            if fit:
                delta = [x / a["g"] for x in fit["shiftM"]]
                paths["aligned"] = source.dump(translate(source.poly(paths["after"]), *delta))
            name = {
                250: "21A Sweetland Road",
                236: "Side wing and lower cover",
                231: "Raised rear roof",
                224: "Angled eaves",
                243: "Shared aerial crop",
            }.get(n, "Human edit" if k == "edited" else "Accepted control")
            rows.append(
                dict(
                    n=str(n),
                    name=name,
                    group=k,
                    paths=paths,
                    hasSeam=paths["seam"] != paths["after"],
                    fit=fit,
                    note=note,
                    text=TEXT.get(n),
                    values={
                        key: r["values"][key]
                        for key in ("before", "after", "cover", "native", "joint")
                    },
                    size=size,
                    src=os.path.relpath(native, OUT),
                    photo=original,
                    priority=order.index(n) if n in order else 20 if k == "edited" else 30,
                )
            )
    if cases:
        raise ValueError("Missing source")
    rows.sort(key=lambda r: (r["priority"], -r["values"]["after"]["maxM"]))
    packet = dict(rows=rows, metrics={k: result["metrics"][k] for k in ["edited", "accepted"]})
    return TEMPLATE.read_text().replace(
        "__PACKET__", json.dumps(packet, separators=(",", ":")).replace("</", "<\\/")
    )


if __name__ == "__main__":
    HTML.write_text(build())
    print(HTML, digest(HTML))
