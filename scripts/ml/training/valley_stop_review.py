"""Self-contained visual review of the same archived images as the scene route."""

import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path

OUT = Path("docs/mooroolbark-residential/valley-stops")
WORK = Path(".run/valley-stops")
GREEN = "4fa078ff5ac6a8d4"

KEYS = (
    "ID_3FA9A1B3-",
    "ID_ADB2ACE6-",
    "ID_41422E8E-",
    "ID_E00A39EF-",
    "ID_838DF131-",
    "ID_FC32FB97-",
    "ID_3CB44A2A-",
    GREEN,
    "edit-" + GREEN,
)


def build():
    groups = {
        "fresh": WORK / "fresh",
        "screen": Path(".run/pitch-meetings/remaining"),
        "prior400": Path(".run/valley-release/check"),
    }
    by_id = {}
    for root in groups.values():
        if (root / "roster.json").exists():
            by_id.update(
                {
                    r["id"]: Path(r["image"]["path"])
                    for r in json.loads((root / "roster.json").read_bytes())
                }
            )
    with gzip.open(OUT / "cases.jsonl.gz") as f:
        rows = list(map(json.loads, f))
    subset = [next(c for c in rows if c["id"].startswith(k)) for k in KEYS]
    selected = {c["id"] for c in subset}
    subset.extend(
        c
        for c in rows
        if c["id"] not in selected
        and (c["group"].startswith("signed") or c["changes"] or c["noPair"])
    )
    data = {}
    for q in subset:
        uid = q["id"]
        if uid.startswith("edit-"):
            path = Path("data/roof-surface-images") / q["sha"][:2] / (q["sha"] + ".png")
        elif q["group"] == "signed-fold-test":
            path = Path(".run/mooroolbark-vicmap-local/chips") / (uid + ".png")
        else:
            path = by_id[uid]
        body = path.read_bytes()
        if sha256(body).hexdigest() != q["sha"]:
            raise ValueError("Changed clip " + uid)
        data[uid] = "data:image/png;base64," + base64.b64encode(body).decode()

    def embed(obj):
        return json.dumps(obj, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")

    html = (OUT.parent / "wider-valley-validation/review.html").read_text()
    marker = "const embedded = null;"
    if html.count(marker) != 1:
        raise ValueError("Review template changed")
    html = html.replace(
        marker,
        "const embedded = " + embed(dict(model="valleystops", cases=subset, photos=data)) + ";",
    )
    (OUT / "review.html").write_text(html)


if __name__ == "__main__":
    build()
