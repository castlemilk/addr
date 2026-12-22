"""Self-contained visual review of the same archived images as the scene route."""

import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path

OUT = Path("docs/mooroolbark-residential/pitch-meetings")
WORK = Path(".run/pitch-meetings")
GREEN = "4fa078ff5ac6a8d4"

KEYS = (
    "ID_A0500617-",
    "ID_E2074593-",
    "ID_3FA9A1B3-",
    "ID_2CB771FB-",
    "ID_15FA03E4-",
    "ID_CC1AEE4A-",
    GREEN,
    "edit-" + GREEN,
)


def build():
    groups = {
        "fresh": WORK / "remaining",
        "screen": WORK / "fresh",
        "prior400": Path(".run/valley-release/check"),
        "previous": Path(".run/valley-layouts/fresh"),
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
    html = html.replace(marker, "const embedded = " + embed(dict(cases=subset, photos=data)) + ";")
    (OUT / "review.html").write_text(html)


if __name__ == "__main__":
    build()
