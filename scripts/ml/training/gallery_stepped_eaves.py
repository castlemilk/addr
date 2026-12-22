"""Read-only visual audit. Render only unchanged original photos and vector overlays."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from . import local_eave_routing as local
from .score_eave_routing import grade
from .train_stepped_eaves import OUT, PRIOR, WORK, bank, digest, read

NOTES = {
    308: "Two blind traces found the dark rear cover. One treats it as a separate level. The review outline adds 19.35 m² and leaves the driveway clear. The automatic outline stays at the earlier eave.",
    232: "The earlier photo ended partway along the cream roof. The trial follows the two parallel edges for another 6.95 m to the first widening. Both readers saw a larger end beyond the saved edit. The final turn needs review.",
    176: "The bright cover has its own edge. It stays separate. The original trial would have added 13.50 m² to an accepted outline.",
    207: "A dark seam separates the smaller red projection from the main roof. The first proposal cost 11.60 points of overlap. The second pass holds the original eave.",
    237: "Trees obscure much of the long roof. The candidate search found a partial match. The model left the outline unchanged.",
    242: "The small stepped cover touches foliage. The model found a partial match and left the outline unchanged.",
    227: "The earlier multi-level drawing was protected. The review does not treat all of these surfaces as one roof level.",
    238: "The earlier garage correction was protected. No surface was merged.",
    "repeat-361-wing": "The grey surface continues beyond the survey edge towards the driveway. The proposal adds 11.16 m² outside the reference. Check whether the outer strip is a separate cover. It counts as a false addition.",
    "repeat-1657-clean": "The roofs appear continuous. A different mapped building occupies almost all of the proposed 33.65 m². The neighbour check blocks the change.",
    "unseen-253-clean": "The proposed section belongs to the next mapped building. The map veto keeps the original edge.",
    "confirmation-17-wing": "The trial crosses onto another level of the same building by 2.58 m². A neighbour map cannot resolve this error.",
}


def ring(p, pad=0):
    return [np.round(np.array(r.coords) + pad, 4).tolist() for r in [p.exterior, *p.interiors]]


def entries():
    before = {a["code"]: a for a in read(PRIOR / "predictions.json")["local"]}
    cases = {
        a["number"] if a["number"] is not None else a["code"]: a
        for a in read(PRIOR / "extent.json")["audit"]
    }
    photos = read(local.parts.PREV / "predictions.json")["rows"]
    labels = {a["id"]: a for a in read(local.FOLDER / "local-labels.json")}
    pred = {a["code"]: a for a in read(OUT / "second.json")}
    prior = {a["code"]: a for a in read(OUT / "predictions.json")["local"]}
    audit = read(OUT / "audit.json")
    reads = read(OUT / "independent.json")
    keep = {c for v in audit["scores"].values() for c in v["changes"]}
    rosters = {k: bank.roster(k) for k in ("confirmation", "unseen", "repeat")}
    special = [308, 232, 176, 207, 237, 242, 227, 238, 166, 174, 86, 77]
    swiss = [k for k, a in pred.items() if a.get("site") and a["proposal"]]
    for n in [
        *special,
        *sorted(swiss, key=lambda k: (k not in NOTES, k)),
        *sorted(set(cases) - set(special), key=str),
    ]:
        pad = 0
        if n in cases:
            entry = cases[n]
            code = entry["code"]
            b = before[code]
            p = Polygon(b["before"], b["holes"])
            mark = labels[code]
            t = translate(Polygon(mark["ring"], mark["holes"]), *b["origin"])
            g = b["g"]
            pad = prior[code]["pad"]
            path = (
                WORK.parent / "eave-routing/extent/chips" / (code + ".png")
                if pad
                else local.parts.PREV / photos[code]["frame"]["src"]
            )
            ref = "Human edit" if mark["group"] == "edited" else "Accepted outline"
            title = (
                "22 Cambridge Road"
                if n == 308
                else f"{n} · " + entry["title"]
                if isinstance(n, int)
                else "Corners 031"
            )
            note = NOTES.get(n, "")
        else:
            code = n
            a = pred[n]
            row = rosters[a["site"]][a["index"]][1]
            t, _, _, g, _ = bank.survey(row)
            p = Polygon(a["before"])
            path = Path(row["input"]["image"]["path"])
            ref = "Survey"
            title = (
                row["input"]["id"][3:11]
                + " · "
                + ("Hidden step" if a["kind"] == "wing" else "Intact roof")
            )
            note = NOTES.get(n, "")
        row = pred[code]
        if digest(path) != row["image"]:
            raise ValueError("Wrong photo " + code)
        q = Polygon(row["proposal"]) if row["proposal"] else p
        status = (
            "Trial" if code in keep else ("Held for review" if row["proposal"] else "Unchanged")
        )
        if code not in keep and row["accepted"]:
            status = "Blocked by neighbour"
        if not note and row["proposal"]:
            note = (
                "The second check kept this shape."
                if code in keep
                else "This proposal was withheld. The earlier outline is retained."
            )
        with Image.open(path) as im:
            width, height = im.size
        reviewers = [
            dict(ring=a["points"], surfaces=a.get("attached", []))
            for a in reads
            if a["uid"] == code and a["sha"] == row["image"] and a["points"]
        ]
        agreement = None
        if len(reviewers) == 2:
            a, b = [Polygon(item["ring"]) for item in reviewers]
            if a.is_valid and b.is_valid:
                agreement = round(a.intersection(b).area / a.union(b).area, 6)
        yield dict(
            uid=str(n),
            title=title,
            note=note,
            status=status,
            src=os.path.relpath(path.resolve(), OUT.resolve()),
            width=width,
            height=height,
            ref=ref,
            reviewers=reviewers,
            agreement=agreement,
            old=ring(p, pad),
            proposed=ring(q, pad),
            human=ring(t, pad),
            has=bool(row["proposal"]),
            active=code in keep,
            before=grade(p, p, t, g),
            proposal=grade(p, q, t, g),
        )


if __name__ == "__main__":
    template = Path(__file__).with_name("show_stepped_eaves.html").read_text()
    data = list(entries())
    if len({r["uid"] for r in data if r["ref"] != "Survey"}) != 190:
        raise ValueError("Local roster mismatch")
    (OUT / "index.html").write_text(
        template.replace(
            "__ROWS__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
        )
    )
    print("Ready", len(data))
