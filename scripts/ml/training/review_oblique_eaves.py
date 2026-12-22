"""Write a local inspection set with unchanged aerial pixels and toggleable SVG geometry."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon, from_wkt

from ..roof_lower_selection import draw
from .collect_oblique_eaves import previous
from .judge_return_drawings import measure, targets
from .reserve_oblique_roofs import CACHE, DEST, NAME, OUT, WORK, include_wave, read
from .student_roof_data import CHIPS
from .train_laser_proposals import bank


def outline(p):
    return list(p.exterior.coords)


def prior():
    old, _ = json.JSONDecoder().raw_decode(
        (DEST / "review.js").read_text().removeprefix("const roofs = ")
    )
    ids = {r["id"]: r for r in old}
    changes = {r["id"]: r for r in read(OUT / "results.json")["changes"]}
    records = read(OUT / "confirm-changes.json")
    for uid, category, title, note in [
        (
            "45022A07",
            "changes",
            "Angled garage",
            "The previous line ran into the trees. The outer eave now turns 16° relative to the house. Both sides stop on the same wall.",
        ),
        (
            "BB92795D-C",
            "changes",
            "Street-side cover",
            "The colour edge reverses inside the proposed roof and the height drop is weak. The cover stays separate for review. Its ownership is unresolved.",
        ),
        (
            "D623942E",
            "checks",
            "Driveway-side garage",
            "The previous 1.70 m correction stays in place. The driveway and garden edges still extend beyond the survey.",
        ),
        (
            "227",
            "checks",
            "Overlapping roof levels",
            "The automatic footprint stays unchanged. The wider outline under the trees is still a separate review option.",
        ),
        (
            "238",
            "checks",
            "Garage beside the house",
            "The automatic footprint stays unchanged. The local image lacks a registered height layer and complete neighbour coverage.",
        ),
    ]:
        r = ids[uid]
        new = r["new"]
        before = after = r["after"]
        part = r.get("part")
        if uid in changes:
            a = changes[uid]
            f = records[str(a["index"])]
            before = a["before"]
            after = a["after"]
            if f["pick"]:
                new = f["pick"]["outline"]
            else:
                # Recover the input polygon directly. The reference never supplies a prediction.
                new = outline(from_wkt(read(WORK / "confirm.json")["rows"][a["index"]]["p"]))
            part = f["pick"] and f["pick"]["part"]
        yield dict(
            id=uid,
            title=title,
            note=note,
            category=category,
            src="../" + r["path"],
            size=r["size"],
            before=before,
            after=after,
            first=r["new"],
            last=new,
            part=part,
            oldPart=r.get("part"),
            ref=r["ref"],
            local=category == "checks" and uid.isdigit(),
        )


def fresh():
    scores = read(CACHE / (NAME + "-scores.json"))
    rows, original = previous(NAME)
    analysis = read(OUT / "laser-audit.json")["examples"]
    proposals = [r for rows in bank(NAME).values() for r in rows]
    rank = read(CACHE / "laser-scores.json")
    detail = read(WORK / (NAME + "-endpoints.json"))
    for i, (r, old, (truth, near)) in enumerate(zip(rows, original, targets(NAME), strict=True)):
        a = scores[i]
        lsr = analysis[i]
        show = lsr["reason"] == "no matching proposal" and lsr["rank"]
        if not (show or a["after"]["false"] or a.get("audit", {}).get("held")):
            continue
        assert a["uid"] == truth["uid"] == r["uid"]
        p = from_wkt(r["p"])
        path = CHIPS / (r["uid"] + ".png")
        with Image.open(path) as im:
            size = im.size
        if show:
            assert proposals[i]["uid"] == r["uid"]
            j = np.argsort(-np.array(rank[i]), kind="stable")[show - 1]
            prop = proposals[i]["bank"][j]
            q = prop["ring"]
            full = draw(p, prop["edge"], q)
            ref = from_wkt(truth["reference"])
            metrics = measure(p, ref, dict(outline=outline(full)), r["g"], near)
            assert metrics["recovered"]
            limit = (
                "It passes the mapped clearance check."
                if lsr["safeRank"]
                else "A nearby roof or shared wall blocks automatic attachment."
            )
            if lsr["id"] == "B81B1318":
                limit += " The proposed end runs into shadow, 13.86 m² outside the survey."
            note = f"The first survey match ranks {show} of {lsr['n']} laser proposals. {limit} This comparison shows what would change if the section were added."
            yield dict(
                id=a["id"],
                title="Laser proposal",
                note=note,
                category="laser",
                src=os.path.relpath(path, OUT),
                size=size,
                before=a["after"],
                after=metrics,
                first=(old.get("pick") or {}).get("outline", outline(p)),
                last=outline(full),
                part=q,
                oldPart=None,
                ref=outline(ref),
                slot=show,
                clear=bool(lsr["safeRank"]),
            )
            continue
        item = old["pick"] or old["draft"]
        shape = Polygon(item["part"])
        close = min((min(p.distance(o), shape.distance(o)) * r["g"] for o in near), default=1000.0)
        meta = detail.get(str(i), {})
        reason = (
            f"The house touches another mapped roof. The draft itself has {lsr['draftM']:.2f} m clearance."
            if close <= 1.25 and "draftM" in lsr
            else (
                "A separate roof surface was proposed. The attachment was uncertain."
                if old.get("separate")
                else "The edge or connection lacked enough support."
                if not meta.get("closed")
                else "The attachment needs a check."
            )
        )
        if a["after"]["false"]:
            category = "false"
            title = "Addition outside the survey"
            note = f"The input was intact. The automatic drawing added {a['after']['excessM2']:.2f} m² outside the survey. Check whether the cover belongs to the building."
        else:
            category = "drafts"
            title = "Matching draft held for review"
            note = (
                reason
                + " The draft meets the area test. Its area is excluded from the automatic score."
            )
        proposal = item["outline"]
        yield dict(
            id=a["id"],
            title=title,
            note=note,
            category=category,
            src=os.path.relpath(path, OUT),
            size=size,
            before=a["before"],
            after=a["after"],
            first=proposal,
            last=proposal if old["pick"] else outline(p),
            part=item["part"] if old["pick"] else None,
            oldPart=item["part"],
            ref=outline(from_wkt(truth["reference"])),
            separation=round(close, 2),
            surface=bool(old.get("separate")),
        )


if __name__ == "__main__":
    with include_wave():
        cases = [*prior(), *fresh()]
    template = Path(__file__).with_name("oblique_review.html").read_text()
    (OUT / "index.html").write_text(
        template.replace("/*CASES*/[]", json.dumps(cases, separators=(",", ":")))
    )
    print(len(cases), "cases")
