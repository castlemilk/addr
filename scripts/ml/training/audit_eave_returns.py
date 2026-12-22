"""Create a read-only comparison of provisional local outlines after the frozen replay."""

import csv
import json

from . import check_eave_returns as check
from .check_eave_returns import OUT, WORK, prior, read, verify

SWINBURNE = "r1012-7-corner-163-pa340da45"
SWEETLAND = "roof-eave-9b97755d714378d1730be22b"


def export():
    from .audit_eave_choice import possible

    verify(OUT / "lock.json", check.LOCK)
    lock = read(OUT / "lock.json")
    prior.test_inputs()
    labels = check.labels("local")
    predictions = read(WORK / "drawings.json")["local"]
    verify(OUT / "guides.json", check.GUIDES)
    guides = read(OUT / "guides.json")
    results = []
    records = []
    for row in read(prior.OUT / "local-inputs.json"):
        uid = row["id"]
        ref = labels[uid]
        p = predictions[uid]
        if check.signature(p) != lock["decisions"]["local"][uid]:
            raise ValueError("Different local replay")
        s = check.comparison(row, ref, p["before"], p["after"], True)
        old, new = s["corners"]
        a, b = (s[k]["after"] for k in ("before", "after"))
        edited = ref["group"] == "edited"
        name = {
            SWINBURNE: "37A Swinburne Avenue",
            SWEETLAND: "21A Sweetland Road",
            "r1012-7-corner-232-p25740262": "65 Cambridge Road",
        }.get(uid, "Fieldwork · " + uid)
        # Score the original detector on its own, including areas it would
        # omit. Using the entire guide instead is a different intervention.
        raw = None
        if guides[uid]:
            guide = check.footprint(guides[uid])
            target = check.footprint(ref)
            g = row["metresPerPixel"]
            raw = dict(
                shape=dict(ring=guides[uid]["ring"], holes=guides[uid]["holes"]),
                score=check.metric(target, guide, g),
                excess=guide.difference(target).area * g * g,
                loss=target.difference(guide).area * g * g,
            )
        proposal = p["after"]["proposal"]
        rank = None
        if edited and s["residual"][0]:
            _, rank = possible(row, ref)
        records.append(
            dict(
                id=uid,
                group=ref["group"],
                status=ref["status"],
                guide=bool(guides[uid]),
                useful_strip_rank=rank,
                changed=s["changed"],
                outcome=s["after"]["outcome"],
                old_missed_corners=old["misses"],
                new_missed_corners=new["misses"],
                old_extra_corners=old["extras"],
                new_extra_corners=new["extras"],
                old_iou_pct=round(old["iou"] * 100, 4),
                new_iou_pct=round(new["iou"] * 100, 4),
                old_excess_m2=round(a["excess"], 4),
                new_excess_m2=round(b["excess"], 4),
                additional_loss_m2=round(max(0, b["lost"] - a["lost"]), 6),
                needed_inward_edit=s["residual"][0],
                still_needs_inward_edit=s["residual"][1],
                raw_iou_pct=round(raw["score"]["iou"] * 100, 4) if raw else None,
                raw_lost_m2=round(raw["loss"], 6) if raw else None,
                raw_missed_corners=raw["score"]["misses"] if raw else None,
                raw_extra_corners=raw["score"]["extras"] if raw else None,
            )
        )
        if not edited:
            continue
        verify(prior.OUT / "photos" / (uid + ".png"), row["image"]["sha256"])
        w, h = [row["bounds"][i + 2] - row["bounds"][i] for i in (0, 1)]
        results.append(
            dict(
                id=uid,
                name=name,
                width=w,
                height=h,
                old=row["eave"],
                new=proposal["upper"] if proposal else row["eave"],
                raw=raw,
                human=dict(ring=ref["ring"], holes=ref["holes"]),
                turn=proposal["turn"] if proposal else None,
                start=proposal["start"] if proposal else None,
                marked=old["marked"],
                before=old,
                after=new,
                excess=[a["excess"], b["excess"]],
                remaining=s["residual"][1],
            )
        )
    if len(results) != 56:
        raise ValueError("Incomplete review set")
    results.sort(
        key=lambda r: (
            r["id"] != SWINBURNE,
            not r["turn"],
            r["id"] != SWEETLAND,
            not r["remaining"],
        )
    )
    with (OUT / "local.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (OUT / "examples.js").write_text(
        "const examples = " + json.dumps(results, separators=(",", ":"), allow_nan=False) + ";\n"
    )


if __name__ == "__main__":
    export()
