"""Local review of original aerials, separate masks and the fixed scoring frame."""

import json
import os
from pathlib import Path

from . import assess_surface_roles as score
from . import audit_surface_roles as audit
from . import group_surface_roles as grouping
from . import judge_surface_roles as trial
from .reserve_surface_roles import OUT, PACKET, read

VIEW = OUT / "index.html"
TEMPLATE = Path(__file__).with_name("review_surface_roles.html")
NOTES = OUT / "observations.json"


def path(name):
    return os.path.relpath(name, OUT)


def feature(z):
    return {k: z[k] for k in ("layers", "final", "surfaces", "alignment")}


def make():
    packet = read(PACKET)
    answers = read(score.fit.RESULT)
    items = read(score.ITEMS)
    old = read(trial.pred.PRED)
    notes = read(NOTES)
    review = {}
    for k, item in items.items():
        source = packet["photos"][k]
        title = item["name"].split(" · ")[-1]
        row = packet["rows"][k]
        name = "Mooroolbark" if title.startswith(("win-", "mooroolbark-")) else title
        layers = feature(answers["local"][k])
        review[k] = dict(
            **layers,
            name=name,
            picture=path(source["photo"]),
            g=row["g"],
            note=notes.get(k, ""),
            base=row["start"],
            trial=old[k]["final"],
            reference=item["truth"],
            values=item["values"],
            group=item["group"],
            priority=item["priority"],
        )
    detections = read(audit.STATS)["scoped"]["detail"]
    frames = read(score.fit.archive.ARCHIVE)
    for t in read(score.REF)["rows"]:
        k = t["id"]
        result = answers["archive"][k]
        review[k] = dict(
            **feature(result["scoped"]),
            name="Separate roof levels",
            group="levels",
            priority=False,
            picture=path(t["photo"]),
            note=notes.get(k, t["note"]),
            g=t["g"],
            base=frames[k]["start"],
            trial=result["first"]["final"],
            reference=t["full"],
            target=t["parts"],
            found=detections[k],
        )
    cluster = read(grouping.LOCK)["groups"]
    for k, v in review.items():
        nested = cluster[k]["nested"]
        if nested:
            children = {item["mask"] for item in nested}
            v["layers"] = [t for i, t in enumerate(v["layers"]) if i not in children]
            v["note"] += (
                " The review groups nested outlines under the larger cover. Original scores are unchanged."
            )
    return review


def render(review):
    return TEMPLATE.read_text().replace(
        "__REVIEW__",
        json.dumps(review, separators=(",", ":"), allow_nan=False).replace("</", "<\\/"),
    )


if __name__ == "__main__":
    report = make()
    # The structured predictions and scores are sealed separately, so only
    # store photo-relative overlays once, directly in this offline viewer.
    VIEW.write_text(render(report))
    print(VIEW, len(report))
