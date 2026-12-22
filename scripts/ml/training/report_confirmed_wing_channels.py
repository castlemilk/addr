"""Compare three frozen valley drawings and show the local correction alongside the new survey."""

import csv
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from ..scene_training import atomic_json
from . import evaluate_confirmed_wing_channels as run
from .prepare_parallel_folds import saved
from .report_bend_valleys import crop
from .report_roof_junction_completion import COLORS, aggregate
from .report_roof_shapes import GROUPS
from .report_roof_structure import font

OUT = run.OUT
CAMBRIDGE = "37ff5c02f77869d5"
NEW = "Final unseen survey"
FIRST = "First two survey areas"
LOCAL = "Mooroolbark human edits"
INPUTS = ("Aerial", "Aerial and laser")
METRICS = ("missed", "false", "full", "coveredM")


def summarize(rows):
    result = {"roofs": len(rows)}
    for versions in run.VERSIONS:
        for v in versions:
            result[v] = aggregate(rows, v)
        new = versions[-1]
        result[new].update(
            actions=dict(Counter(q for r in rows for q in r["changes"][new])),
            revisedRoofs=sum(bool(r["changes"][new]) for r in rows),
            proposalsForReview=sum(r["review"][new] for r in rows),
            roofsForReview=sum(r["review"][new] > 0 for r in rows),
        )
    return result


def photo_row(paper, y, r, drawing, old, new, label):
    w, h, gap = 286, 230, 13
    survey = r["panel"] != "human"
    original = run.base.trial.reference.references
    pen = ImageDraw.Draw(paper)
    ink = "#20322b"
    pen.text((gap, y), label, fill=ink, font=font(19, True))
    a, b = r[old]["valley"], r[new]["valley"]
    regained = sorted(set(b["matches"]) - set(a["matches"]))
    columns = (
        "Original aerial",
        old.split()[0],
        new.split()[0],
        "Survey" if survey else "Human edit",
    )
    with run.roster.registered(), run.base.roster.area(r["panel"]) as key:
        reader = original if survey else run.base.trial.reference.references
        for uid, im, roof, g, refs, complete, _ in reader(key, r["tile"]):
            if uid != r["id"]:
                continue
            if bool(complete) != survey:
                raise ValueError("Unexpected reference coverage")
            bounds = np.array(roof.bounds) + np.array([-1, -1, 1, 1]) * 1.15 / g
            src, origin, step = crop(im, bounds, (w, h))
            for col, version in enumerate((None, old, new, "ref")):
                x = gap + col * (w + gap)
                pen.text((x, y + 32), columns[col], fill=ink, font=font(16, True))
                img = src.copy()
                brush = ImageDraw.Draw(img)
                if version:
                    for k, color in COLORS.items():
                        paths = (
                            refs[k]
                            if version == "ref"
                            else [q["points"] for q in drawing[version]["lines"] if q["kind"] == k]
                        )
                        for path in paths:
                            points = [tuple(p) for p in (np.asarray(path) - origin) / step]
                            brush.line(points, fill=ink, width=5 if k == "valley" else 3)
                            brush.line(points, fill=color, width=3 if k == "valley" else 1)
                if regained:
                    mid = (np.mean(refs["valley"][regained[0]], axis=0) - origin) / step
                    cx, cy = mid
                    brush.ellipse((cx - 18, cy - 18, cx + 18, cy + 18), outline="#fbd773", width=2)
                paper.paste(img, (x, y + 58))
            break
        else:
            raise ValueError("No registered original image")
    pen.text(
        (gap, y + h + 66),
        f"Missed valleys {a['missed']} → {b['missed']}      False valleys {a['false']} → {b['false']}      "
        f"Marked valley length covered {a['coveredM']:.2f} → {b['coveredM']:.2f} m",
        fill=ink,
        font=font(15),
    )


def gallery(local, fresh, drawings):
    a, _, b = run.VERSIONS[1]

    def difference(r, k):
        return r[b]["valley"][k] - r[a]["valley"][k]

    gains = [r for r in fresh if difference(r, "missed") < 0 and difference(r, "false") <= 0]
    gain = (
        sorted(gains, key=lambda r: (difference(r, "coveredM"), r["id"]))[len(gains) // 2]
        if gains
        else None
    )
    pool = [
        r
        for r in fresh
        if r is not gain and (difference(r, "missed") > 0 or difference(r, "false") > 0)
    ]
    choices = [(local, run.first.AERIAL, run.AERIAL, "29 Cambridge Road, Mooroolbark  ·  aerial")]
    if gain:
        choices.append((gain, a, b, "New survey  ·  recovered valley  ·  aerial and laser"))
    if pool:
        loss = max(
            pool,
            key=lambda r: (
                difference(r, "missed"),
                difference(r, "false"),
                -difference(r, "coveredM"),
                r["id"],
            ),
        )
        choices.append((loss, a, b, "New survey  ·  remaining error  ·  aerial and laser"))
    if len(choices) == 1:
        reduced = [r for r in fresh if difference(r, "false") < 0]
        sample = min(
            reduced or fresh,
            key=lambda r: (difference(r, "false"), -r[b]["valley"]["missed"], r["id"]),
        )
        choices.append((sample, a, b, "New survey  ·  aerial and laser"))
    paper = Image.new("RGB", (4 * 286 + 5 * 13, 90 + len(choices) * 315 + 24), "#f8f6ef")
    pen = ImageDraw.Draw(paper)
    pen.text((13, 9), "What changed in the valley drawing", fill="#20322b", font=font(25, True))
    for j, (k, color) in enumerate(COLORS.items()):
        x = 14 + j * 110
        pen.line((x, 62, x + 23, 62), fill="#20322b", width=7)
        pen.line((x, 62, x + 23, 62), fill=color, width=4)
        pen.text((x + 28, 52), k.capitalize(), fill="#20322b", font=font(15))
    pen.ellipse((350, 54, 366, 70), outline="#997000", width=2)
    pen.text((373, 52), "Recovered marked valley", fill="#20322b", font=font(15))
    for i, (r, old, new, title) in enumerate(choices):
        photo_row(paper, 90 + 315 * i, r, drawings[r["id"]], old, new, title)
    pen.text(
        (13, paper.height - 23),
        "Mooroolbark original and saved human edits  ·  Swiss photographs and survey © swisstopo",
        fill="#20322b",
        font=font(13),
    )
    paper.save(OUT / "valleys.jpg", quality=95, subsampling=0)
    return [
        dict(roof=r["id"], panel=r["panel"], before=old, after=new, title=t)
        for r, old, new, t in choices
    ]


def metrics_line(name, s, mode, role):
    versions = run.VERSIONS[mode]

    def triple(k):
        v = [s[m][role][k] for m in versions]
        return " → ".join(f"{q:,.2f}" if k.endswith("M") else f"{q:,}" for q in v)

    return (
        f"| {name} | {s['roofs']} | {INPUTS[mode]} | {s[versions[-1]][role]['marked']:,} | "
        + " | ".join(triple(k) for k in METRICS)
        + f" | {s[versions[-1]][role]['markedM']:,.2f} |"
    )


HEADER = [
    "| Set | Roofs | Inputs | Marked lines | Misses | False positives | Full lines | Length covered (m) | Marked length (m) |",
    "|---|---:|---|---:|---:|---:|---:|---:|---:|",
]


def main():
    rows = saved(OUT / "scores.json.gz")
    drawings = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if (
        len(rows) != seal["roofs"]
        or set(drawings) != {r["id"] for r in rows}
        or run.model.DIGEST(OUT / "drawings.json.gz") != seal["drawings"]
    ):
        raise ValueError("Unverified predictions")
    fresh = [r for r in rows if r["panel"] == run.roster.AREA]
    if len(fresh) != seal["fresh"] or not all(r["complete"] for r in fresh):
        raise ValueError("Incomplete new survey")
    replays = {*run.base.roster.SHEETS, run.first.prior.AREA}
    groups = {NEW: fresh, FIRST: [], "Previous three surveys": [], "Earlier surveys": [], LOCAL: []}
    for r in rows:
        area = r["panel"]
        if area == run.roster.AREA:
            continue
        group = (
            LOCAL
            if area == "human"
            else FIRST
            if area in run.first.roster.SHEETS
            else "Previous three surveys"
            if area in replays
            else "Earlier surveys"
        )
        groups[group].append(r)
    local = groups[LOCAL]
    local_register = json.loads(
        (run.first.OUT.parent / "roof-plane-network-v38" / "examples.json").read_bytes()
    )["local"]
    names = {e["id"]: e["address"] for e in local_register}
    viewer = next(
        e["viewer"].replace("valleys=roofgeometry", "valleys=confirmedchannels")
        for e in local_register
        if e["id"] == CAMBRIDGE
    )
    summary = {k: summarize(rs) for k, rs in groups.items()}
    families = {k: summarize([r for r in fresh if r["group"] == k]) for k in GROUPS}
    addresses = {names[r["id"]]: summarize([r]) for r in local}
    examples = gallery(next(r for r in local if r["id"] == CAMBRIDGE), fresh, drawings)
    audit = json.loads((run.first.OUT / "missed-valley-audit.json").read_bytes())
    final_audit = json.loads((OUT / "missed-valley-audit.json").read_bytes())
    seal_hash = run.model.DIGEST(OUT / "drawing-seal.json")
    if final_audit["seal"] != seal_hash:
        raise ValueError("Miss audit used a different drawing")
    atomic_json(
        OUT / "comparison.json",
        dict(
            groups=summary,
            freshByShape=families,
            localByAddress=addresses,
            examples=examples,
            missedValleyProposals=final_audit["groups"],
            seal=seal_hash,
        ),
    )
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Roof",
                "Area",
                "Survey shape",
                "Complete survey",
                "Model",
                "Line type",
                "Marked",
                "Missed",
                "False",
                "Full",
                "Metres covered",
                "Marked metres",
                "Unconfirmed",
                "Proposals for review",
            ]
        )
        for r in rows:
            for mode, versions in enumerate(run.VERSIONS):
                if mode and r["panel"] == "human":
                    continue
                for v in versions:
                    for role in COLORS:
                        q = r[v][role]
                        w.writerow(
                            [
                                r["id"],
                                r["panel"],
                                r["group"],
                                r["complete"],
                                v,
                                role,
                                q["marked"],
                                q["missed"],
                                q["false"],
                                q["full"],
                                round(q["coveredM"], 3),
                                round(q["markedM"], 3),
                                q["unconfirmed"],
                                r["review"].get(v, ""),
                            ]
                        )
    lines = [
        "# Valley coverage across roof shapes",
        "",
        "Read each sequence from v47 to v48 to v48.1. The final test uses 96 buildings on a third survey sheet. Model settings and predictions were frozen before its marked roof lines were opened. The first two areas were already scored during v48 development.",
        "",
        "A new valley can meet the middle of a continuous ridge. The scanner also tests the two valleys and ridge of a projecting gable as a group. The final model uses a crop along the proposed valley and the signed laser-height profile, when available, to check v48 changes. On the 290 calibration roofs, aerial-only changes lacked enough evidence for automatic acceptance. Scenes shows those proposals for review.",
        "",
        f"[Open 29 Cambridge in Scenes]({viewer}) · [Compare the drawings](valleys.jpg)",
    ]
    for role, title in (("valley", "Valleys"), ("all", "Ridges, hips and valleys together")):
        lines += ["", "## " + title, "", *HEADER]
        for k, s in summary.items():
            for mode in (0,) if k == LOCAL else (0, 1):
                lines.append(metrics_line(k, s, mode, role))
    lines += ["", "## Valley results by shape on the third survey", "", *HEADER]
    for k, s in families.items():
        if s["roofs"]:
            for mode in (0, 1):
                lines.append(metrics_line(k, s, mode, "valley"))
    old, _, new = run.VERSIONS[1]
    lines.extend(
        ["", "The extra false valleys on the third survey came from these roof shapes.", ""]
    )
    for shape, s in families.items():
        old_count, new_count = s[old]["valley"]["false"], s[new]["valley"]["false"]
        if new_count > old_count:
            lines.append(
                f"- {shape} gained {new_count - old_count} false {'valley' if new_count - old_count == 1 else 'valleys'} across {s['roofs']} roofs with laser heights."
            )
    lines += ["", "## Mooroolbark human edits", "", *HEADER]
    lines.extend(metrics_line(k, s, 0, "valley") for k, s in addresses.items())
    lines += [
        "",
        "## Roof faces, apexes and review",
        "",
        "| Set | Inputs | Matched faces, v47 → v48 → v48.1 | Marked faces | Matched apexes, v47 → v48 → v48.1 | Marked apexes | Roofs revised by v48.1 vs v47 | v48.1 proposals for review |",
        "|---|---|---|---:|---|---:|---:|---:|",
    ]
    for k, s in summary.items():
        for mode in (0,) if k == LOCAL else (0, 1):
            versions = run.VERSIONS[mode]
            new = s[versions[-1]]
            face = " → ".join(str(s[v]["faces"]["matched"]) for v in versions)
            apex = " → ".join(str(s[v]["apex"]["matched"]) for v in versions)
            lines.append(
                f"| {k} | {INPUTS[mode]} | {face} | {new['faces']['marked']} | {apex} | {new['apex']['marked']} | {new['revisedRoofs']} | {new['proposalsForReview']} |"
            )
    lines.extend(
        [
            "",
            "## Where the model missed a valley",
            "",
            "After scoring, each missed mark was checked against every branch and projecting-gable suggestion. Some proposed lines can match the same mark, so a match here is an opportunity for the selector to examine.",
            "",
            "| Set | Inputs | Missed marked valleys | Matching proposal exists | No matching proposal |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for label, key in ((NEW, "new survey roofs"), (LOCAL, "local human edits")):
        for mode, versions in enumerate(run.VERSIONS):
            stats = final_audit["groups"][key].get(versions[-1])
            if stats:
                if stats["missed"] != summary[label][versions[-1]]["valley"]["missed"]:
                    raise ValueError("Miss ledger does not match frozen scores")
                lines.append(
                    f"| {label} | {INPUTS[mode]} | {stats['missed']} | {stats['withProposal']} | {stats['withoutProposal']} |"
                )
    survey_audit = audit["groups"]["new survey roofs"][run.first.MEASURED]
    lines += [
        "",
        "## What the measurements cover",
        "",
        "Swiss surveys cover the complete roof. At the six Mooroolbark roofs the human edits are partial. Only a confirmed role conflict counts as false there. A full line covers at least 90% of both the reference and its assigned same-role prediction within 0.5 m. Covered metres can increase when a predicted line is still too short to qualify as a match. Suggestions awaiting review contribute nothing to the automated scores.",
        "",
        "The branch model and the projecting-gable model used 700 training roofs. Calibration used 290 separate roofs. The image classifier used labelled crops from the training split. On the third survey both imagery-only and height-assisted runs used the same frozen buildings. Roof-shape groups were assigned from the survey only after prediction.",
        "",
        f"In the first two areas, {survey_audit['withoutProposal']} of {survey_audit['missed']} valleys missed by the height-assisted v48 model had no matching proposed line. [First-trial report](../README.md) · [Candidate audit](../missed-valley-audit.json)",
        "",
        "[Per-roof results](per-roof.csv) · [Results by shape and address](comparison.json) · [Missed-line audit](missed-valley-audit.json) · [Frozen drawing receipt](drawing-seal.json) · [Source aerials and survey](source.json) · [Laser tiles](height-sources.json)",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
