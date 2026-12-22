"""Report the untouched fourth survey separately from replayed roofs and partial human edits."""

import csv
import json
from collections import Counter
from unittest.mock import patch

import numpy as np

from ..scene_training import atomic_json
from . import evaluate_native_valleys as test
from . import report_aerial_valley_branches as report
from .prepare_parallel_folds import saved
from .train_valley_branches import matching

OUT = test.OUT
OLD, NEW = test.BEFORE, test.AFTER


def diagnose_original(rows, drawings):
    """Grade the opportunity after scoring; no evaluator mark is passed to the predictor."""
    lookup = {r["id"]: r for r in rows if r[NEW]["valley"]["missed"]}
    counts = Counter()
    policy = test.model.registered()["policy"]
    reader = test.original.base.trial.reference.references
    with test.geo.context(), test.geo.earlier.area(test.original.REPLAY) as key:
        for tile in sorted({r["tile"] for r in lookup.values()}):
            for uid, im, roof, g, refs, _, _ in reader(key, tile):
                if uid not in lookup:
                    continue
                before = drawings[uid][OLD]
                cand, form, weak, patch, prior = test.model.prepare(im, roof, g, before)
                base, _ = test.model.remove(before, cand, form, weak, patch, policy)
                scores = test.model.ranks(cand, patch, prior, form)
                relevant = [i for i, r in enumerate(cand) if not r["uid"]]
                pts = np.asarray([cand[i]["points"] for i in relevant]).reshape(-1, 2, 2)
                np.testing.assert_array_equal(
                    pts, np.asarray(drawings[uid]["proposals"]).reshape(-1, 2, 2)
                )
                pairs = matching(np.asarray(refs["valley"]).reshape(-1, 2, 2) * g, pts * g)
                for k, row in enumerate(pairs):
                    if k in lookup[uid][NEW]["valley"]["matches"]:
                        continue
                    valid = []
                    for j in np.flatnonzero(row):
                        i = relevant[j]
                        after = test.model.base.geometry.attach(base, cand[i], roof, g, scores[i])
                        if after is not None and test.model.base.previous.previous.valid(
                            after, roof, g
                        ):
                            valid.append(i)
                    if not row.any():
                        reason = "No candidate at the marked location"
                    elif not valid:
                        reason = "Candidate cannot join the current roof faces"
                    elif form[1] > policy["simpleMax"] or form[0] < policy["anyMin"]:
                        reason = "Whole-roof check withheld a drawable candidate"
                    elif not any(
                        scores[i] >= policy["cuts"][test.model.group(cand[i])] for i in valid
                    ):
                        reason = "Drawable line below its acceptance threshold"
                    else:
                        reason = "Another line took the first place on the roof"
                    counts[reason] += 1
    if sum(counts.values()) != sum(r[NEW]["valley"]["missed"] for r in rows):
        raise ValueError("Missing diagnosis")
    return dict(counts)


def main():
    rows = saved(OUT / "scores.json.gz")
    picture = {r["id"]: r for r in saved(OUT / "drawings.json.gz")}
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if (
        len(rows) != seal["roofs"]
        or set(picture) != {r["id"] for r in rows}
        or test.model.DIGEST(OUT / "drawings.json.gz") != seal["drawings"]
    ):
        raise ValueError("Unsigned results")
    fresh = [r for r in rows if r["panel"] == test.fresh]
    human = [r for r in rows if r["panel"] == "human"]
    replay = [r for r in rows if r["panel"] == test.original.REPLAY]
    prior = [r for r in rows if r["panel"] in test.geo.earlier.SHEETS]
    names = {
        r["id"]: r
        for r in json.loads(
            (test.original.OUT.parent / "roof-plane-network-v38/examples.json").read_bytes()
        )["local"]
    }
    data = {
        "New fourth survey": fresh,
        "Simple roofs in the fourth survey": [r for r in fresh if r["group"] in report.PLAIN],
        "Previous three survey areas": prior,
        "Simple roofs in the previous three areas": [
            r for r in prior if r["group"] in report.PLAIN
        ],
        "Original 23-valley test": replay,
        "Simple roofs in the original test": [r for r in replay if r["group"] in report.PLAIN],
        "Mooroolbark human edits": human,
    }
    if len(fresh) != seal["fresh"] or len(fresh) + len(prior) + len(human) + len(replay) != len(
        rows
    ):
        raise ValueError("Incomplete roster")
    with patch.multiple(report, NEW=NEW, OLD=OLD, OUT=OUT), test.geo.context():
        summaries = {k: report.summarize(v) for k, v in data.items()}
        breakdown = {
            k: report.summarize([r for r in fresh if r["group"] == k])
            for k in sorted({r["group"] for r in fresh})
        }
        local = {names[r["id"]]["address"]: report.summarize([r]) for r in human}
        ends = report.replay_geometry(replay)
        choices = report.choose_examples(
            fresh, replay, human, {u: r["address"] for u, r in names.items()}
        )
        report.gallery(choices, picture, "v49.1")
        local_gains = [(r, names[r["id"]]["address"]) for r in human if r["newlyMatched"]]
        if local_gains:
            report.gallery(local_gains, picture, "v49.1", "mooroolbark-recovery.jpg")
    guard = {k: report.aggregate(v, test.GUARD)["valley"] for k, v in data.items()}
    diagnosis = diagnose_original(replay, picture)
    examples = [{"id": r["id"], "panel": r["panel"], "title": title} for r, title in choices]
    atomic_json(
        OUT / "comparison.json",
        dict(
            groups=summaries,
            freshByShape=breakdown,
            local=local,
            replayEndpoints=ends,
            originalMisses=diagnosis,
            removalOnly=guard,
            examples=examples,
        ),
    )
    scene = names[next(q["id"] for q in examples if q["panel"] == "human")]
    viewer = scene["viewer"].replace("valleys=roofgeometry", "valleys=nativevalleys")
    fields = [
        "Roof",
        "Set",
        "Address",
        "Survey shape",
        "Reference complete",
        "Version",
        "Marked",
        "Misses",
        "False valleys",
        "Unconfirmed",
        "Full lines",
        "Covered metres",
        "Marked metres",
        "New matches",
        "Lost matches",
    ]
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for r in rows:
            for ver in (OLD, NEW):
                v = r[ver]["valley"]
                writer.writerow(
                    [
                        r["id"],
                        r["panel"],
                        names.get(r["id"], {}).get("address", ""),
                        r["group"],
                        r["complete"],
                        ver,
                        v["marked"],
                        v["missed"],
                        v["false"],
                        v["unconfirmed"],
                        v["full"],
                        round(v["coveredM"], 3),
                        round(v["markedM"], 3),
                        len(r["newlyMatched"]) if ver == NEW else "",
                        len(r["lostMatches"]) if ver == NEW else "",
                    ]
                )
    tr = json.loads((OUT / "training.json").read_bytes())
    se = json.loads((OUT / "selection-training.json").read_bytes())
    policy = json.loads((OUT / "calibration.json").read_bytes())
    active = ", ".join(k for k, v in policy["policy"]["cuts"].items() if v < 2) or "none"
    lines = [
        "# Native aerial valleys against v48.1",
        "",
        f"The fourth survey contains {len(fresh)} new roofs. Both models used the same RGB aerial and registered footprint. Every drawing was frozen before its reference was scored. The previous three survey areas and the original 23-valley set are replays for this version. The six Mooroolbark edits are partial, so only confirmed role conflicts count as false positives there.",
        "",
        "Automatic additions remain an optional preview. They recovered one full local mark, but added three false valleys on the new survey without recovering a mark there. The optional weak-valley filter removed four false positives on the previous 288 roofs and preserved every matched valley and all marked length across the four evaluation groups.",
        "",
        f"[Open {scene['address']} in Scenes]({viewer}) · [Open the weak-valley filter]({viewer.replace('valleys=nativevalleys', 'valleys=filtervalleys')}) · [Compare photographs and marked lines](comparison.jpg)",
        "",
        "## Valley accuracy",
        "",
        "Read each pair from v48.1 to v49.1.",
        "",
        *report.HEADER,
        *[report.table(k, s) for k, s in summaries.items()],
        "",
        "## New survey by roof shape",
        "",
        *report.HEADER,
        *[report.table(k, s) for k, s in breakdown.items()],
        "",
        "## Mooroolbark addresses",
        "",
        *report.HEADER,
        *[report.table(k, s) for k, s in local.items()],
        "",
        "## Which valleys can reach a matching proposal",
        "",
        "| Roofs | Newly matched | Earlier matches lost | Remaining misses with a matching proposal | Remaining misses without one |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, s in summaries.items():
        lines.append(
            f"| {k} | {s['recovered']} | {s['lost']} | {s['missedWithCandidate']} | {s['missedWithoutCandidate']} |"
        )
    lines.extend(
        [
            "",
            "## Original 23 by endpoint location",
            "",
            "| Endpoint locations | Marked | Lines matched, before → after | Still missed with a proposal | No matching proposal |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, s in ends.items():
        lines.append(
            f"| {k} | {s['marked']} | {s['before']} → {s['after']} | {s['skipped']} | {s['absent']} |"
        )
    lines.extend(
        [
            "",
            "## Effect of withholding weak valleys alone",
            "",
            "The same frozen roofs were also drawn with additions disabled. This shows which changes come from removing weak lines.",
            "",
            "| Set | Misses | False valleys | Marked metres covered |",
            "|---|---:|---:|---:|",
        ]
    )
    for k, metric in guard.items():
        b = summaries[k]["before"]["valley"]
        lines.append(
            f"| {k} | {b['missed']} → {metric['missed']} | {b['false']} → {metric['false']} | {b['coveredM']:.2f} → {metric['coveredM']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Why original marks remain missing",
            "",
            "| Reason after scoring | Misses |",
            "|---|---:|",
            *[f"| {k} | {v} |" for k, v in diagnosis.items()],
        ]
    )
    lines.extend(
        [
            "",
            "## Fit and measurement",
            "",
            f"The image classifier fitted {len(tr['trainingIds']):,} roof photographs and selected a training epoch on {len(tr['epochIds'])} other buildings. The training strips include {tr['counts'][1]:,} valley examples and {tr['counts'][2]:,} crests, including geometric perturbations. The model estimates the direction of illumination from the original photo, then compares the narrow strip on each side of a candidate. The selector fitted {se['rows']:,} physically drawable alternatives on {len(se['trainingIds']):,} roofs, including 165 additional valley roofs. Training stages can share development buildings. All final evaluation buildings are disjoint from the training and calibration roofs.",
            "",
            f"Thresholds were selected on {len(policy['ids'])} separate calibration buildings. The experimental setting allowed up to two additional false valleys on complex roofs for each additional true match, while protecting simple roofs and previously matched crests. The admitted drawing groups were {active}. On calibration the change in misses was {int(policy['delta'][5]):+d}, false positives {int(policy['delta'][1]):+d}, and length {policy['delta'][2]:+.2f} m. A roof can receive one new line. Older weak lines can move to review. Adjacent faces must support a new line along its complete length.",
            "",
            "A mark counts as missed unless a same-role line passes the paired match. A full line requires 90% mutual coverage. Covered length counts the portions of marked lines within 0.5 m of the predicted role, so a short or offset drawing can contribute length while still counting as a miss. Simple roofs have no surveyed valley or hip and at most one ridge.",
            "",
            "[Per-roof results](per-roof.csv) · [Machine-readable measurements](comparison.json) · [Drawing receipt](drawing-seal.json) · [New survey and imagery sources](source.json) · [Image training](training.json) · [Executed training recipe](photo-training-source.py.gz) · [Selection training](selection-training.json) · [Calibration](calibration.json) · [First trial on 288 then-fresh roofs](../aerial-valleys-v49/README.md)",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    for k, s in summaries.items():
        print(report.table(k, s), flush=True)


if __name__ == "__main__":
    main()
