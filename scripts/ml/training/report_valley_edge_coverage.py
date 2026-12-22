"""Publish images and the paired coverage comparison, including the untouched confirmation roofs."""

from pathlib import Path

import numpy as np

from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from . import evaluate_valley_edge_coverage as study
from . import report_valley_edge_routes as first
from .prepare_parallel_folds import saved

V = study.V
OUT = study.OUT


def main():
    result = study.first.prior.earlier.read(OUT / "comparison.json")
    earlier = study.first.prior.earlier.read(first.OUT / "comparison.json")
    train = study.first.prior.earlier.read(OUT / "training.json")
    panels = result["panels"]
    rows = saved(OUT / "scores.json.gz")
    data = study.drawings()

    def change(r):
        return first.changes(r, V)

    loc = [r for r in rows if r["panel"] == "human"]
    confirm = [r for r in rows if r["panel"] == "confirmation"]
    src = next(r for r in loc if r["id"] == "37ff5c02f77869d5")
    if any(r["changes"] for r in loc):
        src = max((r for r in loc if r["changes"]), key=change)
    gain = max(confirm, key=lambda r: (change(r)[0], change(r)[1], change(r)[2]))
    difficult = max(
        (r for r in confirm if r["id"] != gain["id"]),
        key=lambda r: (change(r)[3], -change(r)[1], r[V[1]]["missed"]),
    )
    first.graphic(
        [src, gain, difficult],
        data,
        versions=V,
        sources=study.files,
        destination=OUT / "before-after.jpg",
    )
    names = {o["id"]: s["id"] for _, s, o, *_ in human_cases(Path("data"))}
    address = first.NAMES[src["id"]]
    viewer = first.url(names[src["id"]], src["id"], "valleycoverage")
    atomic_json(
        OUT / "examples.json",
        dict(
            local=dict(id=src["id"], address=address, viewer=viewer),
            selectedSurvey=gain["id"],
            difficulty=difficult["id"],
        ),
    )
    ci = result["confirmationTilePaired95"]
    prev = earlier["panels"]["fresh"]
    after = panels["confirmation"][V[1]]
    replay = (
        study.first.prior.earlier.read(OUT / "training-replay.json")
        if (OUT / "training-replay.json").exists()
        else None
    )
    replay_note = []
    if replay and replay["checkpoint"] == study.model.first.digest(study.model.CARD):
        a, b = [replay["totals"][v] for v in V]
        replay_note = [
            f"Across the original 1,191 training gaps, replaying the fitted model moved automatic matches from {int(a['matched'])} to {int(b['matched'])}, full lines from {int(a['full'])} to {int(b['full'])}, and covered length from {a['coveredM']:.2f} to {b['coveredM']:.2f} m. The model gained {replay['newlyMatched']} matches and lost {replay['lostMatches']}. These in-sample results measure the fitted model on its own training examples. [Training replay](training-replay.json)",
            "",
        ]
    case_note = []
    orig = next(
        o
        for o in study.first.prior.run.human.references(("human", "Mooroolbark", ""))
        if o[0] == src["id"]
    )
    if len(orig[4]["valley"]) == 1 and len(src["changes"]) == 1:
        ref = np.asarray(orig[4]["valley"][0]) * orig[3]
        change = src["changes"][0]
        errors = []
        for version in V:
            line = next(
                (
                    q["points"]
                    for q in data["human", src["id"]][version]["lines"]
                    if q["id"] == change["id"]
                ),
                None,
            )
            if line is None:
                break
            xy = np.array(line) * orig[3]
            errors.append(
                np.linalg.norm(
                    min((xy, xy[::-1]), key=lambda seg: np.linalg.norm(ref - seg, axis=1).sum())
                    - ref,
                    axis=1,
                )
            )
        if len(errors) == 2:
            a, b = errors
            case_note = [
                f"At {address}, the endpoint errors against the edit went from {a[0]:.2f} to {b[0]:.2f} m and from {a[1]:.2f} to {b[1]:.2f} m. The drawn line covers {src[V[1]]['coveredM']:.2f} m of the {src[V[1]]['markedM']:.2f} m mark.",
                "",
            ]
    c_new = sum(len(set(r[V[1]]["matches"]) - set(r[V[0]]["matches"])) for r in confirm)
    c_lost = sum(len(set(r[V[0]]["matches"]) - set(r[V[1]]["matches"])) for r in confirm)
    actions = panels["confirmation"]["actions"]
    with_candidate = panels["confirmation"]["missedWithCandidate"]
    doc = [
        "# Higher-coverage valley drawing",
        "",
        f"The first v36 trial drew the same valleys as v35.1 on the six Mooroolbark edits and 918 Swiss roofs. Its candidate search found a matching option for {prev['missedWithCandidate']} of the {prev[V[0]]['missed']} survey misses. The v36.1 trial learns to recognise a genuine valley before deciding whether it is a separate branch or another proposed drawing of an existing one. Training gives extra weight to ridges, shadows and wrong endpoints that the classifier initially scored highly.",
        "",
        "Each pair in the table reads v35.1 → v36.1. The first two Swiss sheets were reused. The last sheet was held back until the higher-coverage weights and automatic drawings had been frozen.",
        "",
        "| Comparison | Roofs | Marked valleys | Full strokes | Covered / marked length (m) | Misses | Confirmed false | Both ends within 0.5 m |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *[
            first.row_md(name, panels[key], V)
            for name, key in (
                ("Mooroolbark human edits", "Mooroolbark"),
                ("First two Swiss sheets, replay", "first 918"),
                ("Third Swiss sheet, untouched confirmation", "confirmation"),
            )
        ],
        "",
        f"The local edits leave {panels['Mooroolbark'][V[0]]['unconfirmed']} → {panels['Mooroolbark'][V[1]]['unconfirmed']} other strokes unconfirmed. Each full line matches at least 90% in both directions in one continuous stroke. Length is the union of correctly oriented stretches within 0.5 m of the reference. The final column requires both endpoints to land within 0.5 m.",
        "",
        *case_note,
        f"The confirmation drawings recovered {c_new} previously missed valleys and lost {c_lost} earlier matches. The model repositioned {actions.get('replace', 0)} existing strokes and added {actions.get('add', 0)} separate branches. The production default remains v33.2. The two new versions are available in the scene comparison.",
        "",
        *replay_note,
        f"On the untouched sheet, {after['missed'] - with_candidate} of {after['missed']} remaining misses had no matching candidate. The other {with_candidate} had a matching option available. A paired bootstrap across its aerial tiles gives a 95% interval of {ci['fullValleys'][0]:+.0f} to {ci['fullValleys'][1]:+.0f} for the change in full strokes, {ci['coveredM'][0]:+.1f} to {ci['coveredM'][1]:+.1f} m for covered length, {ci['missed'][0]:+.0f} to {ci['missed'][1]:+.0f} for misses and {ci['false'][0]:+.0f} to {ci['false'][1]:+.0f} for false positives.",
        "",
        "![Original roof aerials, before and after drawings, and reference valleys](before-after.jpg)",
        "",
        f"The new scoring model was fitted on the five training tiles. It used {train['calibrationRoofs']} other roofs to select the operating point. The third test sheet shares no tiles or building IDs with training, calibration or either of the earlier test areas. Human edits supplied evaluation only. Swiss imagery and survey geometry are © swisstopo.",
        "",
        f"[Open {address} in the scene viewer]({viewer}) · [All paired scores](per-roof.csv) · [Confirmation metrics and intervals](comparison.json) · [Training and calibration](training.json) · [Source imagery and survey](source.json) · [Frozen drawings](drawing-seal.json) · [Original 1,191 training gaps and v36 evaluation](../README.md)",
    ]
    (OUT / "README.md").write_text("\n".join(doc) + "\n")
    first.main()


if __name__ == "__main__":
    main()
