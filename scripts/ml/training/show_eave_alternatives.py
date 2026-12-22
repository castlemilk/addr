"""Build a read-only review queue. Follow-up ideas never replace a tested result."""

import json
import os
from pathlib import Path

from shapely import Point, Polygon
from shapely.affinity import translate
from shapely.ops import nearest_points

from . import freeze_eave_alternatives as trial
from .prepare_eave_alternatives import CACHE, OUT, base, digest, parent, read, save

FIRST = (
    "B11",
    "B04",
    "B02",
    "B26",
    "B17",
    "B29",
    "B30",
    "R16",
    "6B72A286",
    "423A921D-11",
    "H08",
    "B25",
    "B12",
)
REFERENCE = "609d7659c4db3dcca5d22122d9629b613408309b10ed244c92ff510fd0f308d7"


def outline(v, mode):
    return v["actions"][mode]["proposal"] or v["p"]


def largest_gap(points, target, g, score):
    """Locate the same discrete Hausdorff distance that the locked scorer reports."""
    if target is None:
        return []
    a, b = Polygon(points).exterior, target.exterior
    pairs = (
        nearest_points(Point(xy), other)
        for ring, other in ((a, b), (b, a))
        for xy in ring.coords[:-1]
    )
    start, end = max(pairs, key=lambda pair: pair[0].distance(pair[1]))
    if round(start.distance(end) * g, 4) != score["maxM"]:
        raise ValueError("Gap marker differs from the measured distance")
    return [start.coords[0], end.coords[0]]


def card(v, mark, photo, name, kind, diagnostic, disputed):
    h, w, _ = base.photo(photo, v["sha"]).shape
    if mark and mark["sha"] != v["sha"]:
        raise ValueError("Wrong visual trace")
    trace = (mark or {}).get("points") or []
    target = Polygon(trace) if trace and mark["confidence"] != "low" else None
    tested = outline(v, "chosen")
    previous = outline(v, "review")
    change = previous != tested

    def grade(p):
        return parent.judge.measure(Polygon(p), target, v["g"]) if target is not None else None

    initial = grade(tested)
    second, third = previous, tested
    labels = ["Earlier trial", "New selection"]
    status = "Check source"
    detail = "The same outline was retained. Check the corners against the unmarked image."
    if change:
        status = "Changed drawing"
        detail = (
            v["actions"]["chosen"]["reason"].capitalize()
            + ". Confirm both ends on the original photo."
        )
    if initial and initial["maxM"] > 0.35 and initial["iou"] >= 0.90:
        status = "Hidden gap"
        detail = "Overlap exceeds 90%. The largest boundary gap still exceeds 35 cm."
    if initial and initial["maxM"] <= 0.35:
        status = "Within 35 cm"
        detail = "This drawing falls within 35 cm of the visual trace."
    if v["actions"]["review"]["proposal"] and not change:
        second = v["p"]
        labels[0] = "Submitted"
    if not initial and kind in ("Fixed sample", "Disagreements"):
        status = "Unresolved"
        detail = (
            "The reader could not support one footprint. Do not reuse this drawing as a label."
        )
    if disputed:
        status = "Scope dispute"
        detail = "The visual trace includes another mapped record. Keep the unit boundaries separate and hold the correction."
    if kind == "Simulated extension":
        status = "Lost repair"
        detail = "The side was extended by 1 m for this test. The earlier correction reached the eave. The new check withheld it because of a competing parallel edge."
    elif diagnostic:
        if diagnostic["sha"] != v["sha"]:
            raise ValueError("Wrong follow-up")
        status = "Check whole shift"
        second = tested
        labels = ["Tested drawing", "Shift to review"]
        if diagnostic["blocked"] == "ambiguous offset":
            q = translate(Polygon(v["p"]), *(t / v["g"] for t in diagnostic["shift"]))
            third = list(q.exterior.coords)
            detail = "Only one search direction found this position. The full outline fits all four visible eaves. Check the opposite ends before accepting it."
            labels[1] = "Unconfirmed shift"
        elif diagnostic["blocked"]:
            status = "Mapped conflict"
            second, third = v["p"], tested
            labels = ["Submitted", "Tested drawing"]
            detail = "The proposed shift overlaps a mapped record. It was withheld. Verify the building and roof levels."
        else:
            third = diagnostic["proposal"]
            detail = "The opposite eaves support moving the whole outline. The proposed shift preserves its width and area."
    elif target is not None and not disputed and initial["maxM"] > 0.35:
        alternatives = [q for q in v["options"] if grade(q["proposal"])["maxM"] <= 0.35]
        if alternatives:
            q = min(alternatives, key=lambda q: grade(q["proposal"])["maxM"])
            second, third = tested, q["proposal"]
            labels = ["Tested drawing", "Skipped option"]
            status = "Skipped fit"
            detail = f"The {abs(q['move']):.2f} m side adjustment was available. The score was {q['score']:.2f} against the 0.85 cutoff. The option was found during review."
    scores = [grade(second), grade(third)]
    return dict(
        name=name,
        group=kind,
        uid=v["uid"],
        site=v["site"],
        status=status,
        sha=v["sha"],
        g=v["g"],
        src=os.path.relpath(photo, OUT),
        width=w,
        height=h,
        labels=labels,
        points=[second, third],
        scores=scores,
        gaps=[
            largest_gap(p, target, v["g"], score)
            for p, score in zip((second, third), scores, strict=True)
        ],
        hidden=bool(
            kind in ("Fixed sample", "Disagreements")
            and initial
            and initial["iou"] >= 0.90
            and initial["maxM"] > 0.35
        ),
        reference=trace,
        detail=detail,
        confidence=(mark or {}).get("confidence", "unscored"),
        note=(mark or {}).get("note", ""),
        uncertain=(mark or {}).get("uncertain", ""),
        diagnostic=labels[1] in ("Unconfirmed shift", "Shift to review", "Skipped option"),
    )


def lost_repairs(report, controls, archive):
    """Replay lost side corrections on their exact inputs, separate from real submissions."""
    for case in report["cases"]["archive_outward"]:
        values = case["values"]
        if not values["review"]["maxM"] <= 0.35 < values["chosen"]["maxM"]:
            continue
        (uid,) = (k for k in controls if k[3:11] == case["code"])
        mark = controls[uid]
        _, rgb, z = next(parent.judge.old_pixels([mark]))
        g = archive[uid]["g"]
        kind, p = list(parent.judge.distort(Polygon(mark["points"]), g))[case["index"]]
        if kind != case["kind"]:
            raise ValueError("Wrong simulated displacement")
        name = f"{case['code']}-{case['index']}"
        v = trial.record(
            uid,
            "simulation",
            name,
            p,
            rgb,
            g,
            [],
            trial.current(p, rgb, g, z, [], base.weights()),
            trial.training.load(),
            site=archive[uid]["site"],
        )
        photo = base.audit.frozen.data.CHIPS / (uid + ".png")
        view = card(v, mark, photo, name, "Simulated extension", None, False)
        for score, mode in zip(view["scores"], ("review", "chosen"), strict=True):
            if any(values[mode][k] != a for k, a in score.items()):
                raise ValueError("Lost repair differs from frozen score")
        yield view


def main():
    trial.verify()
    if read(trial.LOCK) != trial.signature() or digest(OUT / "report.json") != REFERENCE:
        raise ValueError("Check predictions and scores")
    report = read(OUT / "report.json")
    if report["labels"] != digest(OUT / "independent.json") or report["controls"] != digest(
        OUT / "controls.json"
    ):
        raise ValueError("Changed visual evidence")
    fresh = {r["code"]: r for r in read(OUT / "independent.json")}
    checks = read(parent.FIRST / "disputes.json")
    old = {r["uid"]: r["code"] for r in checks}
    names = {r["code"]: r for r in read(parent.FIRST / "stress-read.json")}
    confirm = {r["code"]: r for r in read(parent.OUT / "blind-read.json")}
    earlier = read(parent.OUT / "report.json")["scopes"]
    control = {r["uid"]: r for r in read(base.PRIOR / "visual-checks.json")}
    proposed = {
        r["code"]: r for s in ("translation", "wide") for r in read(OUT / (s + ".json"))["cases"]
    }
    queue = []
    drawings = read(OUT / "predictions.json")
    for v in drawings + read(OUT / "controls.json"):
        name, uid, group = v["code"], v["uid"], v["group"]
        evidence = proposed.get(name)
        photo = base.audit.frozen.data.CHIPS / (uid + ".png")
        disputed = False
        if group in ("sample", "challenge"):
            kind = "Fixed sample" if group == "sample" else "Disagreements"
            mark = fresh[name]
            photo = CACHE / "blind" / (name + ".png")
            disputed = report["scope"].get(name, {}).get("scopeReview")
        elif group == "confirm" and name == "R16":
            kind, mark = "Replay", confirm[name]
            photo = parent.CACHE / "blind" / (name + ".png")
        elif group == "intact":
            kind, mark = "Intact control", control[uid]
        elif v.get("layer") == "drawing" and uid in old:
            name, kind = old[uid], "Earlier warnings"
            mark = names[name]
            disputed = earlier.get(name, {}).get("scopeReview")
        elif v.get("layer") and (evidence or outline(v, "chosen") != outline(v, "review")):
            kind, mark = "Archive", None
        else:
            continue
        queue.append(card(v, mark, photo, name, kind, evidence, disputed))
    queue.extend(
        lost_repairs(
            report, control, {v["uid"]: v for v in drawings if v.get("layer") == "drawing"}
        )
    )
    queue.sort(key=lambda r: FIRST.index(r["name"]) if r["name"] in FIRST else len(FIRST))
    if len({r["name"] for r in queue}) != len(queue):
        raise ValueError("Repeated view key")
    earlier = read(OUT / "queue.json")
    retained = [
        {k: v for k, v in row.items() if k not in ("hidden", "gaps")}
        for row in queue
        if row["group"] != "Simulated extension"
    ]
    if json.loads(json.dumps(retained)) != earlier["cards"] or earlier["report"] != REFERENCE:
        raise ValueError("Earlier review changed")
    save(OUT / "queue-gaps.json", dict(report=REFERENCE, training=False, cards=queue))
    probe = read(OUT / "directions.json")
    if (
        probe["parent"] != digest(OUT / "wide.json")
        or probe["source"] != digest(Path(__file__).with_name("probe_eave_alternatives.py"))
        or {r["code"]: r["sha"] for r in probe["cases"]}
        != {k: v["sha"] for k, v in fresh.items()}
    ):
        raise ValueError("Changed directional check")
    repeated = {r["code"]: r for r in probe["cases"] if r["status"] == "repeatable on same image"}
    for row in queue:
        if row["name"] in repeated and row["labels"][1] == "Unconfirmed shift":
            count = repeated[row["name"]]["agreeing"]
            row["detail"] = (
                f"The first search found this position from one direction. With more directions, {count} starts agreed on the same photo. Verify both ends before accepting it."
            )
    html = Path(__file__).with_name("eave_review_options.html").read_text()
    payload = json.dumps(queue, separators=(",", ":")).replace("<", r"\u003c")
    (OUT / "index.html").write_text(html.replace("/*VIEWS*/", payload))
    print("Review views", len(queue))


if __name__ == "__main__":
    main()
