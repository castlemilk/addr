"""Show surveyed wing intersections, a recovered valley and a false suggestion on sealed roofs."""

import csv
from collections import Counter

import numpy as np

from .. import pitch_junction_evidence as evidence
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import bench_pitch_junctions as trial
from . import drainage_roof_samples as aerial
from .heldout_valley_roofs import surveyed_valleys
from .pitch_junction_data import OUT, WORK, wing_valleys
from .report_shadow_valleys import board
from .score_stepped_roofs import shell
from .small_eave_returns import digest, read, write
from .valley_span_metrics import measure


def split_audit():
    fresh = set(trial.fresh())
    prior_ids = set()
    prior_photos = set()
    old_folders = 0
    for file in aerial.WORK.glob("*/inputs.json"):
        if file.parent.name in fresh:
            continue
        old_folders += 1
        for row in read(file):
            prior_ids.add(row["id"])
            if row.get("photo"):
                prior_photos.add(row["photo"])
    for tile in read(OUT / "development.json"):
        prior_ids.update(r["id"] for r in read(trial.bench.WORK / (tile + ".json")))
    now = [row for grp in fresh for row in read(aerial.WORK / grp / "inputs.json")]
    ids = {r["id"] for r in now}
    photos = {r["photo"] for r in now}
    assert len(now) == len(ids) == len(photos)
    assert not (ids & prior_ids or photos & prior_photos)
    write(
        OUT / "split-audit.json",
        dict(
            freshRoofs=len(ids),
            uniqueFreshPrimaryImages=len(photos),
            priorInputCohorts=old_folders,
            priorUniqueRoofIds=len(prior_ids),
            priorImageHashes=len(prior_photos),
            sharedRoofIds=0,
            sharedPrimaryImages=0,
            freshTiles=sorted({r["tile"] for r in now}),
        ),
    )


def export_scores():
    entries = []
    for panel, stem in (
        ("diagnostic", "verified-diagnostic"),
        ("fresh", "verified-fresh"),
        ("Mooroolbark", "mooroolbark"),
    ):
        rows = (
            read(OUT / "mooroolbark-results.json")["cases"]
            if panel == "Mooroolbark"
            else read(WORK / (stem + "-scores.json"))
        )
        for r in rows:
            for k in ("valley", "ridge", "hip"):
                entry = dict(
                    panel=panel,
                    area=r.get("group", "Mooroolbark"),
                    id=r["id"],
                    role=k,
                    marked=r["before"][k]["marked"],
                    markedM=round(r["before"][k]["markedM"], 4),
                    fullyReviewed=r.get("complete", True),
                )
                for stage in ("before", "after", "withReview"):
                    for metric in ("missed", "false", "unresolved", "full", "coveredM"):
                        entry[stage + "_" + metric] = round(r[stage][k].get(metric, 0), 4)
                entries.append(entry)
    with (OUT / "roof-results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


def error_audit(reference, auto, review, g, shape, counts, shapes, families):
    previous = [q for q in auto if q["kind"] == "valley"]
    suggested = [q for q in review if q["kind"] == "valley"]
    pts = [(np.asarray(q["points"]) * g).tolist() for q in previous + suggested]
    found = {j for _, j in line_match_pairs(reference["valley"], pts)}
    for j, line in enumerate(suggested, len(previous)):
        counts["proposals"] += 1
        if j in found:
            counts["correspondsToValley"] += 1
        else:
            roles = [k for k in ("hip", "ridge") if line_match_pairs(reference[k], [pts[j]])]
            counts["alsoMatches_" + ("_".join(roles) if roles else "noOtherMarkedRole")] += 1
            shapes[shape] += 1
            families[str(line["family"])] += 1


def report():
    sums = {s: Counter() for s in ("before", "after", "withReview")}
    strata = {}
    wings = 0
    examples = []
    errors, shapes, families = Counter(), Counter(), Counter()
    for group in trial.fresh():
        folder = aerial.WORK / group
        sealed = WORK / (group + "-verified.json")
        seal = read(OUT / (group + "-verified-seal.json"))
        assert seal["predictions"] == digest(sealed) and seal["model"] == digest(evidence.CARD)
        after = read(sealed)
        answers = read(folder / "answers.json")
        for r in read(folder / "inputs.json"):
            uid, g = r["id"], r["g"]
            b, a = trial.wider(group)[uid]["lines"], after[uid]
            assert a["photo"] == r["photo"]
            ref = trial.refs(group, r, answers[uid])
            tri = np.array(trial.fresh_mesh(r["tile"])[uid])
            v = surveyed_valleys(tri)
            expected = (
                np.asarray(v).reshape(-1, 2, 2) * [1, -1]
                + np.array(answers[uid]["pixelOrigin"]) * g
            )
            np.testing.assert_allclose(
                expected, np.asarray(ref["valley"]).reshape(-1, 2, 2), atol=1e-7
            )
            wing = {i for i, yes in enumerate(wing_valleys(tri, v)) if yes} if v else set()
            wings += bool(wing)
            changes = []
            shape = answers[uid]["group"]
            error_audit(ref, a["lines"], a["review"], g, shape, errors, shapes, families)
            for stage, lines in [
                ("before", b),
                ("after", a["lines"]),
                ("withReview", a["lines"] + a["review"]),
            ]:
                pred = trial.metric_lines(lines, "valley", g)
                m = measure(ref["valley"], pred)
                strata.setdefault(shape, {}).setdefault(stage, Counter()).update(
                    roofs=1,
                    false=len(pred) - len(m["matches"]),
                    missed=m["marked"] - len(m["matches"]),
                    coveredM=m["coveredM"],
                )
                changes.append((set(m["matches"]), len(pred) - len(m["matches"])))
                if wing:
                    matched = set(m["matches"]) & wing
                    whole = set(m["whole"]) & wing
                    wm = measure([ref["valley"][i] for i in sorted(wing)], pred)
                    sums[stage].update(
                        marked=len(wing),
                        matched=len(matched),
                        missed=len(wing - matched),
                        full=len(whole),
                        coveredM=wm["coveredM"],
                        markedM=wm["markedM"],
                    )
            examples.append(
                (
                    len(changes[2][0] - changes[0][0]),
                    changes[2][1] - changes[0][1],
                    shape,
                    group,
                    r,
                    b,
                    a,
                    ref,
                )
            )
    report = dict(
        wingRoofs=wings,
        wingValleys={k: {n: round(v, 4) for n, v in val.items()} for k, val in sums.items()},
        byShape=strata,
    )
    write(OUT / "wing-results.json", report)
    write(
        OUT / "fresh-review-errors.json",
        dict(counts=errors, byRoofShape=shapes, byGeneratorFamily=families),
    )
    for title, file, record in [
        (
            "Recovered in review",
            "fresh-recovery.jpg",
            max(examples, key=lambda e: (e[0], -e[1], e[2] == "valley")),
        ),
        (
            "False suggestion",
            "fresh-false.jpg",
            max((e for e in examples if e[2] in ("step", "control")), key=lambda e: e[1]),
        ),
    ]:
        _, _, shape, group, r, b, a, ref = record
        uid = r["id"]
        folder = aerial.WORK / group
        im, _ = aerial.photographs(folder, r)
        bounds = shell(read(folder / "graphs" / (uid + ".json"))).bounds
        low, high = np.array(bounds).reshape(2, 2)
        padding = 0.08 * max(high - low)
        box = tuple(np.rint([*(low - padding), *(high + padding)]).astype(int))

        def val(lines, color):
            return [(q["points"], color) for q in lines if q["kind"] == "valley"]

        board(
            OUT / file,
            [
                (
                    "Source aerial",
                    im,
                    box,
                    [],
                    group.removeprefix("pitch-").title() + " survey sheet",
                ),
                ("Earlier automatic", im, box, val(b, "#e6a9ff"), "Valleys in pink"),
                (
                    "Review view",
                    im,
                    box,
                    val(a["lines"], "#e6a9ff") + val(a["review"], "#ffb946"),
                    "Additional suggestions in orange",
                ),
                (
                    "Survey valleys",
                    im,
                    box,
                    [(np.array(q) / r["g"], "#93ffac") for q in ref["valley"]],
                    "Independently graded in green",
                ),
            ],
            title
            + "  ·  "
            + uid
            + "  ·  Imagery and roof survey: Federal Office of Topography swisstopo",
        )
        print(file, group, uid, shape, flush=True)


if __name__ == "__main__":
    report()
    export_scores()
    split_audit()
