"""Compare attached roof surfaces with v2 on replay cases and separately enrolled roofs."""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import roof_cover_registration as model
from .. import roof_end_surfaces as baseline
from ..fieldwork_roof_outline import fits_eave
from . import roof_cover_return_batch as bank
from .roof_cover_drawings import measure, pitched_input
from .small_eave_returns import digest, read, shell, write

WORK = Path(".run/cover-registration")
OUT = bank.OUT
FRESH = (
    "2592-1204",
    "2618-1205",
    "2622-1197",
    "2625-1199",
    "2626-1198",
    "2627-1198",
    "2631-1197",
    "2612-1268",
    "2666-1257",
    "2697-1246",
)


def existing_roofs():
    used = bank.previous_roofs()
    for split in bank.REGIONS:
        for file in (bank.WORK / split).glob("*/inputs.json"):
            used.update(r["id"] for r in read(file))
    used.update(r["roof"] for r in read(OUT / "v2-diagnostic.json")["rows"])
    return used


def prepare():
    specs = bank.source_sets() | read(OUT.parent / "valley-endpoint-choice/test-sources.json")
    jobs = [("fresh", tile, tile, specs[tile]) for tile in FRESH]
    reserved = existing_roofs()
    # Keep small elbows when sampling the outline. Both engines receive exactly this same input.
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(
            partial(bank.prepare_tile, excluded=reserved, work=WORK, simplify_m=0.55), jobs
        ):
            print(*result, flush=True)
    thun = read(OUT.parent / "stepped-eave-review/thun-sources.json")
    others = read(OUT.parent / "stepped-eave-review/second-aerial-sources.json")["tiles"]
    tile = "2613-1177"
    spec = dict(
        folder=".run/rear-returns-v2/thun",
        primary=thun["tiles"][tile],
        survey=thun["buildings"],
        second=others[tile],
    )
    print(
        *bank.prepare_tile(
            ("fresh", tile, tile, spec),
            excluded=reserved,
            work=WORK,
            simplify_m=0.55,
            second_folder=Path(".run/rear-returns-v2/second"),
        ),
        flush=True,
    )


def control_roofs_to_exclude():
    seen = {
        r["roof"]
        for s in ("development", "diagnostic", "heldout")
        for r in read(OUT / f"v2-{s}.json")["rows"]
    }
    for file in (WORK / "fresh").glob("*/inputs.json"):
        seen.update(r["id"] for r in read(file))
    return seen


def mixed_projection(seed, survey):
    # A separate, deliberately enriched test of false merges on real stepped or pitched surfaces.
    # Elevation chooses the challenge cohort only. The predictor receives the same RGB/XY inputs.
    for corners in baseline.projections(seed, 1):
        label = bank.survey_plane(corners * [1, -1], survey, 1, {"pixelOrigin": [0, 0]})
        if label.get("onePlane") is False:
            return True
    return False


def prepare_controls():
    sources = {k: v for k, v in bank.source_sets().items() if k not in FRESH}
    jobs = [("controls", k, k, v) for k, v in sorted(sources.items())]
    build = partial(
        bank.prepare_tile,
        excluded=control_roofs_to_exclude(),
        work=WORK,
        simplify_m=0.55,
        select=mixed_projection,
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(build, jobs):
            print(*result, flush=True)


def score_roof(row, folder, corners_list, split):
    im, others = bank.aerial.photographs(folder, row)
    captures = dict(image=im, views=others, origin=(0, 0), factor=1)
    roof, g = shell(row), row["g"]
    earlier = list(baseline.supported_covers(roof, g, lambda: captures))
    extra = list(model.supplementary(roof, g, lambda: captures, {m["id"] for _, m in earlier}))
    graphs = {}
    if earlier or extra:
        initial = pitched_input(row, im, roof)
        for name, engine in (("v2", baseline), ("v3", model)):
            graph = engine.resolve(im, roof, g, initial, optics=captures)
            if graph.get("roofFaces") and not fits_eave(graph, roof, g):
                raise ValueError("Final roof faces do not fit the eave")
            graphs[name] = graph
        if extra:
            write(WORK / "drawings" / split / (row["id"] + ".json"), graphs)
    results = []
    for corners in corners_list:
        panel = Polygon(corners)
        values = {k: measure(v, panel, g) for k, v in graphs.items()}
        evidence = next((m["observations"] for p, m in extra if p.equals(panel)), [])
        results.append(
            dict(
                roof=row["id"],
                corners=np.asarray(corners).tolist(),
                areaM2=round(panel.area * g**2, 2),
                before=values.get("v2", {}).get("closedCover", False),
                after=values.get("v3", {}).get("closedCover", False),
                drawings=values,
                newEvidence=evidence,
            )
        )
    return results


def replay(split):
    source = "heldout" if split == "replay" else split
    cohort = defaultdict(list)
    for r in read(OUT / f"v2-{source}.json")["rows"]:
        cohort[r["region"], r["roof"]].append(r)
    results = []
    for (region, uid), refs in cohort.items():
        folder = (
            bank.aerial.WORK / region if source == "diagnostic" else bank.WORK / source / region
        )
        row = next(s for s in read(folder / "inputs.json") if s["id"] == uid)
        photos = Path(".run/rear-returns-v2/confirmation") if region == "replay84" else folder
        predictions = score_roof(row, photos, [r["corners"] for r in refs], split)
        for result, ref in zip(predictions, refs, strict=True):
            labels = {k: ref[k] for k in ("surveyUsable", "onePlane") if k in ref}
            results.append(dict(region=region, **result, **labels))
    return results, {}


def registered_batch(split):
    pending, regions = [], {}
    if split == "fresh":
        tiles, seen = (*FRESH, "2613-1177"), existing_roofs()
    else:
        tiles, seen = sorted(set(bank.source_sets()) - set(FRESH)), control_roofs_to_exclude()
    for tile in tiles:
        folder = WORK / split / tile
        rows = read(folder / "inputs.json")
        for row in rows:
            if row["id"] in seen:
                raise ValueError(f"Repeated roof {row['id']}")
            seen.add(row["id"])
            if row["pair"]["accepted"]:
                corners = list(baseline.projections(shell(row), row["g"]))
                pending.extend(
                    (tile, row["g"], pred) for pred in score_roof(row, folder, corners, split)
                )
        regions[tile] = dict(
            enrolled=len(rows),
            paired=sum(r["pair"]["accepted"] for r in rows),
            inputs=digest(folder / "inputs.json"),
            answers=digest(folder / "answers.json"),
        )
        print(tile, len(pending), flush=True)
    # Freeze all final image-only predictions before opening any survey elevations for scoring.
    write(WORK / f"{split}-predictions.json", pending)
    answers = {tile: read(WORK / split / tile / "answers.json") for tile in regions}
    result = []
    for tile, g, pred in pending:
        answer = answers[tile][pred["roof"]]
        labels = bank.survey_plane(np.array(pred["corners"]), np.array(answer["mesh"]), g, answer)
        result.append(dict(region=tile, **pred, **labels))
    return result, regions


def score(split):
    cv2.setNumThreads(1)
    rows, regions = registered_batch(split) if split in ("fresh", "controls") else replay(split)
    counts = {}
    for version in ("before", "after"):
        tally = Counter((r["onePlane"], r[version]) for r in rows if r["surveyUsable"])
        counts[version] = dict(
            detected=tally[True, True],
            missed=tally[True, False],
            falseSinglePlane=tally[False, True],
            mixedLeftAlone=tally[False, False],
        )
    if split in ("diagnostic", "replay"):
        tag = "heldout" if split == "replay" else split
        if counts["before"] != read(OUT / f"v2-{tag}-drawings.json")["counts"]["after"]:
            raise ValueError("Earlier final drawing differs from its frozen score")
    result = dict(
        split=split,
        baseline=baseline.VERSION,
        model=model.VERSION,
        engines={
            Path(m.__file__).name: digest(Path(m.__file__)) for m in (model, baseline, model.optics)
        },
        roofsWithCandidates=len({r["roof"] for r in rows}),
        counts=counts,
        regions=regions,
        rows=rows,
    )
    dest = WORK if split == "development" else OUT
    (dest / f"v3-{split}.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(split, counts, flush=True)


def automatic_lines():
    from .evaluate_canopy_roof_ends import automatic_drawings

    published = read(OUT / "v2-automatic-lines.json")
    if published["engineSha256"] != digest(Path(baseline.__file__)):
        raise ValueError("The earlier drawing engine changed")
    result = automatic_drawings(partial(model.resolve, sparse=True))
    if result["roofs"] != published["roofs"]:
        raise ValueError("The automatic comparison uses different roofs")
    write(
        OUT / "v3-automatic-lines.json",
        dict(
            roofs=result["roofs"],
            before=published["after"],
            after=result["after"],
            baseline=baseline.VERSION,
            model=model.VERSION,
            engineSha256=digest(Path(model.__file__)),
        ),
    )
    print("automatic", result["roofs"], flush=True)


def mooroolbark_lines():
    from . import evaluate_pitch_outlets as archive
    from .evaluate_canopy_roof_ends import totals

    frozen = archive.OUT / "drawings.json.gz"
    if digest(frozen) != read(archive.OUT / "drawing-seal.json")["drawings"]:
        raise ValueError("Frozen human comparison changed")
    roster = {r["id"]: r for r in archive.saved(frozen) if r["panel"] == "human"}
    trial = archive.old.prior.original.base.trial
    predictions, candidates = {}, {}
    for uid, im, roof, g in trial.frames.frames("human", "Mooroolbark"):
        row = roster[uid]
        if row["input"] != archive.old.fingerprint(im, roof, g):
            raise ValueError("Mismatched aerial or historical eave")
        candidates[uid] = len(list(baseline.projections(roof, g)))
        predictions[uid] = {
            name: engine.resolve(im, roof, g, row[archive.STUDY])
            for name, engine in (("v2", baseline), ("v3", model))
        }
    scores = defaultdict(list)
    complete_labels = 0
    for uid, _, roof, g, ref, complete, grid in trial.reference.references("human", "Mooroolbark"):
        complete_labels += (
            int(all(complete.values())) if isinstance(complete, dict) else int(complete)
        )
        for name, graph in predictions[uid].items():
            scores[name].append(archive.old.judge.score_graph(graph, roof, g, ref, complete, grid))
    if len(scores["v2"]) != len(roster) or predictions.keys() != roster.keys():
        raise ValueError("Incomplete human roof comparison")
    write(
        OUT / "v3-mooroolbark-lines.json",
        dict(
            roofs=len(roster),
            completeLabels=complete_labels,
            eligibleProjections=candidates,
            **{k: totals(v) for k, v in scores.items()},
        ),
    )
    print("human", len(roster), flush=True)


def whole_roof_lines():
    report = read(OUT / "v3-fresh.json")
    if report["engines"][Path(model.__file__).name] != digest(Path(model.__file__)):
        raise ValueError("Frozen surface model changed")
    for tile in report["regions"]:
        folder = WORK / "fresh" / tile
        predictions = {}
        for row in read(folder / "inputs.json"):
            if not row["pair"]["accepted"]:
                continue
            im, others = bank.aerial.photographs(folder, row)
            roof, g = shell(row), row["g"]
            captures = dict(image=im, views=others, factor=1, origin=(0, 0))
            graph = pitched_input(row, im, roof)
            predictions[row["id"]] = dict(
                g=g,
                **{
                    name: engine.resolve(im, roof, g, graph, optics=captures)["lines"]
                    for name, engine in (("v2", baseline), ("v3", model))
                },
            )
        write(WORK / "line-predictions" / (tile + ".json"), predictions)
        print(tile, len(predictions), flush=True)
    score_lines(report)


def score_lines(report):
    from . import bench_roof_line_field as lines
    from .prepare_roof_crests import surveyed_crests

    scores, low_pitch = [], []
    for tile in report["regions"]:
        answers = read(WORK / "fresh" / tile / "answers.json")
        for uid, prediction in read(WORK / "line-predictions" / (tile + ".json")).items():
            ans, g = answers[uid], prediction["g"]
            triangles = np.array(ans["mesh"])
            ref = surveyed_crests(triangles)
            ref["valley"] = bank.aerial.surveyed_valleys(triangles)
            metres = {
                kind: (
                    np.asarray(ref[kind]).reshape(-1, 2, 2) * [1, -1]
                    + np.asarray(ans["pixelOrigin"]) * g
                ).tolist()
                for kind in ("ridge", "hip", "valley")
            }
            score = {name: lines.scored(metres, prediction[name], g) for name in ("v2", "v3")}
            scores.append(score)
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            plan_area = abs(normals[:, 2])
            low = plan_area >= np.cos(np.deg2rad(5)) * np.linalg.norm(normals, axis=1)
            if plan_area[low].sum() >= 0.90 * plan_area.sum():
                low_pitch.append(score)

    def summarize(group):
        return {
            name: {
                kind: lines.accumulated(r[name][kind] for r in group)
                for kind in ("ridge", "hip", "valley")
            }
            for name in ("v2", "v3")
        }

    counts = summarize(scores)
    write(
        OUT / "v3-fresh-lines.json",
        dict(
            roofs=len(scores),
            model=model.VERSION,
            **counts,
            lowPitch=dict(
                roofs=len(low_pitch), maxPitchDeg=5, minPlanAreaShare=0.90, **summarize(low_pitch)
            ),
        ),
    )
    print("fresh whole roofs", len(scores), counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "prepare",
            "diagnostic",
            "development",
            "replay",
            "fresh",
            "automatic",
            "lines",
            "prepare-controls",
            "controls",
            "human",
        ],
    )
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "prepare-controls":
        prepare_controls()
    elif stage == "automatic":
        automatic_lines()
    elif stage == "human":
        mooroolbark_lines()
    elif stage == "lines":
        whole_roof_lines()
    else:
        score(stage)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
