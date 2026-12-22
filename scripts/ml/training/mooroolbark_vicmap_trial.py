"""Freeze Vicmap-only drawings, then judge them against the untouched local roof edits."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
from PIL import Image
from shapely.geometry import Polygon, box

from .. import (
    connected_pitch_study,
    roof_cover_registration,
    roof_form_router,
    roof_notched_surfaces,
)
from . import mooroolbark_vicmap_corpus as corpus
from .bench_roof_line_field import accumulated, scored
from .notched_surface_results import human_false


def image(row):
    path = corpus.WORK / "chips" / (row["id"] + ".png")
    if corpus.digest(path.read_bytes()) != row["chipSha256"]:
        raise ValueError("The saved Vicmap chip has changed")
    with Image.open(path) as source:
        return source.convert("RGB")


def baseline(photo, roof, g):
    optics = dict(image=photo, views=[], origin=(0, 0), factor=1)

    def pitched():
        raw = connected_pitch_study.predict(photo, roof, g)
        return roof_cover_registration.resolve(photo, roof, g, raw, optics=optics)

    return roof_form_router.draw(photo, roof, g, pitched, optics=optics, include_rims=False)


def survey_image(row):
    import io

    asset = row["image"]
    data = Path(asset["path"]).read_bytes()
    if row["source"] != "Swiss roof survey" or corpus.digest(data) != asset["sha256"]:
        raise ValueError("Unexpected training image or collection")
    with Image.open(io.BytesIO(data)) as src:
        return src.convert("RGB")


def survey_baseline(row, photo, roof, folder):
    from .evaluate_notched_surfaces import recipe_hash

    version = corpus.digest(
        json.dumps(
            [
                recipe_hash(),
                corpus.digest(roof_notched_surfaces.CARD.read_bytes()),
                row["image"]["sha256"],
                row["eave"],
                row["metresPerPixel"],
            ],
            sort_keys=True,
        ).encode()
    )
    path = corpus.WORK / folder / (row["id"] + ".json")
    cached = json.loads(path.read_text()) if path.is_file() else {}
    if cached.get("inputVersion") != version:
        graph = baseline(photo, roof, row["metresPerPixel"])
        cached = dict(
            inputVersion=version, lines=graph["lines"], attachments=graph.get("roofAttachments", [])
        )
        corpus.save(path, cached)
    return cached


def draw(row, *, arm):
    cv2.setNumThreads(1)
    im = image(row)
    roof = Polygon(row["rings"][0], row["rings"][1:])
    key = row["id"] + ".json"
    mask = corpus.digest(json.dumps(row["rings"], separators=(",", ":")).encode())
    path = corpus.WORK / "baseline" / key
    if arm == "swiss":
        graph = baseline(im, roof, row["g"])
        corpus.save(
            path,
            dict(
                lines=graph["lines"],
                attachments=graph.get("roofAttachments", []),
                routing=graph.get("roofForm", {}),
                chip=row["chipSha256"],
                mask=mask,
                baseline=roof_notched_surfaces.VERSION,
            ),
        )
    else:
        from .. import vicmap_fold_support as local
        from .. import vicmap_seam_candidates as seams

        saved = json.loads(path.read_text())
        if saved["chip"] != row["chipSha256"] or saved["mask"] != mask:
            raise ValueError("Baseline and local model received different crops")
        checkpoint = (corpus.REPORT / "weights.json").read_bytes()
        card = json.loads(checkpoint)
        if corpus.digest((corpus.REPORT / "corpus.jsonl").read_bytes()) != card["corpusSha256"]:
            raise ValueError("Checkpoint belongs to a different local corpus")
        saved["checkpoint"] = corpus.digest(checkpoint)
        predict = seams.draw if "seamHead" in card else local.predict
        saved["lines"] = predict(im, roof, row["g"], saved["lines"], saved["attachments"], card)
        corpus.save(corpus.WORK / "local" / key, saved)


def freeze(arm):
    cases = [r for r in corpus.records(corpus.REPORT / "corpus.jsonl") if r["split"] == "test"]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(partial(draw, arm=arm), cases))
    folder = corpus.WORK / ("baseline" if arm == "swiss" else "local")
    corpus.save(
        corpus.WORK / (arm + "-seal.json"),
        {r["id"]: corpus.digest((folder / (r["id"] + ".json")).read_bytes()) for r in cases},
    )


def starter_draw(row):
    base = dict(
        pfi=row["pfi"],
        address=row["address"],
        split=row["split"],
        fieldwork=row["item"],
        chip=row["chipSha256"],
        status="awaiting a usable dwelling outline",
    )
    if not row["rings"]:
        return base
    roof = Polygon(row["rings"][0], row["rings"][1:])
    left, top, right, bottom = row["bounds"]
    image_box = box(0, 0, right - left, bottom - top)
    if (
        not roof.is_valid
        or not image_box.covers(roof)
        or not 15 <= roof.area * row["g"] ** 2 <= 2500
    ):
        return base
    # A clipped outline at the border cannot support judging the whole building.
    if roof.boundary.distance(image_box.boundary) * row["g"] < 0.12:
        return {**base, "status": "outline touches image border"}
    for arm in ("swiss", "local"):
        draw(row, arm=arm)
    key = row["id"] + ".json"
    first = json.loads((corpus.WORK / "baseline" / key).read_text())
    after = json.loads((corpus.WORK / "local" / key).read_text())

    def strip(drawing):
        return [dict(kind=line["kind"], points=line["points"]) for line in drawing["lines"]]

    return {
        **base,
        "status": "drawings frozen, human folds needed",
        "checkpoint": after["checkpoint"],
        "before": strip(first),
        "after": strip(after),
    }


def starters():
    rows = [
        r
        for r in corpus.records(corpus.REPORT / "corpus.jsonl")
        if r["scope"] == "unlabelled-address"
    ]
    with ProcessPoolExecutor(6) as pool:
        frozen = list(pool.map(starter_draw, rows))
    corpus.jsonl(corpus.REPORT / "address-drawings.jsonl", frozen)
    with (corpus.REPORT / "addresses.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "address",
                "pfi",
                "split",
                "status",
                "before_lines",
                "after_lines",
                "changed",
                "Fieldwork",
            ]
        )
        for row in frozen:
            drawn = "after" in row
            writer.writerow(
                [
                    row["address"],
                    row["pfi"],
                    row["split"],
                    row["status"],
                    len(row["before"]) if drawn else "",
                    len(row["after"]) if drawn else "",
                    row["after"] != row["before"] if drawn else "",
                    "https://fieldwork-annotations.ben-ebsworth.workers.dev/?project=mooroolbark-review&item="
                    + row["fieldwork"],
                ]
            )


def judge():
    marks = {r["id"]: r for r in corpus.records(corpus.SURVEY / "human-evaluation.jsonl")}
    cases = [r for r in corpus.records(corpus.REPORT / "corpus.jsonl") if r["split"] == "test"]
    result, frozen = [], []
    for arm in ("swiss", "local"):
        seal = json.loads((corpus.WORK / (arm + "-seal.json")).read_text())
        if set(seal) != {r["id"] for r in cases}:
            raise ValueError("Incomplete prediction seal")
        for row in cases:
            uid = row["id"]
            ref = marks[uid]
            path = corpus.WORK / ("baseline" if arm == "swiss" else "local") / (uid + ".json")
            if corpus.digest(path.read_bytes()) != seal[uid]:
                raise ValueError("Drawing changed since freeze")
            drawing = json.loads(path.read_text())
            if arm == "local" and drawing["checkpoint"] != corpus.digest(
                (corpus.REPORT / "weights.json").read_bytes()
            ):
                raise ValueError("Local prediction belongs to another checkpoint")
            pred = drawing["lines"]
            scene = corpus.frame(row["scene"], ref["sourceModelSignature"], ref["image"]["sha256"])
            by_kind = {k: [] for k in ("ridge", "hip", "valley")}
            for line in ref["internalLines"]:
                points = corpus.world(line["points"], scene) - row["bounds"][:2]
                by_kind[line["kind"]].append((points * row["g"]).tolist())
            typed = scored(by_kind, pred, row["g"])
            for kind, metrics in typed.items():
                typed_pred = [line for line in pred if line["kind"] == kind]
                f = human_false(by_kind, typed_pred, row["g"], ref["foldsComplete"])
                result.append(
                    dict(
                        arm=arm,
                        id=uid,
                        scene=row["scene"],
                        kind=kind,
                        complete=ref["foldsComplete"],
                        **metrics,
                        **f,
                    )
                )
            frozen.append(
                dict(
                    arm=arm,
                    id=uid,
                    chip=row["chipSha256"],
                    drawing=seal[uid],
                    lines=[{k: q[k] for k in ("kind", "points")} for q in pred],
                )
            )
    corpus.jsonl(corpus.REPORT / "drawings.jsonl", frozen)
    with (corpus.REPORT / "per-roof.csv").open("w") as out:
        w = csv.DictWriter(out, fieldnames=result[0].keys())
        w.writeheader()
        w.writerows(result)
    totals = {}
    for arm in ("swiss", "local"):
        subset = [r for r in result if r["arm"] == arm]
        keys = (
            "marked",
            "drawn",
            "matched",
            "missed",
            "confirmedFalse",
            "unverifiedDrawn",
            "coveredM",
            "markedM",
            "full",
        )
        totals[arm] = {
            kind: accumulated(
                [{k: r[k] for k in keys} for r in subset if kind in ("all", r["kind"])]
            )
            for kind in ("all", "ridge", "hip", "valley")
        }
    corpus.save(corpus.REPORT / "scores.json", totals)
    from .evaluate_notched_surfaces import recipe_hash

    corpus.save(
        corpus.REPORT / "freeze.json",
        dict(
            incumbent=roof_notched_surfaces.VERSION,
            baselineRecipeSha256=recipe_hash(),
            baselineCardSha256=corpus.digest(roof_notched_surfaces.CARD.read_bytes()),
            localCheckpointSha256=corpus.digest((corpus.REPORT / "weights.json").read_bytes()),
            judgeReferencesSha256=corpus.digest(
                (corpus.SURVEY / "human-evaluation.jsonl").read_bytes()
            ),
            localImplementation={
                n: corpus.digest((Path(__file__).resolve().parents[1] / n).read_bytes())
                for n in ("vicmap_fold_support.py", "vicmap_seam_candidates.py")
            },
            predictionSeals={
                a: json.loads((corpus.WORK / (a + "-seal.json")).read_text())
                for a in ("swiss", "local")
            },
        ),
    )
    print(json.dumps(totals, indent=2), flush=True)


def archive():
    import shutil
    import tempfile

    from .notched_surface_corpus import encoded

    report = corpus.REPORT
    names = (
        "corpus.jsonl",
        "sources.json",
        "weights.json",
        "freeze.json",
        "calibration.json",
        "seam-calibration.json",
        "drawings.jsonl",
        "scores.json",
        "per-roof.csv",
        "address-drawings.jsonl",
        "miss-audit.json",
    )
    files = {n: report / n for n in names}
    files["held-out-human-marks.jsonl"] = corpus.SURVEY / "human-evaluation.jsonl"
    seal = json.loads((report / "freeze.json").read_text())
    checksums = {n: corpus.digest(path.read_bytes()) for n, path in files.items()}
    if (
        seal["localCheckpointSha256"] != checksums["weights.json"]
        or seal["judgeReferencesSha256"] != checksums["held-out-human-marks.jsonl"]
    ):
        raise ValueError("Frozen evidence and final run differ")
    card = json.loads((report / "weights.json").read_text())
    rec = dict(
        schema=2,
        series=card["version"],
        corpus=checksums["corpus.jsonl"],
        files=checksums,
        roofs=len(seal["predictionSeals"]["local"]),
        starterAddresses=135,
        provider="Vicmap AERIAL_WM_256",
    )
    uid = corpus.digest(encoded(rec))[:16]
    rec["run"] = uid
    root = corpus.SURVEY.parent / "runs"
    dest = root / uid
    root.mkdir(parents=True, exist_ok=True)
    if not dest.is_dir():
        with tempfile.TemporaryDirectory(dir=root) as temp:
            stage = Path(temp) / "run"
            stage.mkdir()
            for name, src in files.items():
                shutil.copyfile(src, stage / name)
            (stage / "manifest.json").write_bytes(encoded(rec))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(rec) or any(
        corpus.digest((dest / n).read_bytes()) != v for n, v in checksums.items()
    ):
        raise ValueError("The immutable training run differs from the frozen evidence")
    corpus.save(report / "run.json", rec)
    print(dest, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("swiss", "local", "judge", "starters", "archive"))
    args = ap.parse_args()
    if args.phase == "judge":
        judge()
    elif args.phase == "starters":
        starters()
    elif args.phase == "archive":
        archive()
    else:
        freeze(args.phase)
