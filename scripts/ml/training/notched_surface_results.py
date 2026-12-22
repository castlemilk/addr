"""Judge frozen drawings, persist annotations and predictions separately, and summarize each roof family."""

import csv
import gzip
import json
import os
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_notched_surfaces as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import notched_surface_trial as trial
from .bench_roof_line_field import accumulated, scored
from .evaluate_notched_surfaces import ARMS, recipe_hash
from .evaluate_roof_faces import face_score, reference_grid
from .local_terrace_trial import metric
from .notched_surface_corpus import KINDS, checksum, encoded, load_split
from .small_eave_returns import digest, read, write

TARGETS = {"E463084E", "4AC15963", "1388BC90", "8533AACC", "8ED97DD7"}
TERRACES = {"BC613A5C", "38355239", "09D743D2"}


def human_false(refs, pred, g, complete):
    unresolved = wrong = 0
    for kind in KINDS:
        lines = [(np.array(line["points"]) * g).tolist() for line in pred if line["kind"] == kind]
        used = {j for _, j in line_match_pairs(refs[kind], lines)}
        missing = [line for i, line in enumerate(lines) if i not in used]
        mismatches = len(
            line_match_pairs([line for k in KINDS if k != kind for line in refs[k]], missing)
        )
        wrong += len(missing) if complete else mismatches
        unresolved += 0 if complete else len(missing) - mismatches
    return dict(confirmedFalse=wrong, unverifiedDrawn=unresolved)


def judge_one(job):
    ref, seal, archived = job
    uid = ref["id"]
    g = ref["metresPerPixel"]
    human = ref["split"] == "human-evaluation"
    if seal["photo"] != ref["image"]["sha256"]:
        raise ValueError("Annotation photo differs from frozen drawing")
    roof = Polygon(ref["eave"]["ring"], ref["eave"]["holes"])
    by_kind = {
        k: [
            (np.array(line["points"]) * g).tolist()
            for line in ref["internalLines"]
            if line["kind"] == k
        ]
        for k in (*KINDS, "terrace-step")
    }
    grid = None
    if not human:
        with Image.open(ref["image"]["path"]) as im:
            # This corpus projects local survey x, y to (x/g, -y/g) + pixelOrigin.
            # The older face scorer takes a tile top-left pixel offset and adds half a pixel.
            tile_shift = np.array(ref["survey"]["pixelOrigin"]) + [0.5, 0.5 - 1000 / g]
            grid = reference_grid(
                im.convert("RGB"), roof, g, tile_shift, np.array(ref["survey"]["triangles"])
            )
            if not grid[1].any() or grid[3] < 1:
                raise ValueError(f"No measured face projects inside {uid}")
    seen = {}
    results = {}
    original_pairs = None
    for arm, key in seal["drawings"].items():
        file = trial.WORK / "frozen-drawings" / arm / (uid + ".json")
        if archived is None:
            if digest(file) != key:
                raise ValueError("Prediction changed after freezing")
        elif checksum(drawing_bytes(archived[key])) != key:
            raise ValueError("A detached prediction differs from its frozen hash")
        if key in seen:
            results[arm] = seen[key]
            continue
        graph = read(file) if archived is None else archived[key]
        typed = scored(by_kind, graph["lines"], g)
        pairs = {
            (k, i)
            for k in KINDS
            for i, _ in line_match_pairs(
                by_kind[k],
                [
                    (np.array(line["points"]) * g).tolist()
                    for line in graph["lines"]
                    if line["kind"] == k
                ],
            )
        }
        if arm == "before":
            original_pairs = pairs
        steps = metric(
            by_kind["terrace-step"],
            [(np.array(line["points"]) * g).tolist() for line in graph.get("terraceSteps", [])],
        )
        total = accumulated([*typed.values(), steps] if not human else typed.values())
        faces = [Polygon(f["ring"], f.get("holes", [])) for f in graph["roofFaces"]]
        decision = graph.get("notchedSurfaceModel", {}).get("decision")
        row = dict(
            allLines=total,
            byKind=typed,
            steps=steps,
            closedFaces=len(faces),
            matchesLost=len(original_pairs - pairs),
            matchesGained=len(pairs - original_pairs),
            decision=decision,
            coverAreaM2=sum(
                f["areaM2"]
                for f in graph["roofFaces"]
                if f.get("id") in {a["id"] for a in graph.get("roofAttachments", [])}
            ),
            inferredMainM2=next(
                (
                    f["areaM2"]
                    for f in graph["roofFaces"]
                    if decision == "closed-main" and f.get("form") == "single roof surface"
                ),
                None,
            ),
        )
        if human:
            row.update(human_false(by_kind, graph["lines"], g, ref["foldsComplete"]))
            row["allLines"]["unmatchedPredictions"] = row["allLines"].pop("false")
        else:
            row["faceScore"] = face_score(grid, faces, g)
            row["newWrongOnePlane"] = int(
                decision == "closed-main" and ref["singlePlane"] is not True
            )
            row["singleExact"] = int(
                ref["singlePlane"]
                and len(faces) == 1
                and not graph["lines"]
                and not graph.get("terraceSteps")
                and roof.symmetric_difference(faces[0]).area * g * g < 0.005
            )
        seen[key] = results[arm] = row
    return dict(
        id=uid,
        shortId=uid[3:11] if not human else uid,
        group=seal["group"],
        split=ref["split"],
        tile=ref["spatialGroup"],
        singlePlane=ref["singlePlane"],
        family=ref.get("roofFamily", "human"),
        complete=ref.get("foldsComplete"),
        photo=seal["photo"],
        drawings=seal["drawings"],
        **results,
    )


def aggregate(rows):
    out = dict(roofs=len(rows))
    for arm in ARMS:
        rr = [r[arm] for r in rows]
        out[arm] = dict(
            lines=accumulated(v["allLines"] for v in rr),
            steps=accumulated(v["steps"] for v in rr),
            byKind={k: accumulated(r["byKind"][k] for r in rr) for k in KINDS},
            lost=sum(v["matchesLost"] for v in rr),
            gained=sum(v["matchesGained"] for v in rr),
            closedMain=sum(v["decision"] == "closed-main" for v in rr),
            withheld=sum(v["decision"] == "withheld-lines" for v in rr),
        )
        if rows[0]["family"] == "human":
            out[arm].update(
                confirmedFalse=sum(v["confirmedFalse"] for v in rr),
                unverifiedDrawn=sum(v["unverifiedDrawn"] for v in rr),
            )
        else:
            out[arm].update(
                faceScore=accumulated(v["faceScore"] for v in rr),
                wrongClosures=sum(v["newWrongOnePlane"] for v in rr),
                singleExact=sum(v["singleExact"] for v in rr),
            )
    return out


def drawing_bytes(value):
    return (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode()


def archive(corpus, seal, rows, summary):
    root = trial.CORPUS / "runs"
    root.mkdir(exist_ok=True)
    model_id = digest(model.CARD)
    examples = read(trial.WORK / "examples.json")
    if examples["corpus"] != corpus["version"]:
        raise ValueError("Candidate annotations belong to another corpus")
    registry = dict(
        candidateAnnotations=examples["version"],
        corpus=corpus["version"],
        modelSha256=model_id,
        weightsSha256=seal["weightsSha256"],
        recipeSha256=seal["recipeSha256"],
        rosterSha256=seal["rosterSha256"],
        freezeSha256=digest(trial.WORK / "frozen.json"),
        scorerSha256=digest(Path(__file__)),
        arms=list(ARMS),
        roofs=len(rows),
    )
    version = checksum(encoded(registry))[:16]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        (stage / "metrics.json").write_bytes(encoded(summary))
        (stage / "candidate-annotations.json").write_bytes(encoded(examples))
        shutil.copyfile(model.CARD, stage / "model.json")
        for checkpoint, basename in ((model, "weights"), (model.parent, "parent-weights")):
            card = read(checkpoint.CARD)
            file = checkpoint.CARD.with_name(
                f"{checkpoint.VERSION}.{card['weightsSha256'][:12]}.npz"
            )
            if digest(file) != card["weightsSha256"]:
                raise ValueError("Checkpoint bytes changed")
            shutil.copyfile(file, stage / (basename + ".npz"))
        shutil.copyfile(model.parent.CARD, stage / "parent-model.json")
        shutil.copyfile(trial.WORK / "frozen.json", stage / "frozen.json")
        for name in ("scores", "drawings"):
            with (
                (stage / (name + ".jsonl.gz")).open("wb") as out,
                gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as f,
            ):
                for row in rows:
                    if name == "scores":
                        record = row
                    else:
                        graphs = {}
                        for arm, key in row["drawings"].items():
                            if key not in graphs:
                                graphs[key] = read(
                                    trial.WORK / "frozen-drawings" / arm / (row["id"] + ".json")
                                )
                        record = dict(
                            id=row["id"], photo=row["photo"], byArm=row["drawings"], geometry=graphs
                        )
                    # Preserve serialized drawing key order so each sealed SHA can be
                    # reproduced from the detached archive after the work directory is gone.
                    if name == "drawings":
                        for sha, graph in graphs.items():
                            if checksum(drawing_bytes(graph)) != sha:
                                raise ValueError("Archived geometry differs from its sealed bytes")
                        f.write(drawing_bytes(record))
                    else:
                        f.write(encoded(record))
        registry.update(run=version, files={p.name: digest(p) for p in sorted(stage.iterdir())})
        (stage / "manifest.json").write_bytes(encoded(registry))
        target = root / version
        if not target.exists():
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
        if read(target / "manifest.json") != registry or any(
            digest(target / f) != h for f, h in registry["files"].items()
        ):
            raise ValueError("Existing evaluation run differs")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as pointer:
        pointer.write(encoded(registry))
    os.replace(pointer.name, root / "latest.json")
    return registry


def judge():
    manifest = read(trial.WORK / "corpus.json")
    seal = read(trial.WORK / "frozen.json")
    if (
        recipe_hash() != seal["recipeSha256"]
        or digest(model.CARD) != seal["cardSha256"]
        or seal["trainSplitSha256"] != manifest["splits"]["train"]["sha256"]
    ):
        raise ValueError("Model or training annotations changed")
    refs = {
        r["id"]: r
        for split in ("test", "regression", "human-evaluation")
        for r in load_split(manifest, split)
    }
    if set(refs) != {v["id"] for v in seal["drawings"]}:
        raise ValueError("Annotation and prediction rosters differ")
    with ProcessPoolExecutor(6) as pool:
        rows = list(
            pool.map(judge_one, [(refs[v["id"]], v, None) for v in seal["drawings"]], chunksize=2)
        )
    groups = defaultdict(list)
    for r in rows:
        key = r["group"]
        family = r["family"]
        if key == trial.FRESH or key == trial.CHALLENGE:
            groups["Fresh " + family].append(r)
            groups[key + " " + family].append(r)
            groups["All fresh"].append(r)
        elif key == trial.CONFIRM:
            groups["Confirmation " + family].append(r)
            groups["Independent confirmation"].append(r)
        elif key == trial.FINAL:
            groups["Final " + family].append(r)
            groups["Final untouched"].append(r)
        elif key == "human-evaluation":
            groups["Mooroolbark human"].append(r)
            groups["Mooroolbark " + ("complete" if r["complete"] else "partial")].append(r)
        else:
            groups[key].append(r)
        if r["shortId"] in TARGETS:
            groups["Five notched roofs"].append(r)
        if r["shortId"] in TERRACES:
            groups["Three terrace roofs"].append(r)
    summary = {k: aggregate(v) for k, v in groups.items()}
    out = trial.OUT
    out.mkdir(exist_ok=True, parents=True)
    run = archive(manifest, seal, rows, summary)
    write(
        out / "comparison.json",
        dict(
            run=run, summary=summary, focus=[r for r in rows if r["shortId"] in TARGETS | TERRACES]
        ),
    )
    write(out / "corpus.json", manifest)
    with (out / "per-roof.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "roof",
                "cohort",
                "family",
                "arm",
                "marked",
                "missed",
                "false confirmed",
                "unverified proposals",
                "surveyed or human-marked length m",
                "covered length m",
                "faces matched at 50%",
                "closed faces",
                "decision",
                "drawing sha256",
            ]
        )
        for row in rows:
            for arm in ARMS:
                v = row[arm]
                m = v["allLines"]
                w.writerow(
                    [
                        row["id"],
                        row["group"],
                        row["family"],
                        arm,
                        m["marked"],
                        m["missed"],
                        v.get("confirmedFalse", m.get("false")),
                        v.get("unverifiedDrawn", 0),
                        m["markedM"],
                        m["coveredM"],
                        v.get("faceScore", {}).get("matched", ""),
                        v["closedFaces"],
                        v["decision"] or "",
                        row["drawings"][arm],
                    ]
                )
    for k in (
        "Five notched roofs",
        "original",
        "Fresh pitched",
        "Fresh mixed",
        "Fresh low",
        "All fresh",
        "Mooroolbark human",
    ):
        v = summary[k]
        print(
            k,
            [
                (
                    a,
                    v[a]["lines"]["missed"],
                    v[a]["lines"].get("false", v[a].get("confirmedFalse")),
                    v[a]["lines"]["coveredM"],
                    v[a]["closedMain"],
                    v[a].get("wrongClosures"),
                )
                for a in ARMS
            ],
            flush=True,
        )
    print("run", run["run"], flush=True)


def verify_run(version):
    """Recompute each stored score from the detached drawings and independent source annotations."""
    root = trial.CORPUS / "runs"
    if version == "latest":
        version = read(root / "latest.json")["run"]
    if len(version) != 16 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("Unknown evaluation run")
    folder = root / version
    register = read(folder / "manifest.json")
    if register["run"] != version or any(
        digest(folder / f) != h for f, h in register["files"].items()
    ):
        raise ValueError("Archived run failed verification")
    examples = read(folder / "candidate-annotations.json")
    if any(
        digest(trial.CORPUS / "candidate-annotations" / examples["version"] / v["file"])
        != v["sha256"]
        for v in examples["splits"].values()
    ):
        raise ValueError("Candidate annotations changed")
    manifest = read(trial.CORPUS / register["corpus"] / "manifest.json")
    refs = {
        r["id"]: r
        for role in ("test", "regression", "human-evaluation")
        for r in load_split(manifest, role)
    }
    seals = {r["id"]: r for r in read(folder / "frozen.json")["drawings"]}
    with gzip.open(folder / "scores.jsonl.gz") as stream:
        expected = {r["id"]: r for r in map(json.loads, stream)}
    if set(expected) != set(refs) or set(refs) != set(seals):
        raise ValueError("Evaluation roster changed")
    with gzip.open(folder / "drawings.jsonl.gz") as stream, ProcessPoolExecutor(6) as pool:

        def jobs():
            for record in map(json.loads, stream):
                uid = record["id"]
                seal = seals[uid]
                if record["byArm"] != seal["drawings"]:
                    raise ValueError("Drawing lineage changed")
                yield refs[uid], seal, record["geometry"]

        for result in pool.map(judge_one, jobs(), chunksize=2):
            if result != expected.pop(result["id"]):
                raise ValueError(f"Metrics differ for {result['id']}")
    if expected:
        raise ValueError("Archived geometries missing")
    print("Reproduced", register["roofs"], "per-roof comparisons from archive", version, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-run", metavar="RUN_OR_LATEST")
    args = parser.parse_args()
    if args.verify_run:
        verify_run(args.verify_run)
    else:
        judge()
    os._exit(0)
