"""Score terrace boundaries and archive both the reference and the untouched blind drawings."""

import csv
import gzip
import json
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import roof_terrace_rims as model
from . import terrace_rim_trial as trial
from .bench_roof_line_field import accumulated
from .evaluate_terrace_rims import PRODUCTION_CARD, use_staged
from .notched_surface_corpus import checksum, encoded, load_split
from .notched_surface_results import drawing_bytes, judge_one
from .small_eave_returns import digest, read, write

ARMS = ("before", "unedited", "after")


def groups(rows):
    new = [r for r in rows if r["group"] == trial.FRESH]
    confirm = [r for r in rows if r["group"] == trial.CONFIRM]
    result = dict(
        priority=[r for r in rows if r["shortId"] in trial.FOCUS],
        original=[r for r in rows if r["group"] == "original"],
        rectangular=[r for r in rows if r["group"] == "reported"],
        historical=[
            r
            for r in rows
            if r["group"]
            not in (trial.FRESH, trial.CONFIRM, "human-evaluation", "original", "reported")
        ],
        previouslySingle=[
            r for r in rows if r["singlePlane"] and r["group"] not in (trial.FRESH, trial.CONFIRM)
        ],
        fresh=new,
        freshLow=[r for r in new if r["family"] == "low"],
        freshMixed=[r for r in new if r["family"] == "mixed"],
        freshPitched=[r for r in new if r["family"] == "pitched"],
        freshSingle=[r for r in new if r["singlePlane"]],
        human=[r for r in rows if r["group"] == "human-evaluation"],
    )
    if confirm:
        result["confirmation"] = confirm
        for label, kind in (("Low", "low"), ("Mixed", "mixed"), ("Pitched", "pitched")):
            result["confirmation" + label] = [r for r in confirm if r["family"] == kind]
        result["confirmationSingle"] = [r for r in confirm if r["singlePlane"]]
    return result


def summarize(rows):
    summary = {}
    for group, sub in groups(rows).items():
        if not sub:
            raise ValueError("Missing benchmark group " + group)
        agg = {"roofs": len(sub)}
        for arm in ARMS:
            rr = [r[arm] for r in sub]
            m = dict(
                lines=accumulated(r["allLines"] for r in rr),
                steps=accumulated(r["steps"] for r in rr),
                faces=sum(r["closedFaces"] for r in rr),
                lostFolds=sum(r["matchesLost"] for r in rr),
            )
            if group == "human":
                m.update(
                    confirmedFalse=sum(r["confirmedFalse"] for r in rr),
                    unverifiedDrawn=sum(r["unverifiedDrawn"] for r in rr),
                )
            else:
                m.update(
                    exactSingle=sum(r["singleExact"] for r in rr),
                    measuredFaces=accumulated(r["faceScore"] for r in rr),
                )
            agg[arm] = m
        summary[group] = agg
    return summary


def detached(record):
    return {
        v: read(trial.WORK / "sealed" / arm / (record["id"] + ".json"))
        for arm, v in record["drawings"].items()
    }


def jobs(corpus, seal, archive=None):
    frozen = {r["id"]: r for r in seal["drawings"]}
    for part in ("regression", "test", "human-evaluation"):
        for r in load_split(corpus, part):
            s = frozen.pop(r["id"])
            if s.get("pairedPhoto") != (
                r["registeredPhoto"]["sha256"] if r.get("registeredPhoto") else None
            ):
                raise ValueError("Reference capture differs from sealed pair")
            yield r, s, archive[r["id"]] if archive is not None else detached(s)
    if frozen:
        raise ValueError("Missing annotated references")


def score(corpus, seal, archive=None):
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(judge_one, jobs(corpus, seal, archive), chunksize=3))
    return sorted(rows, key=lambda r: r["id"])


def zipped(path, sequence):
    with path.open("wb") as file:
        with gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as gz:
            for r in sequence:
                gz.write(drawing_bytes(r))


def unzip(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def pointer(file, data):
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as f:
        f.write(encoded(data))
    os.replace(f.name, file)


def table(rows):
    trial.OUT.mkdir(parents=True, exist_ok=True)
    with (trial.OUT / "per-roof.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "building",
                "cohort",
                "family",
                "single plane",
                "arm",
                "marked steps",
                "missed steps",
                "false steps",
                "step metres covered",
                "step metres marked",
                "all lines missed",
                "all false lines confirmed",
                "unverified folds",
                "all metres covered",
                "matched measured faces",
                "drawing hash",
            ]
        )
        for r in rows:
            for arm in ARMS:
                rr = r[arm]
                s = rr["steps"]
                local = r["family"] == "human"
                m = rr["allLines"]
                w.writerow(
                    [
                        r["id"],
                        r["group"],
                        r["family"],
                        r["singlePlane"],
                        arm,
                        *(
                            [None] * 5
                            if local
                            else [
                                s[k] for k in ("marked", "missed", "false", "coveredM", "markedM")
                            ]
                        ),
                        m["missed"],
                        rr["confirmedFalse"] if local else m["false"],
                        rr.get("unverifiedDrawn"),
                        m["coveredM"],
                        rr.get("faceScore", {}).get("matched"),
                        r["drawings"][arm],
                    ]
                )


def assess(summary):
    # Promotion depends on the named failure and independent roofs. Regressions stay available for review.
    def delta(group, metric):
        return summary[group]["after"]["steps"][metric] - summary[group]["before"]["steps"][metric]

    return (
        delta("original", "missed") < 0
        and delta("fresh", "missed") < 0
        and delta("fresh", "false") <= -delta("fresh", "missed")
        and delta("freshSingle", "false") == 0
        and delta("freshPitched", "false") == 0
        and "confirmation" in summary
        and delta("confirmation", "missed") < 0
        and delta("confirmation", "false") <= -delta("confirmation", "missed")
        and delta("confirmationSingle", "false") == 0
        and delta("confirmationPitched", "false") == 0
    )


def archive(corpus, seal, rows, report):
    root = trial.previous.CORPUS / "runs"
    with tempfile.TemporaryDirectory(dir=root) as stage:
        tmp = Path(stage) / "results"
        tmp.mkdir()
        for src, dest in [
            (trial.WORK / "frozen.json", "frozen.json"),
            (trial.WORK / "policy.json", "calibration.json"),
            (model.CARD, "model.json"),
            (trial.WORK / "weights.npz", "weights.npz"),
            (trial.WORK / "terrace-field.onnx", "field.onnx"),
            (trial.WORK / "field-fit.json", "image-training.json"),
            (trial.WORK / "alignment-calibration.json", "alignment-calibration.json"),
            (model.parent.CARD, "parent-model.json"),
            (trial.WORK / "alignment.npz", "alignment-trial.npz"),
        ]:
            shutil.copyfile(src, tmp / dest)
        b = model.parent.registered()[0]["weightsSha256"]
        shutil.copyfile(
            model.parent.CARD.with_name(f"{model.parent.VERSION}.{b[:12]}.npz"),
            tmp / "parent-weights.npz",
        )
        zipped(
            tmp / "drawings.jsonl.gz",
            ({"id": r["id"], "graphs": detached(r)} for r in seal["drawings"]),
        )
        zipped(tmp / "scores.jsonl.gz", rows)
        (tmp / "metrics.json").write_bytes(encoded(report))
        rec = dict(
            schema=2,
            series=model.VERSION,
            corpus=corpus["version"],
            roofs=len(rows),
            files={p.name: digest(p) for p in sorted(tmp.iterdir())},
            roster=seal["roster"],
        )
        uid = checksum(encoded(rec))[:16]
        rec["run"] = uid
        (tmp / "manifest.json").write_bytes(encoded(rec))
        dest = root / uid
        if not dest.exists():
            tmp.rename(dest)
        if any(digest(dest / k) != v for k, v in rec["files"].items()):
            raise ValueError("Stored run collision")
    return rec


def judge():
    use_staged()
    corpus = read(trial.WORK / "corpus.json")
    seal = read(trial.WORK / "frozen.json")
    if (
        model.registered()[0]["weightsSha256"] != seal["weights"]
        or model.registered()[0]["fieldSha256"] != seal["field"]
        or model.registered()[0].get("requireExistingStep", False)
        != seal["routing"]["requireExistingStep"]
        or digest(trial.WORK / "policy.json") != seal["policy"]
    ):
        raise ValueError("Evaluation policy changed after freezing")
    rows = score(corpus, seal)
    metrics = summarize(rows)
    eligible = bool(assess(metrics))
    report = dict(
        model=model.VERSION,
        baseline="notched-main-faces-v2",
        corpus=corpus["version"],
        automatic=eligible,
        groups=metrics,
    )
    card = read(model.CARD)
    card["automatic"] = eligible
    write(model.CARD, card)
    rec = archive(corpus, seal, rows, report)
    report["run"] = rec["run"]
    table(rows)
    write(trial.OUT / "comparison.json", report)
    write(trial.OUT / "corpus.json", corpus)
    print("run", rec["run"], "promoted", eligible, flush=True)
    for k, v in metrics.items():
        print(
            k,
            v["roofs"],
            [
                (v[a]["steps"]["missed"], v[a]["steps"]["false"], v[a]["steps"]["coveredM"])
                for a in ARMS
            ],
            flush=True,
        )


def verify(uid, *, publish=False):
    if len(uid) != 16 or any(c not in "0123456789abcdef" for c in uid):
        raise ValueError("Expected a content-addressed evaluation run")
    root = trial.previous.CORPUS / "runs"
    path = root / uid
    record = read(path / "manifest.json")
    if (
        checksum(encoded({k: v for k, v in record.items() if k != "run"}))[:16] != uid
        or record["run"] != uid
    ):
        raise ValueError("Bad run identity")
    if any(digest(path / k) != v for k, v in record["files"].items()):
        raise ValueError("Run artifact changed")
    corpus = read(trial.previous.CORPUS / record["corpus"] / "manifest.json")
    drawings = {r["id"]: r["graphs"] for r in unzip(path / "drawings.jsonl.gz")}
    rows = score(corpus, read(path / "frozen.json"), drawings)
    if (
        rows != unzip(path / "scores.jsonl.gz")
        or summarize(rows) != read(path / "metrics.json")["groups"]
    ):
        raise ValueError("Reproduced metrics differ")
    if publish:
        card = read(path / "model.json")
        for key, suffix, source in [
            ("weightsSha256", "npz", "weights.npz"),
            ("fieldSha256", "onnx", "field.onnx"),
        ]:
            file = PRODUCTION_CARD.with_name(f"{model.VERSION}.{card[key][:12]}.{suffix}")
            if not file.exists():
                shutil.copyfile(path / source, file)
            if digest(file) != card[key]:
                raise ValueError("Live model differs from verified checkpoint")
        # Preserve a previously promoted model when a later experimental run fails.
        previous = read(PRODUCTION_CARD) if PRODUCTION_CARD.exists() else {}
        if card["automatic"] or not previous.get("automatic"):
            pointer(PRODUCTION_CARD, card)
        pointer(root / (model.VERSION + "-latest.json"), {"run": uid, "corpus": corpus["version"]})
        pointer(trial.previous.CORPUS / "latest.json", corpus)
    print(
        "Verified", len(rows), "independent per-roof comparisons and their corpus", uid, flush=True
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        verify(sys.argv[1], publish="--publish" in sys.argv[2:])
    else:
        judge()
    os._exit(0)
