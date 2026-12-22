"""Open references only after prediction lock. Score each reference independently."""

from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

from ..roof_atlas import covered
from . import ablate_eave_observer as layers
from . import judge_eave_observer as j
from . import predict_roof_atlas as run
from . import report_eave_observer as previous
from .capture_roof_atlas import OUT, WORK, digest, read

fit = run.train
PACKET = WORK / "dashboard.json"
CAT = WORK.parent / "roof-decoder/catalog.json"
BLIND = WORK / "blind.json"
LOCK = OUT / "assessment.json"


def validation():
    old = partial(fit.load, root=layers.fit.WORK)
    with (
        patch.object(layers.fit, "FIT", fit.FIT),
        patch.object(layers.fit, "WORK", fit.MODELS),
        patch.object(layers.fit.side, "load", old),
        patch.object(layers, "OUT", OUT),
        patch.object(previous, "OUT", OUT),
    ):
        layers.main()
        return previous.tuning()


def evaluate(r):
    src = j.POLY(r["drawings"]["before"])
    for t in r["review"]["targets"].values():
        goal = j.POLY(t["truth"])
        vals = {}
        for k, z in r["drawings"].items():
            shape = j.POLY(z)
            score = j.measure(src, shape, goal, r["g"])
            if k == "old_sam" and t.get("values") and score != t["values"]["sam"]:
                raise ValueError("Unpaired parent score")
            score["coverage"] = round(covered(shape, goal, r["g"]), 6)
            vals[k] = score
        t.update(values=vals, perimeter=goal.length * r["g"], **j.diagnose(r, goal, vals))


def summarize(sheet):
    cohorts = defaultdict(list)
    review = []
    for r in sheet:
        for key, t in r["review"]["targets"].items():
            cohorts[key].append(t)
        if r["kind"] == "transfer" and not r["review"]["targets"]:
            review.append(dict(code=r["code"], reason="Unscored", note=r["review"]["note"]))
        for key, t in r["review"]["targets"].items():
            before, after = [t["values"][k] for k in ("old_sam", "sam")]
            if after["falseAdd"] or after["falseCut"] or after["maxM"] > 0.35:
                review.append(
                    dict(
                        code=r["code"],
                        number=r["review"]["number"],
                        reference=key,
                        cause=t["cause"],
                        before=before,
                        trial=after,
                    )
                )
    fit.seal(OUT / "queue.json", review)
    summary = {}
    for k, rs in cohorts.items():
        m = j.metrics(rs)
        for tag, value in m.items():
            value["coverage"] = sum(
                t["values"][tag]["coverage"] * t["perimeter"] for t in rs
            ) / sum(t["perimeter"] for t in rs)
        summary[k] = dict(
            metrics=m, first=Counter(t["cause"] for t in rs if t["values"]["before"]["maxM"] > 0.35)
        )
        print(
            k,
            len(rs),
            [
                tuple(round(m[tag][v], 4) for v in ["misses", "falseAdd", "iou", "coverage"])
                for tag in ["before", "old_sam", "sam", "refit", "shift"]
            ],
        )
    return summary


def main():
    lock = read(run.LOCK)
    if (
        lock["files"] != run.bindings()
        or digest(run.PRED) != lock["predictions"]
        or digest(run.RULES) != lock["rules"]
    ):
        raise ValueError("Prediction lock mismatch")
    earlier, _ = previous.compile_rows()
    with (
        patch.object(j, "BLIND", BLIND),
        patch.object(j, "WORK", WORK),
        patch.object(j.p, "SELECTED", run.SELECTED),
    ):
        labels = j.blind_targets()
    cat = read(run.CAT)
    windows = []
    photos = {}
    for file in (j.p.SELECTED, run.SELECTED):
        for row in read(file):
            key = row["key"]
            windows.append(
                dict(
                    key=key,
                    eligible=row["eligible"],
                    detected=row["detections"],
                    code=row.get("code"),
                    fresh=file == run.SELECTED,
                    photo=previous.link(row["file"]),
                )
            )
            if file == run.SELECTED and "code" in row:
                photos[row["code"]] = cat[key]
    locations = {r["code"]: r for r in read(CAT)}
    sheet = read(run.PRED)
    for i, r in enumerate(sheet):
        code = r["code"]
        if r["fresh"]:
            y, label = labels.pop(code)
            f = photos[code]
            if f["sha"] != r["sha"]:
                raise ValueError("Wrong transfer photo")
            r["photo"] = previous.link(f["photo"])
            r["review"] = dict(
                code=code,
                number=code,
                kind="transfer",
                title="Canberra",
                confidence=label["confidence"],
                note=label["note"] + " " + label["uncertain"],
                targets=dict(fresh=dict(truth=j.DUMP(y))) if y is not None else {},
            )
        else:
            prev = earlier[i]
            if (prev["sha"], prev["code"], prev["kind"]) != (r["sha"], code, r["kind"]):
                raise ValueError("Pairing")
            r.update(review=prev["review"], photo=prev["photo"])
            if r["kind"] == "local":
                o = locations.pop(code)
                if o["sha"] != r["sha"]:
                    raise ValueError("Wrong origin")
                c = j.POLY(r["drawings"]["before"]).centroid
                r["xy"] = [o["origin"][0] + c.x, o["origin"][1] + c.y]
        evaluate(r)
    if (
        labels
        or locations
        or len(sheet) != lock["count"]
        or len(earlier) + len(photos) != len(sheet)
    ):
        raise ValueError("Unaccounted records")
    scores = summarize(sheet)
    fit.seal(OUT / "comparison.json", scores)
    data = dict(
        rows=sheet,
        summary=scores,
        windows=windows,
        fit=validation(),
        calibration=read(run.RULES),
        lock=digest(run.LOCK),
    )
    fit.seal(PACKET, data)
    paths = [
        run.LOCK,
        CAT,
        BLIND,
        Path(__file__),
        Path(layers.__file__),
        Path(j.__file__),
        Path(previous.__file__),
        OUT / "comparison.json",
        OUT / "queue.json",
        OUT / "ablation.json",
        PACKET,
    ]
    fit.seal(LOCK, dict(files={str(f): digest(f) for f in paths}))


if __name__ == "__main__":
    main()
