"""Join labels after both locks. The diagnostic side match never alters a prediction."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely import Polygon
from shapely.geometry import shape

from ..roof_corner_anchors import spans
from . import predict_eave_observer as p
from . import shift_eave_observer as shift
from .capture_eave_observer import OUT, PREV, WORK, digest, read
from .judge_corner_anchors import DETAIL
from .judge_whole_eaves import measure, metrics

TRIAL = WORK / "scores.json"
REVIEW = PREV / "traces.json"
BLIND = WORK / "blind.json"
POLY = p.run.io.poly
DUMP = p.run.io.dump


def signed_match(roof, target, g):
    """Pair each original eave at most once with a directionally compatible reference.
    Require 50% mutual longitudinal coverage and <=12 degrees. High residual rotations
    and missing spans are different from a poor peak even when they share one endpoint.
    """
    a, t, n, lens = spans(roof)
    b, r, u, sizes = spans(target)
    start = ((b[None] - a[:, None]) * t[:, None]).sum(-1)
    end = start + (t @ r.T) * sizes[None]
    common = np.maximum(0, np.minimum(end, lens[:, None]) - np.maximum(start, 0))
    frac = common / np.maximum(lens[:, None], sizes[None]).clip(1e-8)
    z = ((b[None] - a[:, None]) * n[:, None]).sum(-1) * g
    endz = z + (n @ r.T) * sizes[None] * g
    cost = np.maximum(np.abs(z), np.abs(endz)) + 0.6 * (1 - frac)
    ok = (n @ u.T >= np.cos(np.deg2rad(12))) & (frac >= 0.5)
    left, right = linear_sum_assignment(np.where(ok, cost, 1e6))
    return {
        int(i): dict(
            ref=int(j),
            need=float((z[i, j] + endz[i, j]) / 2),
            ends=[float(z[i, j]), float(endz[i, j])],
            common=float(frac[i, j]),
        )
        for i, j in zip(left, right, strict=True)
        if ok[i, j]
    }


def classify(e, match, reason, moved):
    if not match:
        return "no_pair"

    def error(d):
        return max(abs(d - a) for a in match["ends"])

    if error(0) <= 0.35:
        return "already"
    if error(match["need"]) > 0.35:
        return "rotation"
    if abs(match["need"]) > 2.2:
        return "reach"
    if e["state"] == "short":
        return "short"
    if error(e["offset"]) > 0.35:
        if e["alternative"] is not None and error(e["alternative"]) <= 0.35:
            return "runner_up"
        return "limit" if e["state"] == "limit" else "wrong_peak"
    if e["state"] != "eligible":
        return e["state"]
    if reason != "drawn":
        return "geometry"
    if error(moved) > 0.35:
        return "cutoff"
    return "used"


def diagnose(row, y, values):
    q = POLY(row["drawings"]["before"])
    g = row["g"]
    matches = signed_match(q, y, g)
    sides = []
    for i, _ in enumerate(row["heads"]["sam"]):
        m = matches.get(i)
        a = {
            k: classify(
                row["heads"][k][i],
                m,
                row["stages"][k]["reason"],
                row["stages"][k + "_auto"]["drawn"][i],
            )
            for k in p.NAMES
        }
        sides.append(dict(match=m, first=a))
    # Whole-outline outcomes stay distinct from the normal-offset diagnostic.
    v = values["sam"]
    base = values["before"]
    final = values["sam_auto"]
    if base["maxM"] <= 0.35:
        why = "within"
    elif final["maxM"] <= 0.35:
        why = "recovered"
    elif v["maxM"] <= 0.35:
        why = "cutoff"
    elif row["stages"]["sam"]["reason"] != "drawn":
        why = row["stages"]["sam"]["reason"]
    elif (
        len(matches) != len(sides)
        or len(matches) != len(spans(y)[0])
        or len(q.interiors) != len(y.interiors)
    ):
        why = "unpaired"
    else:
        why = "fit"
    return dict(sides=sides, referenceOnly=len(spans(y)[0]) - len(matches), cause=why)


def blind_targets():
    records = read(BLIND)
    source = read(p.SELECTED)
    mark = {z["code"]: z for z in records}
    answers = {}
    if len(mark) != len(records):
        raise ValueError("Duplicate read")
    for row in source:
        if "code" not in row:
            continue
        k = row["code"]
        label = mark.pop(k)
        c = row["crop"]
        x, y, w, h = [c[j] for j in ("left", "top", "width", "height")]
        with Image.open(row["file"]) as image:
            rgb = np.asarray(image.convert("RGB"))[y : y + h, x : x + w]
        if hashlib.sha256(rgb.tobytes()).hexdigest() != label["sha"]:
            raise ValueError("Read wrong area " + k)
        with Image.open(WORK / "anonymous" / (k + ".png")) as chip:
            if not np.array_equal(rgb, np.asarray(chip.convert("RGB"))):
                raise ValueError(k)
        pts = label["points"]
        target = None
        if pts:
            if len(pts) != 4 or label["confidence"] not in ("medium", "high"):
                raise ValueError(k)
            target = Polygon(np.asarray(pts) + [x, y])
            if not target.is_valid or target.area <= 0:
                raise ValueError(k)
        answers[k] = (target, label)
    if mark:
        raise ValueError("Unmatched")
    return answers


def verify():
    shift.verified()
    seal = read(shift.LOCK)
    if (
        seal["predictions"] != digest(shift.PRED)
        or seal["parent"] != digest(p.LOCK)
        or seal["script"] != digest(shift.__file__)
        or seal["plan"] != digest(OUT / "shift-plan.md")
    ):
        raise ValueError("Shift mismatch")


def main():
    verify()
    annotations = blind_targets()
    archive = {
        r["code"]: (name, r)
        for name, records in read(DETAIL).items()
        if name in ("edited", "accepted")
        for r in records
    }
    manual = {r["number"]: r for r in read(REVIEW)}
    probes = read(p.fit.side.fit.MARKS)["rows"]
    cohorts = defaultdict(list)
    combined = []
    for row, s in zip(read(p.PRED), read(shift.PRED), strict=True):
        code, kind = s["key"]
        if [row["code"], row["kind"]] != s["key"]:
            raise ValueError("Binding")
        targets = {}
        num = code
        note = ""
        certainty = ""
        if kind == "local":
            tag, a = archive.pop(code)
            num = a["number"] or 0
            m = manual.pop(num)
            if m["sha"] != row["sha"] or m["group"] != tag:
                raise ValueError("Changed replay")
            targets[tag] = POLY(a["truth"])
            if m["values"]:
                targets[tag + "_review"] = POLY(m["drawings"]["direct"])
        elif kind == "transfer":
            target, label = annotations.pop(code)
            if target is not None:
                targets["blind"] = target
            note = label["note"] + " " + label["uncertain"]
            certainty = label["confidence"]
        else:
            if probes[code]["role"] != "check" or probes[code]["sha"] != row["sha"]:
                raise ValueError(code)
            targets[kind] = shape(probes[code]["full"])
        drawings = dict(row["drawings"], shift=s["shape"])
        roof = POLY(drawings["before"])
        report = dict(number=num, code=code, kind=kind, targets={}, note=note, confidence=certainty)
        for group, y in targets.items():
            values = {name: measure(roof, POLY(q), y, row["g"]) for name, q in drawings.items()}
            info = diagnose(row, y, values)
            report["targets"][group] = dict(truth=DUMP(y), values=values, **info)
            cohorts[group].append(
                dict(number=num, values=values, info=info, guard=row["stages"]["sam"]["reason"])
            )
        combined.append(report)
    if annotations or archive or manual or len(combined) != read(p.LOCK)["count"]:
        raise ValueError("Unpaired cases")
    results = {}
    queues = []
    for k, rs in cohorts.items():
        scores = metrics(rs)
        if k != "blind":
            old = read(PREV / "side/comparison.json")[k]
            for a, b in [("old_sam", "features"), ("old_rgb", "rgb"), ("before", "before")]:
                if scores[a] != old[b]:
                    raise ValueError("Baseline drift " + str((k, a, scores[a], old[b])))
        missed = [r for r in rs if r["values"]["before"]["maxM"] > 0.35]
        results[k] = dict(
            metrics=scores,
            first=Counter(r["info"]["cause"] for r in missed),
            edges={
                t: Counter(edge["first"][t] for r in rs for edge in r["info"]["sides"])
                for t in p.NAMES
            },
            unpaired=sum(v["info"]["referenceOnly"] for v in rs),
            geometry=Counter(r["guard"] for r in rs),
            worst={
                t: sorted(
                    [
                        (
                            r["number"],
                            round(r["values"][t]["iou"] - r["values"]["before"]["iou"], 6),
                        )
                        for r in rs
                    ],
                    key=lambda a: a[1],
                )[:3]
                for t in ["sam", "old_sam", "shift"]
            },
        )
        for r in missed:
            queues.append(
                dict(
                    cohort=k,
                    id=r["number"],
                    stage=r["info"]["cause"],
                    guard=r["guard"],
                    missingM2=r["values"]["before"]["missing"],
                    outsideM2=r["values"]["before"]["extra"],
                    rejectedIoUGain=round(
                        r["values"]["sam"]["iou"] - r["values"]["sam_auto"]["iou"], 6
                    ),
                    train=False,
                )
            )
    p.fit.seal(TRIAL, combined)
    p.fit.seal(OUT / "comparison.json", results)
    p.fit.seal(OUT / "queue.json", sorted(queues, key=lambda v: -v["missingM2"] - v["outsideM2"]))
    p.fit.seal(
        OUT / "judgement.json",
        dict(
            files={
                str(k): digest(k)
                for k in [
                    p.LOCK,
                    shift.LOCK,
                    BLIND,
                    REVIEW,
                    DETAIL,
                    Path(__file__),
                    TRIAL,
                    OUT / "comparison.json",
                    OUT / "queue.json",
                ]
            }
        ),
    )
    print("Checked", [(k, len(v)) for k, v in cohorts.items()])


if __name__ == "__main__":
    main()
