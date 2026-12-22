"""Replay a learned global shift separately from archive shape. Seal before opening comparisons."""

from collections import defaultdict

import cv2
import joblib
import torch
from shapely import box

from ..roof_corner_anchors import spans
from . import judge_eave_pairs as judge
from . import motion_eave_pairs as motion
from . import predict_eave_pairs as pred
from . import solve_eave_pairs as s
from .capture_eave_pairs import OUT, WORK, digest, read
from .train_eave_observer import seal

DB = WORK / "joined.json"
LOCK = OUT / "motion-checked-lock.json"
PRED = WORK / "motion-predictions.json"


def predict():
    info = read(motion.FIT)
    if (
        digest(motion.FILE) != info["model"]
        or digest(motion.__file__) != info["source"]
        or digest(pred.LOCK) != info["parent"]
        or pred.bindings() != read(pred.LOCK)["files"]
    ):
        raise ValueError("Motion model drift")
    models = joblib.load(motion.FILE)
    engines = pred.cal.Engine(), pred.old.Engine()
    proposals = {}
    for key, kind, img, p, g, sha, _ in pred.previous.BASE.local():
        if kind != "local":
            raise ValueError("Motion replay expects local inputs only")
        fx, _ = motion.evidence(engines, img, sha, p, g)
        _, _, n, span = spans(p)
        xy, changes = motion.infer(models, fx, n, span * g)
        q, state = s.fit(p, g, img.shape[1::-1], changes, 0)
        view = s.translate_view(q, xy, g)
        moved = s.translate_view(p, xy, g)
        valid = box(0, 0, *img.shape[1::-1]).covers(view) and box(0, 0, *img.shape[1::-1]).covers(
            moved
        )
        if not valid:
            state = "off frame"
            moved = view = q = p
        proposals[key] = dict(
            sha=sha,
            source=pred.io.dump(p),
            learned=dict(motion=xy.tolist(), valid=valid, changes=changes, state=state),
            drawings=dict(
                residual=pred.io.dump(q), reproject=pred.io.dump(view), realign=pred.io.dump(moved)
            ),
        )
    if len(proposals) != 190:
        raise ValueError("Incomplete run")
    seal(PRED, proposals)
    if digest(PRED) != read(OUT / "motion-lock.json")["predictions"]:
        raise ValueError("Different motion predictions")
    seal(
        LOCK,
        dict(
            source=digest(__file__),
            fit=digest(motion.FIT),
            predictions=digest(PRED),
            count=len(proposals),
        ),
    )


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    predict()
    for f, h in read(judge.RESULT)["files"].items():
        if digest(f) != h:
            raise ValueError(f)
    data = read(judge.DB)
    proposals = read(PRED)
    cohorts = defaultdict(list)
    for r in data["rows"]:
        if r["kind"] != "local":
            continue
        u = proposals.pop(r["code"])
        if r["sha"] != u["sha"] or u["source"] != r["drawings"]["before"]:
            raise ValueError("Source mismatch")
        r["drawings"].update(u["drawings"])
        r["learned"] = u["learned"]
        for k, t in r["targets"].items():
            new = judge.grade(r, pred.io.poly(t["truth"]))
            for name, v in t["values"].items():
                if v != new["values"][name]:
                    raise ValueError("Replay drift")
            r["targets"][k] = new
            cohorts[k].append(new)
            if r["alignment"]["before"] is not None and r["alignment"]["before"] < 0.8:
                if k == r["group"]:
                    cohorts["disputed"].append(new)
                if k.endswith("_review"):
                    cohorts["disputed_review"].append(new)
    if proposals:
        raise ValueError("Unjoined")
    scores = {k: judge.summary(v) for k, v in cohorts.items()}
    data["summary"].update(scores)
    seal(OUT / "replay.json", scores)
    seal(DB, data)
    for k, arms in scores.items():
        names = (
            ["before", "atlas", "view", "realign", "reproject"]
            if k.endswith("review")
            else ["before", "atlas", "joint", "residual"]
        )
        print(
            k,
            [
                (name, arms[name]["misses"], arms[name]["falseAdd"], round(arms[name]["iou"], 4))
                for name in names
            ],
        )


if __name__ == "__main__":
    main()
