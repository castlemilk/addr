"""Separate image registration from the residual shape on the already frozen photo replays."""

from collections import defaultdict

import numpy as np

from . import judge_eave_pairs as judge
from . import predict_eave_pairs as pred
from .capture_eave_pairs import OUT, WORK, digest, read
from .train_eave_observer import seal


def main():
    data = read(WORK / "joined.json")
    if read(OUT / "comparison.json") | read(OUT / "replay.json") != data["summary"]:
        raise ValueError("Wrong replay")
    rows = {}
    groups = defaultdict(list)
    drift = {}
    for r in data["rows"]:
        if r["kind"] != "local":
            continue
        name = r["group"] + "_review"
        t = r["targets"].get(name)
        if not t:
            continue
        info = r["alignment"]
        for k in ("parallel", "colour"):
            q = pred.io.poly(r["drawings"][k])
            r["drawings"][k + "_photo"] = pred.io.dump(
                pred.s.translate_view(q, r["motion"], r["g"])
            )
        y = pred.io.poly(t["truth"])
        sub = judge.grade(
            {
                **r,
                "drawings": {
                    k: v
                    for k, v in r["drawings"].items()
                    if k
                    in ["atlas", "before", "view", "registered", "parallel_photo", "colour_photo"]
                },
            },
            y,
        )
        for k in ["atlas", "before", "view", "registered"]:
            if t["values"][k] != sub["values"][k]:
                raise ValueError("Photo drift")
        rows[r["id"]] = dict(
            drawings={k: r["drawings"][k] for k in ["colour_photo", "parallel_photo"]},
            values={k: sub["values"][k] for k in ["colour_photo", "parallel_photo"]},
        )
        if info["status"] != "weak":
            d = np.asarray(info["metres"])
            drift[r["id"]] = dict(
                reference=float(np.linalg.norm(d)),
                fit=float(np.linalg.norm(r["motion"] - d)),
                learned=float(np.linalg.norm(r["learned"]["motion"] - d)),
                observed=bool(r["registration"]),
            )
        valid = info["before"] >= 0.8
        for k in [
            name,
            "matched" if valid else "disputed",
            "available" if r["registration"] else "noVote",
        ]:
            groups[k].append(sub)
        if not valid:
            groups["disputed_" + info["status"]].append(sub)
    results = {k: judge.summary(v) for k, v in groups.items()}
    for k, arms in results.items():
        print(
            k,
            arms["before"]["n"],
            [
                (
                    tag,
                    arms[tag]["misses"],
                    arms[tag]["falseAdd"],
                    arms[tag]["falseCut"],
                    round(arms[tag]["iou"], 3),
                )
                for tag in ["atlas", "registered", "parallel_photo", "view", "colour_photo"]
            ],
        )
    seal(
        OUT / "photo-scores.json",
        dict(metrics=results, motion=drift, rows=rows, source=digest(WORK / "joined.json")),
    )


if __name__ == "__main__":
    main()
