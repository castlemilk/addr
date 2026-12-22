"""Lock all three drawings before scoring one-to-one finite joins against the independent survey."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .. import joined_gable as model
from . import joined_gable_roofs as data

cases, old, OUT = data.cases, data.old, data.OUT
ARMS = ("before", "single", "dual")


def draw(r):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    first = cases.image(r)
    other = data.second(r)
    a = cases.prior.footprint(r["sourceEave"])
    item = dict(id=r["peer"], eave=r["peerEave"], independentRidges=r["peerLines"])
    args = (first, a, r["g"], r["sourceLines"], [item])
    record = dict(
        source=r["source"],
        peer=r["peer"],
        tile=r["tile"],
        window=r["window"],
        primaryHash=hashlib.sha256(first.tobytes()).hexdigest(),
        secondHash=hashlib.sha256(other.tobytes()).hexdigest(),
    )
    for arm in ARMS:
        source, lines = (
            model.parent.find(*args)
            if arm == "before"
            else model.find(*args, second=other if arm == "dual" else None)
        )
        record[arm] = dict(
            lines=lines, ownedSource=[source[q["incomingSlot"]]["points"] for q in lines]
        )
    return record


def fingerprints(panel):
    files = [
        Path(__file__),
        Path(model.__file__),
        Path(model.field.__file__),
        Path(model.roof_form.__file__),
        Path(model.hip_ends.__file__),
        Path(model.parent.__file__),
        Path(data.__file__),
        data.PARENT / "manifest.json",
        OUT / "policy.json",
        OUT / "heads.json",
        OUT / "field.json",
        OUT / "rivals.json",
        OUT / "flat-roof.json",
        OUT / "hip-ends.json",
        OUT / "hip-policy.json",
        OUT / "registration.json",
        OUT / (panel + "/drawings.jsonl"),
    ]
    files += [
        OUT / (k + ".npz")
        for k in (
            "gable-field",
            "match",
            "quality",
            "complete",
            "support",
            "rivals",
            "flat-roof",
            "hip-ends",
        )
    ]
    if panel == "fresh":
        files += [OUT / "fresh-photos.json", OUT / "fresh-roof-drawings.jsonl"]
    return {str(path): data.sha(path) for path in files}


def freeze(panel):
    if panel == "fresh":
        print(
            "Verified native photographs of",
            data.verify(),
            "previously unused buildings",
            flush=True,
        )
    rows = data.records(panel)
    with ProcessPoolExecutor(5) as pool:
        draws = list(pool.map(draw, rows, chunksize=2))
    if panel in ("offset", "review"):
        name = "previous" if panel == "review" else "fresh"
        frozen = list(old.corpus.records(data.PARENT / name / "drawings.jsonl"))
        for a, b in zip(draws, frozen, strict=True):
            if (a["source"], a["peer"], a["primaryHash"], a["before"]) != (
                b["source"],
                b["peer"],
                b["pixels"],
                b["after"],
            ):
                raise ValueError("Archived parent prediction changed")
    root = OUT / panel
    root.mkdir(exist_ok=True)
    old.corpus.jsonl(root / "drawings.jsonl", draws)
    old.corpus.save(root / "seal.json", fingerprints(panel))
    print("Sealed", panel, len(draws), flush=True)


def score(panel):
    root = OUT / panel
    if old.read(root / "seal.json") != fingerprints(panel):
        raise ValueError("Prediction or model changed since sealing")
    focus = {
        (r["source"], r["peer"], r["mark"])
        for r in old.read(data.PARENT / "previous/candidate-decisions.json")
        if r["outcome"] == "crossing below drawing threshold"
    }
    if len(focus) != 23:
        raise ValueError("Incorrect diagnostic group")
    rows = data.records(panel)
    drawn = list(old.corpus.records(root / "drawings.jsonl"))
    totals = {k: Counter() for k in ARMS}
    stats = []
    changes = {k: Counter() for k in ARMS[1:]}
    for r, d in zip(rows, drawn, strict=True):
        if (r["source"], r["peer"]) != (d["source"], d["peer"]):
            raise ValueError("Mismatched roof")
        q = dict(source=r["source"], peer=r["peer"], tile=r["tile"], marks=[])
        refs, _ = cases.reference(r)
        matched = {}
        both = {}
        for arm in ARMS:
            bundle = d[arm]
            lines = bundle["lines"]
            m, hits = cases.assess(lines, refs, r["g"])
            matched[arm] = hits
            connected = set()
            for i, j in hits.items():
                link = lines[j]
                source = np.asarray(bundle["ownedSource"][j]) * r["g"]
                if np.linalg.norm(
                    source[link["incomingEnd"]] - np.asarray(link["points"][0]) * r["g"]
                ) <= 0.65 and cases.line_match_pairs(
                    [refs[i]["source"].tolist()], [source.tolist()]
                ):
                    connected.add(i)
            m["bothSidesMatched"] = len(connected)
            both[arm] = connected
            totals[arm].update(m)
            q[arm] = dict(
                **m, falseIndices=[j for j in range(len(lines)) if j not in hits.values()]
            )
        for i, ref in enumerate(refs):
            key = (r["source"], r["peer"], ref["mark"])
            m = dict(
                mark=ref["mark"],
                near=(ref["source"] / r["g"]).tolist(),
                far=(ref["peer"] / r["g"]).tolist(),
                focus=key in focus,
            )
            for arm in ARMS:
                m[arm] = matched[arm].get(i)
                m[arm + "Both"] = i in both[arm]
            for arm in ARMS[1:]:
                counts = changes[arm]
                counts["regained"] += int(m["before"] is None and m[arm] is not None)
                counts["lost"] += int(m["before"] is not None and m[arm] is None)
                counts["focusTotal"] += int(m["focus"])
                counts["focusRecovered"] += int(m["focus"] and m[arm] is not None)
                counts["focusConnected"] += int(m["focus"] and i in both[arm])
            q["marks"].append(m)
        stats.append(q)
    if panel in ("review", "offset"):
        p = data.PARENT / ("previous" if panel == "review" else "fresh") / "scores.json"
        for k, v in old.read(p)["totals"]["after"].items():
            if not np.isclose(totals["before"][k], v, atol=1e-6):
                raise ValueError("Baseline metric changed: " + k)
    old.corpus.save(root / "per-pair.json", stats)
    report = dict(
        pairs=len(rows),
        buildings=len({r[k] for r in rows for k in ("source", "peer")}),
        tiles=len({r["tile"] for r in rows}),
        totals=totals,
        changes=changes,
    )
    old.corpus.save(root / "scores.json", report)
    print(panel, {k: dict(v) for k, v in totals.items()}, changes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    p.add_argument("panel", choices=("review", "offset", "fresh"))
    a = p.parse_args()
    {"freeze": freeze, "score": score}[a.stage](a.panel)
