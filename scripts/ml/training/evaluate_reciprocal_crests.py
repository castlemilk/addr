"""Lock predictions from both directions before comparing them with the untouched survey."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .. import reciprocal_crest as model
from . import evaluate_ridge_selection as older
from . import reciprocal_crest_roofs as data

cases, old, OUT = data.cases, data.old, data.OUT


def records(panel):
    if panel == "plane":
        return older.rows("flagged")
    return data.records(panel)


def draw(r):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    primary = cases.image(r)
    second = data.earlier.second(r)
    shell = cases.prior.footprint(r["sourceEave"])
    item = dict(id=r["peer"], eave=r["peerEave"], independentRidges=r["peerLines"])
    args = (primary, shell, r["g"], r["sourceLines"], [item])
    out = dict(
        source=r["source"],
        peer=r["peer"],
        tile=r["tile"],
        primary=hashlib.sha256(primary.tobytes()).hexdigest(),
        second=hashlib.sha256(second.tobytes()).hexdigest(),
    )
    for name, call in (("before", model.base.parent.find), ("after", model.find)):
        source, lines = call(*args, **({"second": second} if name == "after" else {}))
        out[name] = dict(
            lines=lines, ownedSource=[source[q["incomingSlot"]]["points"] for q in lines]
        )
    return out


def fingerprint(panel):
    files = [
        Path(__file__),
        Path(model.__file__),
        Path(model.base.__file__),
        Path(model.base.field.__file__),
        Path(data.__file__),
        OUT / "weights.json",
        OUT / "operating-point.json",
        OUT / panel / "drawings.jsonl",
        data.earlier.PARENT / "manifest.json",
    ]
    files += [OUT / (n + ".npz") for n in old.read(OUT / "weights.json")["files"]]
    files += [
        data.earlier.OUT / name
        for name in (
            "heads.json",
            "rivals.json",
            "gable-field.npz",
            "flat-roof.npz",
            "rivals.npz",
            "complete.npz",
            "support.npz",
            "match.npz",
            "quality.npz",
        )
    ]
    if panel == "confirmation":
        files += [
            OUT / f
            for f in (
                "confirmation-roofs.json",
                "confirmation-photos.json",
                "confirmation-upstream.jsonl",
            )
        ]
    return {str(f): data.earlier.sha(f) for f in files}


def freeze(panel):
    root = OUT / panel
    root.mkdir(exist_ok=True)
    if panel == "confirmation":
        photos = old.read(OUT / "confirmation-photos.json")
        ids = {r["id"] for r in photos}
        hs = {r["image"]["sha256"] for r in photos}
        tiles = {r["spatialGroup"] for r in photos}
        if len(ids) != len(photos) or len(hs) != len(photos):
            raise ValueError("Repeated confirmation chip")
        for folder, files in (
            (data.earlier.PARENT, ("train", "dev", "fresh")),
            (data.earlier.previous.PARENT, ("train", "dev", "fresh", "surface-training")),
            (data.earlier.OUT, ("fresh",)),
        ):
            for split in files:
                others = old.read(folder / (split + "-photos.json"))
                if any(
                    v["id"] in ids
                    or v["image"]["sha256"] in hs
                    or (split != "fresh" and v["spatialGroup"] in tiles)
                    for v in others
                ):
                    raise ValueError("Reused confirmation roof, chip or training geography")
    rr = records(panel)
    with ProcessPoolExecutor(5 if len(rr) > 5 else 1) as pool:
        rows = list(pool.map(draw, rr, chunksize=2))
    if panel in ("review", "offset", "fresh"):
        initial_draw = list(old.corpus.records(data.earlier.OUT / panel / "drawings.jsonl"))
        for a, b in zip(rows, initial_draw, strict=True):
            if (a["primary"], a["second"], a["before"]) != (
                b["primaryHash"],
                b["secondHash"],
                b["before"],
            ):
                raise ValueError("First comparison changed")
    old.corpus.jsonl(root / "drawings.jsonl", rows)
    old.corpus.save(root / "seal.json", fingerprint(panel))
    print("Frozen", panel, len(rows), flush=True)


def score(panel):
    root = OUT / panel
    if old.read(root / "seal.json") != fingerprint(panel):
        raise ValueError("Model or drawings changed")
    totals = {k: Counter() for k in ("before", "after")}
    changes = Counter()
    report = []
    prior = {
        (r["source"], r["peer"], r["mark"]): r
        for r in old.read(data.earlier.PARENT / "previous/candidate-decisions.json")
    }
    for r, d in zip(records(panel), old.corpus.records(root / "drawings.jsonl"), strict=True):
        if (r["source"], r["peer"]) != (d["source"], d["peer"]):
            raise ValueError("Drawing ID mismatch")
        refs, _ = cases.reference(r)
        record = dict(source=r["source"], peer=r["peer"], tile=r["tile"], marks=[])
        matched = {}
        for arm in totals:
            lines = d[arm]["lines"]
            own = d[arm]["ownedSource"]
            m, h = cases.assess(lines, refs, r["g"])
            both = set()
            for i, j in h.items():
                s = np.asarray(own[j]) * r["g"]
                if (
                    cases.line_match_pairs([refs[i]["source"].tolist()], [s.tolist()])
                    and np.linalg.norm(
                        s[lines[j]["incomingEnd"]] - np.array(lines[j]["points"][0]) * r["g"]
                    )
                    <= 0.65
                ):
                    both.add(i)
            m["bothSidesMatched"] = len(both)
            totals[arm].update(m)
            matched[arm] = (h, both)
            record[arm] = dict(
                **m, falseIndices=[j for j in range(len(lines)) if j not in h.values()]
            )
        for i, m in enumerate(refs):
            b = i in matched["before"][0]
            a = i in matched["after"][0]
            known = prior.get((r["source"], r["peer"], m["mark"]))
            changes["gained"] += int(a and not b)
            changes["lost"] += int(b and not a)
            if known:
                changes["oldCandidates"] += 1
                changes["oldMatchedBefore"] += int(b)
                changes["oldMatchedAfter"] += int(a)
                if known["outcome"] == "crossing below drawing threshold":
                    changes["skipped"] += 1
                    changes["skippedRecovered"] += int(a)
                    changes["skippedConnected"] += int(i in matched["after"][1])
            record["marks"].append(
                dict(
                    mark=m["mark"],
                    before=b,
                    after=a,
                    afterBoth=i in matched["after"][1],
                    near=(m["source"] / r["g"]).tolist(),
                    far=(m["peer"] / r["g"]).tolist(),
                )
            )
        report.append(record)
    if panel in ("fresh", "review", "offset"):
        earlier = old.read(data.earlier.OUT / panel / "scores.json")["totals"]["before"]
        if any(not np.isclose(totals["before"][k], v, atol=1e-6) for k, v in earlier.items()):
            raise ValueError("Prior score changed")
    old.corpus.save(root / "per-pair.json", report)
    result = dict(
        pairs=len(report), tiles=sorted({r["tile"] for r in report}), totals=totals, changes=changes
    )
    old.corpus.save(root / "scores.json", result)
    print(panel, {k: dict(v) for k, v in totals.items()}, changes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("freeze", "score"))
    p.add_argument("panel", choices=("review", "offset", "fresh", "confirmation", "plane"))
    a = p.parse_args()
    (freeze if a.stage == "freeze" else score)(a.panel)
