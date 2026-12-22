"""Seal model-only output before accessing independent ridge references and compare the exact prior release."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .. import ridge_selection as model
from . import ridge_selection_roofs as data

old, cases, OUT = data.old, data.cases, data.OUT


def rows(panel):
    if panel == "flagged":
        f = old.read(OUT / "flagged-join.json")
        return [r for r in cases.existing() if (r["source"], r["peer"]) == (f["source"], f["peer"])]
    return data.records(panel)


def draw(r):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    im = cases.image(r)
    shape = cases.prior.footprint(r["sourceEave"])
    item = dict(id=r["peer"], eave=r["peerEave"], independentRidges=r["peerLines"])
    result = dict(
        source=r["source"],
        peer=r["peer"],
        tile=r["tile"],
        window=r["window"],
        pixels=hashlib.sha256(im.tobytes()).hexdigest(),
    )
    for name, fn in (("before", model.base.find), ("after", model.find)):
        source, lines = fn(im, shape, r["g"], r["sourceLines"], [item])
        result[name] = dict(
            lines=lines, ownedSource=[source[q["incomingSlot"]]["points"] for q in lines]
        )
    return result


def binding(panel):
    names = (
        "selection.json",
        "joined-field.npz",
        "joined-strips.npz",
        "strips.json",
        "field.json",
        "crossing.npz",
        "match.npz",
        "finite.npz",
        "unsupported.npz",
        "registration.json",
    )
    files = [OUT / k for k in names]
    files.extend(
        [Path(x.__file__) for x in (model, model.base, model.field, model.strips, cases, data)]
    )
    files.extend([Path(__file__), OUT / panel / "drawings.jsonl", data.PARENT / "manifest.json"])
    if panel == "fresh":
        files.extend([OUT / "fresh-photos.json", OUT / "fresh-roof-drawings.jsonl"])
    return {str(q): data.sha(q) for q in files}


def freeze(panel):
    records = rows(panel)
    if panel == "fresh":
        print("Originals verified", data.verify_photos(), flush=True)
    with ProcessPoolExecutor(5) as pool:
        pred = list(pool.map(draw, records, chunksize=2))
    if panel in ("previous", "flagged"):
        subset = "fresh" if panel == "previous" else "recheck"
        prior = {
            (d["source"], d["peer"]): d
            for d in old.corpus.records(data.PARENT / subset / "drawings.jsonl")
        }
        for d in pred:
            p = prior[d["source"], d["peer"]]
            if (
                d["before"]["lines"] != p["after"]
                or d["before"]["ownedSource"] != p["ownedSource"]["after"]
            ):
                raise ValueError("Prior drawing changed")
    (OUT / panel).mkdir(exist_ok=True)
    old.corpus.jsonl(OUT / panel / "drawings.jsonl", pred)
    old.corpus.save(OUT / panel / "seal.json", binding(panel))
    print("Sealed", panel, len(pred), "unchanged pair windows", flush=True)


def score(panel):
    if old.read(OUT / panel / "seal.json") != binding(panel):
        raise ValueError("Predictions, model or photographs changed")
    group = rows(panel)
    draws = list(old.corpus.records(OUT / panel / "drawings.jsonl"))
    missed = old.read(data.PARENT / "fresh/remaining.json") if panel == "previous" else []
    eligible = {(r["source"], r["peer"], r["mark"]) for r in missed if r["bothSidesCandidate"]}
    totals = {k: Counter() for k in ("before", "after")}
    gains = []
    losses = []
    debt = []
    table = []
    foc = 0
    connected_recoveries = 0
    for r, d in zip(group, draws, strict=True):
        refs, _ = cases.reference(r)
        pair = (r["source"], r["peer"])
        g = r["g"]
        if pair != (d["source"], d["peer"]):
            raise ValueError("Wrong roof pair")
        traces = {}
        connected = {}
        row = dict(source=pair[0], peer=pair[1], tile=r["tile"], marks=[])
        for arm in totals:
            pred = d[arm]["lines"]
            scores, matches = cases.assess(pred, refs, g)
            verified = set()
            for i, j in matches.items():
                owned = np.asarray(d[arm]["ownedSource"][j]) * g
                gap = np.linalg.norm(
                    owned[pred[j]["incomingEnd"]] - np.asarray(pred[j]["points"][0]) * g
                )
                if gap <= 0.65 and cases.line_match_pairs(
                    [refs[i]["source"].tolist()], [owned.tolist()]
                ):
                    verified.add(i)
            connected[arm] = verified
            scores["bothSidesMatched"] = len(verified)
            totals[arm].update(scores)
            row[arm] = dict(
                **scores,
                falseIndices=[j for j in range(len(pred)) if j not in set(matches.values())],
            )
            traces[arm] = matches
        for i, m in enumerate(refs):
            actual = (pair[0], pair[1], m["mark"])
            before = traces["before"].get(i)
            after = traces["after"].get(i)
            row["marks"].append(
                dict(
                    mark=m["mark"],
                    near=(m["source"] / g).tolist(),
                    far=(m["peer"] / g).tolist(),
                    before=before,
                    after=after,
                    beforeBothSides=i in connected["before"],
                    afterBothSides=i in connected["after"],
                    previouslyReachableMiss=actual in eligible,
                )
            )
            if before is None and after is not None:
                gains.append(actual)
                if actual in eligible:
                    foc += 1
                    connected_recoveries += int(i in connected["after"])
            if before is not None and after is None:
                losses.append(actual)
        if row["before"]["unsupportedM"] > 0.5 or row["after"]["unsupportedM"] > 0.5:
            debt.append(
                dict(
                    source=r["source"],
                    peer=r["peer"],
                    beforeM=row["before"]["unsupportedM"],
                    afterM=row["after"]["unsupportedM"],
                )
            )
        table.append(row)
    if panel == "previous":
        last = old.read(data.PARENT / "fresh/scores.json")["totals"]["after"]
        if any(not np.isclose(totals["before"][k], v, atol=1e-6) for k, v in last.items()):
            raise ValueError("Published prior metrics did not reproduce")
        if len(eligible) != 31:
            raise ValueError("Incorrect original diagnostic group")
    report = dict(
        pairs=len(group),
        buildings=len({r[k] for r in group for k in ("source", "peer")}),
        cells=len({r["tile"] for r in group}),
        totals=totals,
        regained=gains,
        lost=losses,
        focusCount=len(eligible),
        focusRecovered=foc,
        focusRecoveredAndConnected=connected_recoveries,
    )
    old.corpus.save(OUT / panel / "per-pair.json", table)
    old.corpus.save(OUT / panel / "scores.json", report)
    old.corpus.save(OUT / panel / "unsupported.json", debt)
    print(
        panel,
        len(group),
        dict(totals["before"]),
        dict(totals["after"]),
        "focus repaired",
        foc,
        "gained",
        len(gains),
        "lost",
        len(losses),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("freeze", "score"))
    p.add_argument("panel", choices=("previous", "flagged", "fresh"))
    a = p.parse_args()
    {"freeze": freeze, "score": score}[a.step](a.panel)
