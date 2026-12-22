"""Seal the previous and trial drawings on identical photographs before opening the survey."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import wing_crease_agreement, wing_crease_confirmation, wing_crease_fit
from .. import wing_junction_choice as model
from .. import wing_valley_spans as old
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import check_wing_valley_spans as previous
from .small_eave_returns import digest, read, write
from .train_wing_junction_choice import WORK
from .train_wing_valley_spans import endpoint_gaps
from .valley_span_metrics import measure

OUT = Path("docs/mooroolbark-residential/wing-junction-choice")
PAIRS = WORK / "drawn-candidates"
FOCUS = "ID_CEB10CFD-AA82-4485-960F-A4E10180AF56"


def key(p):
    return tuple(sorted(tuple(x) for x in p))


def prediction(task):
    row = task[0]
    g, views, raw, prepared = previous.previous.photographic_input(task)
    base = previous.previous.trained()[0]
    graph = previous.previous.model.apply(raw, prepared, g, base["policy"], base["weights"])
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    old_card, base_weights = old.registered()
    optical, fusion = old.field_models()
    inputs = old.observe(graph, roof, g, views, base_weights, optical)
    capture = "single" if len(views) == 1 else "multiple"
    prior = result = graph
    diagnostic = {"paths": old.EMPTY, "scores": np.empty(0), "gates": np.empty(0), "review": []}
    if inputs is not None:
        outline, _, offers, legacy_prior = old.choose(inputs, g, fusion)
        prior = old.draw(
            graph,
            outline,
            g,
            offers,
            legacy_prior,
            old_card["policy"][capture],
            old_card["weights"],
        )
        card, session = model.registered()
        sight = model.inspect_pairs(inputs, graph, views, g, session)
        result, diagnostic = model.selection(
            graph,
            inputs,
            g,
            sight,
            model.fusion(),
            dict(**card["policy"][capture], capture=capture, weights=card["weights"]),
            legacy=(prior, legacy_prior),
        )
        result = model.finish(graph, result, diagnostic, inputs[0], g, views, card)
    path = PAIRS / (row["id"] + ".npz")
    np.savez_compressed(
        path, paths=diagnostic["paths"], scores=diagnostic["scores"], gates=diagnostic["gates"]
    )
    locked = {q["id"]: q["points"] for q in graph["lines"] if old.protected(q)}
    final = {q["id"]: q["points"] for q in result["lines"]}
    if any(final.get(k) != v for k, v in locked.items()):
        raise ValueError("Protected span moved on " + row["id"])
    before, after = [previous.eaves.valleys(r) for r in (prior, result)]
    a, b = ({key(q) for q in arm} for arm in (before, after))
    return dict(
        id=row["id"],
        before=before,
        after=after,
        changes=([dict(added=len(b - a), removed=len(a - b))] if a != b else []),
        review=diagnostic["review"],
        pool=digest(path),
        otherFolds={
            k: {
                arm: [q["points"] for q in r["lines"] if q["kind"] == k]
                for arm, r in (("before", prior), ("after", result))
            }
            for k in ("ridge", "hip")
        },
    )


def stamps():
    return dict(
        inference=digest(Path(model.__file__)),
        creaseEngine=digest(Path(wing_crease_fit.__file__)),
        concurrence=digest(Path(wing_crease_agreement.__file__)),
        retention=digest(Path(wing_crease_confirmation.__file__)),
        creaseWeights=digest(wing_crease_fit.STEM.with_suffix(".npz")),
        creasePolicy=digest(wing_crease_fit.STEM.with_suffix(".json")),
        weights=digest(model.MODEL.with_suffix(".onnx")),
        alignment=digest(model.MODEL.with_name(model.MODEL.name + "-alignment.npz")),
        fusion=digest(model.MODEL.with_suffix(".npz")),
        policy=digest(model.MODEL.with_suffix(".json")),
        baseline=digest(previous.WORK / "predictions.jsonl"),
        parent=previous.stamps(),
    )


def freeze():
    stamp = stamps()
    if stamp["baseline"] != read(previous.OUT / "comparison.json")["seal"]["predictions"]:
        raise ValueError("Wing-valley comparison baseline changed")
    base = {
        r["id"]: r
        for r in map(json.loads, (previous.WORK / "predictions.jsonl").read_text().splitlines())
    }
    p = WORK / "predictions.jsonl"
    PAIRS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(7) as pool, p.open("w") as f:
        for i, r in enumerate(pool.map(prediction, previous.eaves.replay_inputs(), chunksize=3), 1):
            last = base.pop(r["id"])
            if last["after"] != r["before"] or any(
                last["otherFolds"][k]["after"] != v["before"] for k, v in r["otherFolds"].items()
            ):
                raise ValueError("Prior drawing changed on " + r["id"])
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            if i % 200 == 0:
                print("Sealed roofs", i, flush=True)
    if base or stamps() != stamp:
        raise ValueError("Incomplete roster or model changed during test")
    write(WORK / "seal.json", dict(**stamp, predictions=digest(p)))


def direction(q):
    d = q[1] - q[0]
    return float(np.degrees(np.arctan2(d[1], d[0])) % 180)


def detail(q, ref, g):
    if q is None:
        return None
    q = np.asarray(q)
    ends = min((np.linalg.norm(v - ref, axis=1) * g for v in (q, q[::-1])), key=max)
    a = direction(q)
    b = direction(ref)
    return dict(
        points=q.tolist(),
        lengthM=float(np.linalg.norm(q[1] - q[0]) * g),
        angleDeg=a,
        angleErrorDeg=min(abs(a - b), 180 - abs(a - b)),
        endpointErrorsM=ends.tolist(),
    )


def report():
    previous.judge.score(WORK, OUT, Path(model.__file__), previous.OUT)
    audit = read(previous.OUT / "selection-audit.json")["roofs"]
    frozen = {
        r["id"]: r for r in map(json.loads, (WORK / "predictions.jsonl").read_text().splitlines())
    }
    legacy = {
        r["id"]: r
        for r in map(json.loads, (previous.WORK / "predictions.jsonl").read_text().splitlines())
    }
    groups = {}
    cases = {}
    focus = {}
    for row in previous.eaves.parent.population():
        uid = row["id"]
        g = row["metresPerPixel"]
        group = (
            "local"
            if row["split"] == "human-evaluation"
            else "stepped"
            if previous.eaves.parent.stepped(row)
            else "unstepped"
        )
        tally = groups.setdefault(group, Counter())
        truth = np.asarray(
            [q["points"] for q in row["internalLines"] if q["kind"] == "valley"]
        ).reshape(-1, 2, 2)
        data = frozen[uid]
        want = [m["index"] for m in audit.get(uid, []) if m["stage"] == "missedShortlist"]
        predicted = {a: np.asarray(data[a]).reshape(-1, 2, 2) for a in ("before", "after")}
        hits = {
            a: dict(line_match_pairs((truth * g).tolist(), (d * g).tolist()))
            for a, d in predicted.items()
        }
        scored = {a: measure((truth * g).tolist(), (d * g).tolist()) for a, d in predicted.items()}
        a, b = ({key(q) for q in data[k]} for k in ("before", "after"))
        old_base = {key(q) for q in legacy[uid]["before"]}
        prior_fresh = [j for j, q in enumerate(data["before"]) if key(q) not in old_base]
        prior_false = set(prior_fresh) - set(hits["before"].values())
        final_fresh = {j for j, q in enumerate(data["after"]) if key(q) not in old_base}
        final_new_hits = len(final_fresh & set(hits["after"].values()))
        tally.update(
            newRelativeToCommonParent=len(final_fresh),
            matchedRelativeToCommonParent=final_new_hits,
            unmatchedRelativeToCommonParent=len(final_fresh) - final_new_hits,
        )
        earlier = np.asarray(data["before"]).reshape(-1, 2, 2)
        after = predicted["after"]
        # Distinguish dropping a spurious line from redrawing the same spurious crease.
        later_false = [q * g for j, q in enumerate(after) if j not in hits["after"].values()]
        prior_bad = [earlier[j] * g for j in sorted(prior_false)]
        still_same = len(line_match_pairs(prior_bad, later_false))
        tally.update(
            oldNew=len(prior_fresh),
            oldNewUnmatched=len(prior_false),
            previousUnmatchedStillSameBranch=still_same,
            previousUnmatchedNoLongerFalseOnSameBranch=len(prior_false) - still_same,
            sameCoordinates=sum(key(earlier[j]) in b for j in prior_false),
            newDrawn=len(b - a),
            newMatched=sum(key(after[j]) not in a for j in hits["after"].values()),
            recovered=len(set(hits["after"]) - set(hits["before"])),
            lost=len(set(hits["before"]) - set(hits["after"])),
            preciseBefore=len(scored["before"]["precise"]),
            preciseAfter=len(scored["after"]["precise"]),
        )
        near = np.zeros(len(truth), bool)
        pass_ = near.copy()
        if want or uid == FOCUS:
            path = PAIRS / (uid + ".npz")
            if digest(path) != data["pool"]:
                raise ValueError("Decision evidence changed")
            with np.load(path) as f:
                gaps = endpoint_gaps(f["paths"], truth * g)
                near = (gaps <= 0.5).any(0)
                pass_ = (gaps[f["scores"] >= f["gates"]] <= 0.5).any(0)
            for j in want:
                tally.update(
                    previouslyDropped=1,
                    nowScored=int(near[j]),
                    passesCut=int(pass_[j]),
                    matched=int(j in hits["after"]),
                    precise=int(j in scored["after"]["precise"]),
                )
        if want or data["changes"] or group == "local":
            cases[uid] = dict(
                group=group,
                marked=len(truth),
                before=scored["before"],
                after=scored["after"],
                oldDropped=[
                    dict(
                        index=j,
                        scoredClose=bool(near[j]),
                        passedClose=bool(pass_[j]),
                        matched=j in hits["after"],
                        precise=j in scored["after"]["precise"],
                    )
                    for j in want
                ],
            )
        if uid == FOCUS:
            j = 2
            ref = truth[j]
            focus = dict(
                id=uid, index=j, survey=detail(ref, ref, g), directions="image x to y, modulo 180"
            )
            for mode in ("before", "after"):
                focus[mode] = (
                    detail(predicted[mode][hits[mode][j]], ref, g) if j in hits[mode] else None
                )
            previous_line = focus["before"]["points"]
            suggestions = [r for r in data["review"] if key(r["priorPoints"]) == key(previous_line)]
            focus["review"] = detail(suggestions[0]["points"], ref, g) if suggestions else None
            from .inspect_wing_junction_bearing import inspect

            inspect()
            fitted = read(WORK / "blind-bearing.json")
            if fitted["image"] != row["image"]["sha256"]:
                raise ValueError("Wrong bearing photograph")
            for trial in fitted["branches"]:
                if key(trial["original"]) == key(previous_line):
                    focus["photoFit"] = detail(trial["contrast"], ref, g)
                    focus["fitAgreement"] = trial["agreement"]
                    focus["fitAcceptedBeforeTopology"] = trial["fitAcceptedBeforeTopology"]
                    focus["agreementLimits"] = trial["thresholds"]
                    focus["learnedFit"] = detail(trial["learned"], ref, g)
                    focus["freeFitPassedScoreOnly"] = trial["scoreGain"] >= trial["cut"]
                    break
    write(
        OUT / "junction-audit.json",
        dict(toleranceM=0.5, groups=groups, pictured=focus, roofs=cases),
    )
    (OUT / "predictions.jsonl.gz").write_bytes(
        gzip.compress((WORK / "predictions.jsonl").read_bytes(), mtime=0)
    )
    print(json.dumps(dict(groups=groups, pictured=focus), indent=2), flush=True)


def live_checks():
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import urlencode
    from urllib.request import urlopen

    fixtures = read(previous.OUT / "scene-regressions.json")

    def request(job):
        case, mode = job
        old = fixtures[case + "-trial"]
        scene = old["scene"]
        version = read(Path("data/scenes") / scene / "latest.json")["model_signature"]
        query = urlencode(dict(id=scene, object=old["object"], version=version, valleyChecks=mode))
        with urlopen("http://127.0.0.1:3008/api/scenes/roof-network?" + query, timeout=180) as f:
            d = json.load(f)
        return (case, mode), d

    cases = ("cambridge", "sweetland")
    modes = ("wingvalleys", "wingjunctions")
    with ThreadPoolExecutor(3) as pool:
        drawings = dict(pool.map(request, [(case, mode) for case in cases for mode in modes]))
    result = {}
    for case in cases:
        old = fixtures[case + "-trial"]
        before, after = (drawings[(case, m)]["modelRetrace"] for m in modes)
        d = dict(
            scene=old["scene"], object=old["object"], response=drawings[(case, modes[1])]["status"]
        )
        if case == "cambridge":
            found = [
                q
                for q in after["lines"]
                if q["kind"] == "valley" and key(q["points"]) == key(old["points"])
            ]
            if len(found) != 1 or len(found[0]["points"]) != 2:
                raise ValueError("Straight Cambridge connector changed")
            d.update(
                kind="valley",
                points=found[0]["points"],
                lengthM=old["lengthM"],
                unchangedGeometry=before["lines"] == after["lines"],
            )
        else:
            fixed = all(before[k] == after[k] for k in ("roofAttachments", "lines", "roofFaces"))
            if not fixed:
                raise ValueError("Fieldwork patio or its surrounding geometry changed")
            d.update(attachments=len(after["roofAttachments"]), unchangedGeometry=fixed)
        result[case] = d
    write(OUT / "scene-regressions.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument(
        "stage", choices=("freeze", "report", "both", "live"), default="both", nargs="?"
    )
    stage = args.parse_args().stage
    if stage == "live":
        live_checks()
    if stage in ("freeze", "both"):
        freeze()
    if stage in ("report", "both"):
        report()
