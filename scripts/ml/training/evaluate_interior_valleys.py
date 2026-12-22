"""Replay registered roof graphs. Freeze proposals before evaluating against marks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import first_valley_junctions as first
from .. import roof_interior_valleys as model
from .. import roof_return_boundary as box
from .. import roof_valley_forks as pairs
from . import evaluate_valley_forks as parent
from . import evaluate_valley_selection as base
from . import first_valley_sources as data
from . import score_wider_valleys as judge
from .terrace_rim_learning import reference_pairs
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import compact, digest, read, write
from .valley_outlet_sources import OUT, WORK, rosters

FROZEN = WORK / "drawings"
BANK = WORK / "bank"


def evidence(r, grp):
    g = r["metresPerPixel"]
    uid = r["id"]
    path = Path(r["image"]["path"])
    if digest(path) != r["image"]["sha256"]:
        raise ValueError("Source changed")
    roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    prior = read(data.WORK / "graphs" / grp / (uid + ".json"))
    if not prior.get("graph") and grp == "calibration":
        return None
    graph = prior["graph"]
    if prior["photo"] != r["image"]["sha256"]:
        raise ValueError("Wrong image for drawing")
    with Image.open(path) as image:
        im = image.convert("RGB")
    if grp != "calibration":
        bank = None
        if grp == "test" and first.eligible(graph, roof, g):
            with (
                np.load(data.WORK / "bank/test" / (uid + ".npz")) as a,
                np.load(data.WORK / "midspan/test" / (uid + ".npz")) as b,
            ):
                bank = {**dict(a), **dict(b)}
        graph = pairs.previous.drawing(graph, im, roof, g, bank)
        graph = pairs.drawing(graph, im, roof, g)
        frozen = read(parent.FROZEN / (uid + ".json"))
        if compact(graph) != frozen["after"] or frozen["sha"] != prior["photo"]:
            raise ValueError("Paired model replay changed " + uid)
    before = graph
    graph = box.refine(graph, im, first.active(roof, graph), g)
    shape = first.active(roof, graph)
    p, x, n = model.candidates(graph, im, shape, g)
    return (
        dict(
            graph=graph,
            g=g,
            shape=dict(
                ring=list(shape.exterior.coords), holes=[list(h.coords) for h in shape.interiors]
            ),
            sha=prior["photo"],
            revised=graph is not before,
            region=r.get("region"),
            partition=grp,
        ),
        p,
        x,
        n,
    )


def mine(job):
    r, grp = job
    uid = r["id"]
    result = evidence(r, grp)
    if result is None:
        return None
    d, p, x, n = result
    name = BANK / grp / uid
    write(name.with_suffix(".json"), d)
    labels = {}
    if grp == "calibration":
        labels = dict(hit=reference_pairs(p, survey_lines(r, "valley")).any(1))
    np.savez_compressed(name.with_suffix(".npz"), p=p, x=x, n=n, **labels)
    return uid, [digest(name.with_suffix(ext)) for ext in [".json", ".npz"]]


def dependencies():
    return {
        **parent.fingerprint(),
        **{
            Path(f).name: digest(Path(f))
            for f in (
                model.__file__,
                box.__file__,
                Path(model.__file__).with_name("valley_branch_pairs.py"),
            )
        },
    }


def collect():
    todo = []
    for folder in ("calibration", "test", "confirmation"):
        (BANK / folder).mkdir(parents=True, exist_ok=True)
    for row in rosters()["calibration"]:
        if (data.WORK / "graphs/calibration" / (row["id"] + ".json")).exists():
            todo.append((row, "calibration"))
    tasks = [(r, "test") for r, _ in base.evaluation()] + [
        (r, "confirmation") for r in read(data.WORK / "confirmation/roster.json")
    ]
    if digest(parent.FROZEN / "seal.json") != read(parent.OUT / "comparison.json")["seal"]:
        raise ValueError("Baseline has changed")
    originals = read(parent.FROZEN / "seal.json")["drawings"]
    if len(originals) != len(tasks):
        raise ValueError("Changed target count")
    for r, _grp in tasks:
        if digest(parent.FROZEN / (r["id"] + ".json")) != originals[r["id"]]:
            raise ValueError("Changed drawing")
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for k, jobs in [("calibration", todo), ("held", tasks)]:
            seal = {
                uid: sha
                for item in pool.map(mine, jobs, chunksize=5)
                if item
                for uid, sha in [item]
            }
            write(BANK / (k + ".json"), seal)
            print(k, len(seal), flush=True)


def fingerprint():
    return {
        **dependencies(),
        **{
            p.name: digest(p)
            for p in [
                model.MODEL.with_suffix(".json"),
                model.MODEL.with_suffix(".npz"),
                BANK / "held.json",
            ]
        },
    }


def freeze():
    FROZEN.mkdir(parents=True, exist_ok=True)
    card, head = model.registered()
    raw = {
        **head,
        "geometry": head["geometry"] * 0,
        "continuation": head["continuation"] * 0,
        "joint": head["joint"] * 0,
    }
    signed = {}
    if digest(parent.FROZEN / "seal.json") != read(parent.OUT / "comparison.json")["seal"]:
        raise ValueError("Original drawings changed since collection")
    old = read(parent.FROZEN / "seal.json")["drawings"]
    for uid, sig in read(BANK / "held.json").items():
        source = parent.FROZEN / (uid + ".json")
        if old[uid] != digest(source):
            raise ValueError("Parent changed")
        prior = read(source)
        path = BANK / prior["partition"] / uid
        if [digest(path.with_suffix(ext)) for ext in (".json", ".npz")] != sig:
            raise ValueError("Bank changed")
        r = read(path.with_suffix(".json"))
        if r["sha"] != prior["sha"]:
            raise ValueError("Different capture")
        with np.load(path.with_suffix(".npz")) as a:
            bank = a["p"], a["x"], int(a["n"])
        roof = Polygon(r["shape"]["ring"], r["shape"]["holes"])

        args = r["graph"], roof, r["g"], bank, card["policy"]
        trained = compact(model.selection(*args, raw))
        final = model.selection(*args, head)
        after = compact(final)
        before = prior["after"]
        boundary = prior["boundary"]
        info = final.get("interiorValleys", {})
        changes = list(info.get("added", []))
        if r["revised"]:
            boundary = {
                **boundary,
                **final["canopyEave"],
                "newAreaM2": round(roof.area * r["g"] ** 2, 3),
            }
            changes.append(dict(kind="rectangular return", points=boundary["returnFit"]["corners"]))
        demoted = info.get("review", {})
        changes.extend(
            dict(id=q["id"], kind="role to review", points=q["points"])
            for q in before["lines"]
            if q["id"] in demoted
        )
        decision = prior["decision"] if not changes else {}
        if info.get("check"):
            decision = {**decision, "review": [*decision.get("review", []), *info["check"]]}
        payload = dict(
            id=uid,
            sha=r["sha"],
            region=r["region"],
            g=r["g"],
            before=before,
            after=after,
            trained=trained,
            decision=decision,
            boundary=boundary,
            oldBoundary=prior["boundary"],
            changes=changes,
            review=demoted,
            paths=bank[0][: bank[2]].round(7).tolist(),
        )
        file = FROZEN / (uid + ".json")
        write(file, payload)
        signed[uid] = digest(file)
    if set(signed) != set(old):
        raise ValueError("Incomplete prediction set")
    write(FROZEN / "seal.json", dict(code=fingerprint(), drawings=signed))
    print("Sealed", len(signed), "predictions", flush=True)


def score():
    counts = defaultdict(Counter)
    ablations = defaultdict(Counter)
    shifts = read(parent.ALIGNMENT)["roofs"]

    def diagnostic(case, pred, answers, complete, groups):
        uid = case["id"]
        for key in ("aligned", "outletReview", "extendedScore", "candidateAudit", "replaced"):
            case.pop(key, None)
        info = counts[case["group"]]
        before, after = [case[k]["score"] for k in ("before", "after")]
        misses = set(range(len(answers["valley"]))) - set(before["matchIndices"])
        previous = read(parent.FROZEN / (uid + ".json"))["diagnostics"]
        known = set()
        for k in ("photographed", "corners"):
            if previous.get(k):
                match = reference_pairs(pairs.arms(np.asarray(previous[k])), answers["valley"])
                known.update(np.flatnonzero(match.any(0)).tolist())
        absent = misses - known
        new = set(np.flatnonzero(reference_pairs(pred["paths"], answers["valley"]).any(0)).tolist())
        recovered = set(after["matchIndices"]) & misses
        lost = set(before["matchIndices"]) - set(after["matchIndices"])
        info.update(
            noPair=len(absent),
            proposed=len(absent & new),
            recovered=len(absent & recovered),
            otherRecovered=len(known & recovered),
            lost=len(lost),
            movedToReview=len(pred["review"]),
            autoAdded=sum(v["kind"] == "photographed valley" for v in pred["changes"]),
        )
        case.update(
            oldBoundary=pred["oldBoundary"],
            roleReviews=pred["review"],
            newCandidates=sorted(absent & new),
            noPair=sorted(absent),
            recovered=sorted(recovered),
            lost=sorted(lost),
        )

        def metrics(arm, ref):
            lines = judge.metric_lines(
                [v for v in pred[arm]["lines"] if v["kind"] == "valley"], pred["g"]
            )
            return judge.score(ref, lines, complete)

        ablations[case["group"]].update(
            {k: v for k, v in metrics("trained", answers).items() if k != "matchIndices"}
        )
        if case["group"] != "signed-fold-test":
            return
        record = shifts.get(uid, {})
        t = dict(case)
        if record.get("twoChecksAgree"):
            offset = np.asarray(record["featureOffsetMetres"])
            ref = {
                k: (np.asarray(v).reshape(-1, 2, 2) + offset).tolist() for k, v in answers.items()
            }
            aligned = dict(
                reference=(np.asarray(ref["valley"]) / pred["g"]).tolist(),
                offset=offset.tolist(),
                metres=record["offsetM"],
            )
            for arm in ("before", "after"):
                t[arm] = aligned[arm] = dict(score=metrics(arm, ref))
            case["aligned"] = aligned
            groups[uid + "-aligned"].append(t)
        groups["local-registration-check"].append(t)

    base.score(
        folder=FROZEN,
        output=OUT,
        baseline=parent.OUT,
        mode="valleyoutlets",
        verify=fingerprint,
        supplement=diagnostic,
    )
    result = read(OUT / "comparison.json")
    result.update(
        recovery=counts,
        trainedWithoutManualWeights=ablations,
        registrationSha256=digest(parent.ALIGNMENT),
    )
    write(OUT / "comparison.json", result)
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("collect", "draw", "score", "both"), default="collect", nargs="?"
    )
    stage = parser.parse_args().stage
    if stage == "collect":
        collect()
    if stage in ("draw", "both"):
        freeze()
    if stage in ("score", "both"):
        score()
