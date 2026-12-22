"""Freeze the new decisions on the identical aerials before reading marks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_valley_choices as model
from . import evaluate_interior_valleys as prior
from . import evaluate_valley_selection as common
from . import score_wider_valleys as judge
from .train_valley_choices import OUT, WORK
from .validate_valley_geographies import compact, digest, read, write

FROZEN = WORK / "drawings"
RECORDS = WORK / "records"


def load(path):
    r = read(path.with_suffix(".json"))
    with np.load(path.with_suffix(".npz")) as a:
        bank = a["p"], a["x"], int(a["n"])
    return r, Polygon(r["shape"]["ring"], r["shape"]["holes"]), bank


def predictions(row):
    part, uid, sig = row
    name = prior.BANK / part / uid
    if [digest(name.with_suffix(ext)) for ext in (".json", ".npz")] != sig:
        raise ValueError("Source evidence changed " + uid)
    r, shape, bank = load(name)
    base = model.base
    card, head = base.registered()
    graph = base.selection(r["graph"], shape, r["g"], bank, card["policy"], head)
    if part != "calibration" and compact(graph) != read(prior.FROZEN / (uid + ".json"))["after"]:
        raise ValueError("Baseline replay changed " + uid)
    with np.load(WORK / "head.npz") as weights:
        s = model.scores(bank, dict(weights))
    dest = RECORDS / part / uid
    write(dest.with_suffix(".json"), graph)
    np.save(dest.with_suffix(".npy"), s)
    return uid, [digest(dest.with_suffix(ext)) for ext in (".json", ".npy")]


def verify_parent():
    if digest(prior.FROZEN / "seal.json") != read(prior.OUT / "comparison.json")["seal"]:
        raise ValueError("Original seal changed")
    sealed = read(prior.FROZEN / "seal.json")
    if sealed["code"] != prior.fingerprint():
        raise ValueError("Original model changed")
    for uid, sig in sealed["drawings"].items():
        if digest(prior.FROZEN / (uid + ".json")) != sig:
            raise ValueError("Archive changed " + uid)
    return sealed["drawings"]


def prepare():
    original = verify_parent()
    if digest(WORK / "head.npz") != read(OUT / "training.json")["sha256"]:
        raise ValueError("Weights changed")
    jobs = []
    for part in ["test", "calibration", "confirmation"]:
        (RECORDS / part).mkdir(parents=True, exist_ok=True)
    for name in ["calibration", "held"]:
        panel = read(prior.BANK / (name + ".json"))
        if name == "held" and set(panel) != set(original):
            raise ValueError("Panel changed")
        for uid, sig in panel.items():
            part = (
                name
                if name == "calibration"
                else (
                    "test" if (prior.BANK / "test" / (uid + ".json")).exists() else "confirmation"
                )
            )
            jobs.append((part, uid, sig))
    with ProcessPoolExecutor(5, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        seal = dict(pool.map(predictions, jobs, chunksize=6))
    if len(seal) != len(jobs):
        raise ValueError("Duplicate frame")
    write(RECORDS / "seal.json", dict(records=seal, weights=digest(WORK / "head.npz")))
    print(len(seal), "roofs prepared", flush=True)


POLICY = {
    "context": 0.56,
    "visible": 0.11,
    "return": 0.13,
    "junction": 0.14,
    "contrast": 18,
    "corroboration": 0.16,
    "refit": 0.68,
    "review": 0.1,
    "weak": 0.075,
    "minimum": 0.49,
    "minSpan": 3.9,
    "rimContrast": -0.065,
}


def calibration():
    """Check the final drawing, including reclassifications, on separate development roofs."""
    import gzip
    import json
    from shutil import copyfile

    from .terrace_rim_learning import reference_pairs
    from .valley_outlet_sources import OUT as data

    ends = read(OUT / "endpoints.json")
    if ends["trainSha"] != digest(prior.WORK / "train.npz") or ends["calibrationSha"] != digest(
        prior.WORK / "calibration.npz"
    ):
        raise ValueError("Different endpoint training bank")
    policy = {**POLICY, "endWeights": ends["weights"]}
    annotations = data / "calibration-annotations.jsonl.gz"
    train = read(OUT / "training.json")
    if digest(annotations) != train["development"]["calibration"]["sha256"]:
        raise ValueError("Calibration marks changed")
    with gzip.open(annotations, "rt") as f:
        lookup = {
            v["id"]: np.asarray([q["points"] for q in v["valleys"]]) * v["g"]
            for v in map(json.loads, f)
        }
    audit = Counter()
    bank = read(RECORDS / "seal.json")
    if bank["weights"] != train["sha256"] or digest(WORK / "head.npz") != train["sha256"]:
        raise ValueError("Training weights changed")
    for uid, reference in read(prior.BANK / "calibration.json").items():
        raw = prior.BANK / "calibration" / uid
        if [digest(raw.with_suffix(ext)) for ext in (".json", ".npz")] != reference:
            raise ValueError("Changed calibration evidence")
        r, shape, paths = load(raw)
        path = RECORDS / "calibration" / uid
        if [digest(path.with_suffix(ext)) for ext in (".json", ".npy")] != bank["records"][uid]:
            raise ValueError("Calibration records changed")
        g = r["g"]
        graph = read(path.with_suffix(".json"))
        trial = model.apply(
            graph,
            shape,
            g,
            paths,
            np.load(path.with_suffix(".npy")),
            model.base.previous(r["graph"]),
            policy,
        )
        audit.update(roofs=1, eligible=int(bool(len(paths[0]))))
        if trial is graph:
            continue
        truth = lookup[uid]
        a, b = [judge.metric_lines(model.base.previous(z), g) for z in [graph, trial]]
        seen = reference_pairs(a, truth).any(0)
        now = reference_pairs(b, truth).any(0)
        audit.update(
            recovered=int((now & ~seen).sum()),
            lost=int((seen & ~now).sum()),
            moved=len(trial["valleyChoices"]["review"]),
            selected=len(trial["valleyChoices"]["added"]),
            extraChange=len(b) - len(a) - int(now.sum() - seen.sum()),
        )
    path = model.MODEL.with_suffix(".npz")
    if path.exists() and digest(path) != train["sha256"]:
        raise ValueError("Choose a new version for a different head")
    copyfile(WORK / "head.npz", path)
    write(
        model.MODEL.with_suffix(".json"),
        dict(
            version=model.VERSION,
            sha256=train["sha256"],
            features=train["features"],
            training=train["development"],
            policy=policy,
            calibration=audit,
            parent=model.base.VERSION,
        ),
    )
    print(audit, flush=True)


def fingerprint():
    from .. import roof_eave_intersection

    return {
        **prior.fingerprint(),
        **{
            p.name: digest(p)
            for p in [
                Path(model.__file__),
                Path(roof_eave_intersection.__file__),
                model.MODEL.with_suffix(".npz"),
                model.MODEL.with_suffix(".json"),
            ]
        },
        "choices-records": digest(RECORDS / "seal.json"),
    }


def freeze():
    from .. import roof_eave_intersection as corner

    FROZEN.mkdir(parents=True, exist_ok=True)
    records = read(RECORDS / "seal.json")
    card, head = model.registered()
    if records["weights"] != card["sha256"]:
        raise ValueError("Different model")
    files = {}
    for r, _ in common.evaluation():
        files[r["id"]] = ("test", r["image"])
    for r in read(prior.data.WORK / "confirmation/roster.json"):
        files[r["id"]] = ("confirmation", r["image"])
    hold = read(prior.BANK / "held.json")
    if set(verify_parent()) != set(files) or set(files) != set(hold):
        raise ValueError("Incomplete comparison")
    signed = {}
    for uid, (part, image) in files.items():
        old = read(prior.FROZEN / (uid + ".json"))
        source = prior.BANK / part / uid
        path = RECORDS / part / uid
        if [digest(path.with_suffix(ext)) for ext in (".json", ".npy")] != records["records"][
            uid
        ] or [digest(source.with_suffix(ext)) for ext in (".json", ".npz")] != hold[uid]:
            raise ValueError("Evidence changed " + uid)
        raw, shape, bank = load(source)
        graph = read(path.with_suffix(".json"))
        if (
            compact(graph) != old["after"]
            or old["sha"] != raw["sha"]
            or old["sha"] != image["sha256"]
        ):
            raise ValueError("Baseline changed " + uid)
        g = raw["g"]
        final = model.apply(
            graph,
            shape,
            g,
            bank,
            np.load(path.with_suffix(".npy")),
            model.base.previous(raw["graph"]),
            card["policy"],
        )
        info = final.get("valleyChoices", {})
        review = info.get("review", {})
        changes = list(info.get("added", []))
        changes.extend(
            dict(id=q["id"], kind="role to review", points=q["points"])
            for q in graph["lines"]
            if q["id"] in review
        )
        boundary = old["boundary"]
        if corner.eligible(final):
            if digest(Path(image["path"])) != old["sha"]:
                raise ValueError("Different eave image")
            with Image.open(image["path"]) as im:
                final = corner.refine(final, im.convert("RGB"), shape, g)
            eave = final["canopyEave"]
            if eave.get("cornerFit"):
                fit = eave["cornerFit"]
                boundary = {
                    **(boundary or {}),
                    **eave,
                    "newAreaM2": round(Polygon(eave["ring"], shape.interiors).area * g * g, 3),
                }
                changes.append(dict(kind="inferred corner", id=fit["hip"], points=[fit["point"]]))
        decision = {} if info.get("added") else old["decision"]
        payload = dict(
            id=uid,
            sha=old["sha"],
            region=old["region"],
            g=g,
            before=old["after"],
            after=compact(final),
            changes=changes,
            oldBoundary=old["boundary"],
            boundary=boundary,
            decision=decision,
            review=review,
        )
        file = FROZEN / (uid + ".json")
        write(file, payload)
        signed[uid] = digest(file)
    write(FROZEN / "seal.json", dict(code=fingerprint(), drawings=signed))
    print("Sealed", len(signed), "drawings", flush=True)


def score():
    counts = defaultdict(Counter)
    shifts = read(prior.parent.ALIGNMENT)["roofs"]
    skipped = []

    def diagnostic(case, pred, answers, complete, groups):
        uid = case["id"]
        before, after = [set(case[k]["score"]["matchIndices"]) for k in ("before", "after")]
        target = set(case.get("newCandidates", ())) - set(case.get("recovered", ()))
        missed = target - before
        gained = after - before
        info = counts[case["group"]]
        info.update(
            targeted=len(missed),
            found=len(missed & gained),
            other=len(gained - missed),
            lost=len(before - after),
            rolesToCheck=len(pred["review"]),
            picked=sum(q["kind"] == "photographed valley" for q in pred["changes"]),
        )
        case.pop("aligned", None)
        case.update(
            oldBoundary=pred["oldBoundary"],
            roleReviews=pred["review"],
            newCandidates=sorted(missed),
            noPair=[],
            recovered=sorted(gained),
            lost=sorted(before - after),
        )
        if case["group"] == "survey":
            for j in sorted(missed):
                skipped.append(
                    dict(
                        id=uid,
                        region=case["region"],
                        index=j,
                        recovered=j in gained,
                        lengthM=round(
                            float(np.linalg.norm(np.diff(answers["valley"][j], axis=0))), 4
                        ),
                    )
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
                lines = judge.metric_lines(
                    [v for v in pred[arm]["lines"] if v["kind"] == "valley"], pred["g"]
                )
                t[arm] = aligned[arm] = dict(score=judge.score(ref, lines, complete))
            case["aligned"] = aligned
            groups[uid + "-aligned"].append(t)
        groups["local-registration-check"].append(t)

    common.score(
        folder=FROZEN,
        output=OUT,
        baseline=prior.OUT,
        mode="valleychoices",
        verify=fingerprint,
        supplement=diagnostic,
    )
    if len(skipped) != 38:
        raise ValueError("Different set of previously skipped candidates")
    report = read(OUT / "comparison.json")
    report.update(
        recovery=counts,
        previouslySkipped=skipped,
        registrationSha256=digest(prior.parent.ALIGNMENT),
    )
    write(OUT / "comparison.json", report)
    print(counts, flush=True)


def replay_one(job):
    part, uid, source = job
    photo = Path(source["path"])
    archived = read(FROZEN / (uid + ".json"))
    if digest(photo) != archived["sha"]:
        raise ValueError("Different image for " + uid)
    r, shape, _ = load(prior.BANK / part / uid)
    with Image.open(photo) as im:
        result = model.drawing(r["graph"], im.convert("RGB"), shape, r["g"])
    if compact(result) != archived["after"]:
        raise ValueError("Fresh inference disagrees with frozen drawing " + uid)
    return True


def replay():
    """Recompute every proposal from the unmarked photos without cached candidate scores."""
    sealed = read(FROZEN / "seal.json")
    if fingerprint() != sealed["code"]:
        raise ValueError("Changed inference")
    jobs = [("test", r["id"], r["image"]) for r, _ in common.evaluation()]
    jobs.extend(
        ("confirmation", r["id"], r["image"])
        for r in read(prior.data.WORK / "confirmation/roster.json")
    )
    for _, uid, _ in jobs:
        if sealed["drawings"][uid] != digest(FROZEN / (uid + ".json")):
            raise ValueError("Stale prediction " + uid)
    if len(jobs) != len(sealed["drawings"]):
        raise ValueError("Changed number of held drawings")
    with ProcessPoolExecutor(5, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        count = sum(pool.map(replay_one, jobs, chunksize=4))
    print(count, "automatic drawings verified from photos", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("prepare", "calibrate", "draw", "score", "both", "replay")
    )
    stage = parser.parse_args().stage
    if stage == "replay":
        replay()
    if stage == "prepare":
        prepare()
    if stage == "calibrate":
        calibration()
    if stage in ("draw", "both"):
        freeze()
    if stage in ("score", "both"):
        score()
