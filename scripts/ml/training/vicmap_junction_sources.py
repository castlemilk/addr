"""Freeze roof identities, source chips and both control drawings for the termination experiment."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import vicmap_fold_vectors as vectors
from .. import vicmap_long_folds as previous_model
from . import evaluate_vicmap_long_folds as evaluation
from . import mooroolbark_vicmap_corpus as corpus
from . import predict_vicmap_long_folds as previous
from . import rank_vicmap_fold_vectors as first
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prior
from .fieldwork_native_fold_check import OUT as FIELD
from .fit_mooroolbark_vicmap import seed

OUT = Path("docs/mooroolbark-residential/vicmap-junction-ends")
WORK = Path(".run/vicmap-junction-ends")
PARENT = corpus.SURVEY.parent / "runs" / "dbc37fc47f4da7a6"
EARLIER = PARENT.parent / "806a9a70141929b5"


def bound(folder, name):
    p = folder / name
    if old.sha(p) != json.loads((folder / "manifest.json").read_bytes())["files"][name]:
        raise ValueError(f"Changed frozen evidence {p}")
    return p


def survey_row(r):
    return {k: v for k, v in r.items() if k not in ("internalLines", "faces", "apexes")}


def viable(r):
    p = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    return p.is_valid and p.area * r["metresPerPixel"] ** 2 >= 12


def groups():
    prev = train.prepared()
    local = [(k, r) for name in ("field", "rank") for k, r in prev[name] if not k.startswith("ch-")]
    cells = {
        r["spatialGroup"]
        for name in ("field", "rank")
        for k, r in prev[name]
        if k.startswith("ch-")
    }
    raw = [
        r
        for r in corpus.records(corpus.SURVEY / "train.jsonl")
        if r["spatialGroup"] in cells and viable(r)
    ]
    fit = local + [
        ("ch-fit", r) for r in sorted(raw, key=lambda r: seed("terminal-fit/" + r["id"]))
    ]
    tune = prev["tune"]
    check = prev["check"]
    banned = {r["spatialGroup"] for k, r in fit + tune + check if k.startswith("ch-")}
    selected = [
        r
        for r in corpus.records(corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey" and r["spatialGroup"] not in banned and viable(r)
    ]
    sorted_cells = sorted(
        {r["spatialGroup"] for r in selected}, key=lambda v: seed("terminal-fresh/" + v)
    )[:8]
    fresh = []
    for cell in sorted_cells:
        part = sorted(
            (r for r in selected if r["spatialGroup"] == cell),
            key=lambda r: seed("new-junction/" + r["id"]),
        )
        fresh.extend(("ch-fresh", survey_row(r)) for r in part[:8])
    check = [(k, survey_row(r) if k.startswith("ch-") else r) for k, r in check] + fresh
    sets = [fit, tune, check]
    for i, left in enumerate(sets):
        for right in sets[i + 1 :]:
            if {r["id"] for _, r in left} & {r["id"] for _, r in right} or (
                {r["spatialGroup"] for k, r in left if k.startswith("ch-")}
                & {r["spatialGroup"] for k, r in right if k.startswith("ch-")}
            ):
                raise ValueError("Overlapping roofs or survey cells")
            if any(
                evaluation.overlaps(a, b)
                for ka, a in left
                if not ka.startswith("ch-")
                for kb, b in right
                if not kb.startswith("ch-")
            ):
                raise ValueError("Overlapping local photos or tiles")
    return dict(fit=fit, tune=tune, check=check)


def enroll():
    stage = groups()
    roster = {
        k: [
            dict(
                id=r["id"],
                role=t,
                chip=first.chip(t, r),
                region=r.get("spatialGroup", r.get("cell")),
                frame=r.get("frame"),
            )
            for t, r in rows
        ]
        for k, rows in stage.items()
    }
    path = OUT / "enrollment.json"
    if path.exists() and json.loads(path.read_bytes()) != roster:
        raise ValueError("Different roof enrollment")
    corpus.save(path, roster)
    return stage


def earlier(k, r):
    if not k.startswith("ch-"):
        return previous.predict(r)["lines"]
    # The optical control needs no marks. ch-check selects the archived, label-free inference path.
    case = prior.observation("ch-check", survey_row(r))
    if len(case["truth"]) or len(case["paths"]) != case["count"]:
        raise ValueError("Supervised coordinates in earlier model")
    probs, extent = evaluation.predicted(case, "vicmap")
    config = json.loads((previous.OUT / "policy.json").read_bytes())
    return previous_model.decode(
        json.loads(case["prior"]),
        case["paths"],
        probs,
        extent,
        case["g"],
        config["policy"],
        case["route"],
    )


def inference_inputs(k, r):
    r = survey_row(r)
    photo, roof, g = train.photo_roof(k, r)
    swiss = first.base(k, r, photo, roof)["lines"]
    fn = first.materialize(("junction-predict", k, r))
    with np.load(fn, allow_pickle=False) as a:
        if len(a["truth"]) or a["count"] != len(a["paths"]):
            raise ValueError("Annotation in optical model inputs")
        prob, extent = first.scores(a["x"], FIELD / "vector-weights.npz")
        choices = {}
        for level in ("strict", "span", "long"):
            for line in vectors.decode(a["paths"], prob, extent, g, first.POLICIES[level]):
                key = (line["kind"], tuple(np.array(line["points"]).ravel()))
                choices.setdefault(key, dict(line, level=level))
    return dict(
        id=r["id"],
        g=g,
        chip=first.chip(k, r),
        role=k,
        swiss=swiss,
        vicmap=earlier(k, r),
        proposals=list(choices.values()),
    )


def sources(job):
    k, r = job
    entry = inference_inputs(k, r)
    corpus.save(WORK / "inputs" / (r["id"] + ".json"), entry)
    return r["id"]


def materialize():
    stage = enroll()
    rows = (
        stage["tune"]
        + stage["check"]
        + [(k, r) for k, r in stage["fit"] if not k.startswith("ch-")]
    )
    jobs = [(k, survey_row(r)) for k, r in rows]
    first.make_maps(jobs)
    with ProcessPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(sources, jobs, chunksize=1), 1):
            if i % 40 == 0:
                print("Native inputs", i, "/", len(rows), flush=True)
    # Replaying both controls and the standalone detector on existing evaluation roofs must be exact.
    prev = {
        (r["id"], r["arm"]): r
        for r in corpus.records(bound(EARLIER, "sealed-drawings.jsonl"))
        if r["arm"] == "vicmap"
    }
    parent = {
        (r["id"], r["arm"]): r
        for r in corpus.records(bound(PARENT, "drawings.jsonl"))
        if r["arm"] in ("swiss", "field")
    }
    for _role, r in stage["check"]:
        uid = r["id"]
        d = load(uid)
        for key, known in (
            ("vicmap", prev.get((uid, "vicmap"))),
            ("swiss", parent.get((uid, "swiss"))),
        ):
            if known and (known["chip"] != d["chip"] or known["lines"] != d[key]):
                raise ValueError(f"Changed {key} control on {uid}")
        native = [
            {x: y for x, y in line.items() if x != "level"}
            for line in d["proposals"]
            if line["level"] == "strict"
        ]
        if (uid, "field") in parent and native != parent[uid, "field"]["lines"]:
            raise ValueError("Wrong standalone optical detector")
    print("Verified both controls and frozen optical detections", len(stage["check"]), flush=True)


def load(uid):
    return json.loads((WORK / "inputs" / (uid + ".json")).read_bytes())


if __name__ == "__main__":
    materialize()
