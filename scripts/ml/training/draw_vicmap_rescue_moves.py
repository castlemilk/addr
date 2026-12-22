"""Select measured drawing improvements on development roofs and seal the final independent test."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import draw_vicmap_fold_rescue as first
from . import fit_vicmap_rescue_moves as trained
from . import vicmap_rescue_moves as bank
from . import vicmap_rescue_roofs as roofs
from .vicmap_rescue_roofs import OUT, WORK

model = first.model
GENERAL = {
    "none": (2.0, 2.0, 0),
    "strict": (0.42, 0.24, 2),
    "balanced": (0.26, 0.07, 3),
    "broad": (0.17, -0.04, 4),
}
JOINS = {
    "none": (2.0, 2.0, 0.0, 0.0),
    "clear": (0.69, -0.30, 0.0, 0.0),
    "supported": (0.43, -0.47, 0.0, 0.0),
    "short-extension": (0.48, -0.32, 0.45, 0.04),
    "extension": (0.48, -0.32, 0.80, 0.07),
    "long-extension": (0.56, -0.15, 1.25, 0.10),
}
SCREENS = {"none": (0.0, 0.0, 0.0), "short": (0.14, 0.40, 5.5), "weak": (0.13, 0.44, 100.0)}


@lru_cache(maxsize=1)
def signature():
    return (
        first.old.sha(Path(__file__)) + first.old.sha(OUT / "move-training.json") + bank.signature()
    )


def packet(k, r, fresh=False):
    uid = r["id"]
    chip = roofs.source.vectors.chip(k, r)
    dest = WORK / "decisions" / (uid + ".json")
    if not fresh and dest.exists():
        existing = json.loads(dest.read_bytes())
        if existing["signature"] == signature() and existing["chip"] == chip:
            return existing
    if fresh:
        raw = roofs.source.sources.inference_inputs("predict", r)
        previous = roofs.parent_model.predict(uid)
        if raw["chip"] != previous["chip"] or raw["chip"] != chip:
            raise ValueError("Wrong replay frame")
        a = first.fit.pack(k, r, raw=raw, base=previous["lines"])
        core = first.build_packet(a)
        actions, x = bank.proposals(a)
        base = core["base"]
        g = core["g"]
    else:
        actions, x, base, g = bank.load(k, r)
        core = first.packet(k, r)
        if core["base"] != base:
            raise ValueError("Different control in action scorer and screen")
    support, value = trained.predict(x)
    choices = [
        dict(q, support=round(float(s), 7), value=round(float(v), 7))
        for q, s, v in zip(actions, support, value, strict=True)
    ]
    data = dict(
        id=uid,
        chip=chip,
        signature=signature(),
        g=g,
        base=base,
        choices=choices,
        prunable=core["prunable"],
        routes=core["routes"],
    )
    if not fresh:
        roofs.corpus.save(dest, data)
    return data


def draw(doc, options):
    gen, merge, screen = options
    cutoff, threshold, limit = GENERAL[gen]
    visible, min_value, min_extension, min_share = JOINS[merge]
    route, weak, max_len = SCREENS[screen]
    base = doc["base"]
    g = doc["g"]
    selected = []
    for q in doc["choices"]:
        b = q["after"]
        if q["action"] == "merge":
            if b["score"] < visible or q["value"] < min_value:
                continue
            if min_extension:
                new = model.path(b) * g
                length, axis = model.axes(new[None])
                stations = (
                    np.array([model.path(base[i]) for i in q["replaces"]]) * g - new[0]
                ) @ axis[0]
                extension = max(0.0, stations.min()) + max(0.0, length[0] - stations.max())
                if extension < max(min_extension, min_share * length[0]):
                    continue
            priority = (1, q["value"] + 0.35 * q["support"] + 0.26 * b["score"])
        else:
            if q["support"] < cutoff or q["value"] < threshold:
                continue
            priority = (0, q["value"] + 0.4 * q["support"])
        selected.append((priority, q))
    live = {i: q for i, q in enumerate(base)}
    touched = set()
    dirty = set()
    edits = []
    used = 0
    joins = 0
    for _, q in sorted(selected, key=lambda v: v[0], reverse=True):
        ids = q["replaces"]
        if any(j not in live or j in touched for j in ids):
            continue
        joining = q["action"] == "merge"
        if joining and joins >= 2 or not joining and used >= limit:
            continue
        v = model.path(q["after"])
        others = [model.path(b) for j, b in live.items() if j not in ids]
        if any(model.graph.conflicts(v, p, g) or model.same_axis(v, p, g) for p in others):
            continue
        if any(not model.keeps_junctions(model.path(live[j]), v, others, g) for j in ids):
            continue
        j = q["slot"] if ids else max([len(base) - 1, *live]) + 1
        edits.append(
            dict(
                action=q["action"],
                replaces=ids,
                slot=j,
                before=[live[i] for i in ids],
                after=q["after"],
                predictedGain=q["value"],
                support=q["support"],
            )
        )
        for i in ids:
            del live[i]
        live[j] = q["after"]
        touched.update([*ids, j])
        dirty.add(j)
        used += int(not joining)
        joins += int(joining)
    for q in doc["prunable"]:
        j = q["slot"]
        k = q["kind"]
        if (
            j in touched
            or q["attached"]
            or q["score"] >= weak
            or min(doc["routes"]["roof"], doc["routes"][k]) >= route
        ):
            continue
        old = model.path(base[j]) * g
        if np.linalg.norm(old[1] - old[0]) > max_len:
            continue
        new = np.asarray([model.path(live[t]) for t in dirty]).reshape(-1, 2, 2) * g
        if len(new) and (
            model.segment_dist(old, new).min() < 0.35
            or model.segment_dist(new.reshape(-1, 2), old[None]).min() < 0.35
        ):
            continue
        edits.append(dict(action="remove", slot=j, replaces=[j], before=[live.pop(j)], after=None))
    return [live[i] for i in sorted(live)], edits


OPTIONS = {"/".join((a, b, c)): (a, b, c) for a in GENERAL for b in JOINS for c in SCREENS}
CONTROL = "none/none/none"


def dev(job):
    cv2.setNumThreads(1)
    k, r = job
    if k not in (
        "tune",
        "ch-train",
        "ch-extra",
        "ch-compound-dev",
        "ch-gate-dev",
        "ch-attachment-dev",
    ):
        raise ValueError("Only development labels are allowed")
    doc = packet(k, r)
    marks = first.fit.field.labels(k, r)
    complete = k.startswith("ch-")
    cache = {}
    scores = {}
    for n, opt in OPTIONS.items():
        lines, ed = draw(doc, opt)
        sig = json.dumps(lines, sort_keys=True)
        if sig not in cache:
            cache[sig] = first.score(marks, complete, lines, doc["g"])[1]
        scores[n] = dict(
            cache[sig], changes=len(ed), merges=sum(e["action"] == "merge" for e in ed)
        )
    return ("survey" if complete else "native"), scores


def calibrate():
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(dev, roofs.roster()["dev"], chunksize=2))
    totals = {
        d: {n: first.accumulated(s[n] for k, s in rows if k == d) for n in OPTIONS}
        for d in ("native", "survey")
    }

    def benefit(q, p):
        return (
            (p["missed"] - q["missed"]) * 2.2
            + 0.20 * (q["coveredM"] - p["coveredM"])
            + 0.35 * (q["full"] - p["full"])
            + 0.18 * (p["confirmedFalse"] - q["confirmedFalse"])
        ) / max(1, p["marked"])

    def rank(n):
        local, survey = (totals[k][n] for k in ("native", "survey"))
        l0, s0 = (totals[k][CONTROL] for k in ("native", "survey"))
        # First seek more real coverage with a fixed false-line budget on complete references.
        safe = (
            survey["missed"] <= s0["missed"]
            and survey["confirmedFalse"] <= s0["confirmedFalse"]
            and survey["coveredM"] >= s0["coveredM"] - 0.03
            and local["missed"] <= l0["missed"]
            and local["confirmedFalse"] <= l0["confirmedFalse"]
            and local["coveredM"] >= l0["coveredM"] - 0.03
        )
        return safe, 0.82 * benefit(survey, s0) + 0.18 * benefit(local, l0)

    selected = max(OPTIONS, key=rank)
    roofs.corpus.save(
        OUT / "move-policy.json",
        dict(
            selected=selected,
            options=OPTIONS,
            totals=totals,
            ranks={n: list(rank(n)) for n in OPTIONS},
            signature=signature(),
        ),
    )
    print(
        "Selected drawing policy",
        selected,
        {
            k: [
                v[selected][n] - v[CONTROL][n]
                for n in ("missed", "confirmedFalse", "coveredM", "full")
            ]
            for k, v in totals.items()
        },
        flush=True,
    )


@lru_cache(maxsize=1)
def card():
    doc = json.loads((OUT / "move-policy.json").read_bytes())
    if doc["signature"] != signature():
        raise ValueError("Stale decision model")
    return doc


def predict(uid):
    row = next(r for r in roofs.corpus.records(first.old.parent("corpus.jsonl")) if r["id"] == uid)
    doc = packet("predict", row, True)
    cfg = card()
    lines, ed = draw(doc, cfg["options"][cfg["selected"]])
    return dict(id=uid, chip=doc["chip"], g=doc["g"], lines=lines, edits=ed)


def blind(job):
    cv2.setNumThreads(1)
    k, r = job
    r = roofs.sources.survey_row(r)
    doc = packet(k, r)
    cfg = card()
    ls, ed = draw(doc, cfg["options"][cfg["selected"]])
    return dict(
        id=r["id"],
        chip=doc["chip"],
        base=doc["base"],
        lines=ls,
        edits=ed,
        ranked=[m["after"] for m in doc["choices"]] if k == "human" else [],
    )


def bindings():
    return {
        n: first.old.sha(OUT / n)
        for n in (
            "seal.json",
            "additional-fit.json",
            "move-weights.npz",
            "move-training.json",
            "move-policy.json",
            "move-drawings.jsonl",
        )
    }


def freeze():
    if first.bound() != json.loads((OUT / "seal.json").read_bytes()):
        raise ValueError("First pass is not frozen")
    groups = roofs.enroll()
    jobs = groups["historic"] + groups["fresh"]
    earlier = {r["id"]: r for r in roofs.corpus.records(OUT / "drawings.jsonl")}
    allrows = []
    with ProcessPoolExecutor(7) as pool:
        for r in pool.map(blind, jobs, chunksize=2):
            z = earlier[r["id"]]
            if r["chip"] != z["chip"] or r["base"] != z["previous"]:
                raise ValueError("Different frozen control")
            allrows.append(dict(z, revised=r["lines"], edits=r["edits"], ranked=r["ranked"]))
    roofs.corpus.jsonl(OUT / "move-drawings.jsonl", allrows)
    roofs.corpus.save(OUT / "move-seal.json", bindings())
    print("Sealed final predictions", len(allrows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["calibrate", "freeze", "predict"])
    p.add_argument("id", nargs="?")
    a = p.parse_args()
    if a.mode == "predict":
        print(json.dumps(predict(a.id), allow_nan=False))
    else:
        {"calibrate": calibrate, "freeze": freeze}[a.mode]()
