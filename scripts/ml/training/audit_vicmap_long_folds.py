"""Recheck the historic 31 long geometric misses and 17 selector misses on their original frames."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon

from .. import vicmap_junction_folds as junctions
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_junction_folds as old
from .mooroolbark_vicmap_trial import image

OUT = Path("docs/mooroolbark-residential/vicmap-long-folds")
WORK = Path(".run/vicmap-long-folds")
PREVIOUS = corpus.SURVEY.parent / "runs" / "7b991649bf6e30b5"


def prior_file(name):
    path = PREVIOUS / name
    if old.sha(path) != json.loads((PREVIOUS / "manifest.json").read_bytes())["files"][name]:
        raise ValueError("Prior experiment changed: " + name)
    return path


def human_refs(row, source):
    scene = corpus.frame(row["scene"], source["sourceModelSignature"], source["image"]["sha256"])
    return [
        dict(kind=m["kind"], points=corpus.world(m["points"], scene) - row["bounds"][:2])
        for m in source["internalLines"]
    ]


def measures(t, paths, g):
    """Descriptive distances for two finite segments in the same native pixel frame."""
    p = np.asarray(paths, float) * g
    t = np.asarray(t, float) * g
    u = t[1] - t[0]
    L = np.linalg.norm(u)
    u /= max(L, 1e-8)
    v = p[:, 1] - p[:, 0]
    length = np.linalg.norm(v, axis=1)
    v /= np.maximum(length[:, None], 1e-9)
    angle = np.degrees(np.arccos(np.clip(abs(v @ u), 0, 1)))

    def to(target, unit, extent, pts):
        d = pts - target
        proj = np.clip(np.sum(d * unit, axis=-1), 0, extent)
        return np.linalg.norm(d - proj[..., None] * unit, axis=-1)

    own = to(t[0], u, L, p).max(1)
    other = to(p[:, :1], v[:, None], length[:, None], np.broadcast_to(t, p.shape)).max(1)
    gap = np.where(length <= L, own, other)
    along = (p - t[0]) @ u
    share = np.clip(
        np.minimum(L, along.max(1)) - np.maximum(0, along.min(1)), 0, None
    ) / np.maximum(L, length)
    return angle, gap, share


def audit():
    cases = corpus.records(old.parent("corpus.jsonl"))
    cases = [r for r in cases if r["split"] == "test"]
    human = {r["id"]: r for r in corpus.records(old.parent("held-out-human-marks.jsonl"))}
    prev = json.loads(prior_file("selection-audit.json").read_bytes())
    cohort = {(r["id"], r["mark"]): r for r in prev["records"] if r["lengthM"] >= 1.1}
    frozen = {r["id"]: r["paths"] for r in corpus.records(prior_file("held-out-proposals.jsonl"))}
    settings = json.loads(prior_file("policy.json").read_bytes())["fillPolicy"]
    w = dict(np.load(prior_file("fieldwork-weights.npz"), allow_pickle=False))
    output = []
    panels = []
    for row in cases:
        uid = row["id"]
        g = row["g"]
        roof = Polygon(row["rings"][0], row["rings"][1:])
        src = human[uid]
        truth = human_refs(row, src)
        total = np.array(frozen[uid])
        panel = []
        with np.load(
            old.WORK / "observations" / "test" / (uid + ".npz"), allow_pickle=False
        ) as arr:
            prior = json.loads(str(arr["prior"]))
            x = arr["x"][len(prior) :]
            paths = arr["paths"][len(prior) :]
            if len(arr["truth"]):
                raise ValueError("Test input contains folds")
        p = junctions.probabilities(w, x)
        for j, q in enumerate(truth):
            entry = cohort.get((uid, j))
            if not entry:
                continue
            t = q["points"]
            seg = LineString(t)
            k = junctions.KINDS.index(q["kind"])
            group = "long" if entry["reason"].startswith("no remaining") else "selector"
            a, d, s = measures(t, total, g)
            priority = np.maximum.reduce([a / 10, d / 0.5, 0.5 / np.maximum(s, 0.02)])
            i = int(np.argmin(priority))
            reason = entry["reason"]
            record = dict(
                id=uid,
                mark=j,
                kind=q["kind"],
                group=group,
                lengthM=round(seg.length * g, 3),
                insideEave=round(roof.intersection(seg).length / seg.length, 3),
                oldReason=reason,
                nearestAngleDeg=round(float(a[i]), 2),
                nearestDistanceM=round(float(d[i]), 3),
                nearestProjectedShare=round(float(s[i]), 3),
            )
            candidate = total[i]
            blockers = []
            if group == "long":
                if a[i] > 10 and d[i] > 0.5:
                    label = "direction and position"
                elif s[i] < 0.5 and (d[i] > 0.5 or a[i] > 10):
                    label = "span and alignment"
                elif d[i] > 0.5:
                    label = "displaced or wrong endpoint"
                elif a[i] > 10:
                    label = "direction"
                elif s[i] < 0.5:
                    label = "insufficient shared span"
                else:
                    label = "finite overlap or one-to-one assignment"
                record["diagnosis"] = label
            else:
                angle, gap, share = measures(t, paths, g)
                candidates = [
                    i
                    for i in np.where((angle <= 10.00001) & (gap <= 0.50001) & (share > 0.40))[0]
                    if line_match_pairs([(t * g).tolist()], [(paths[i] * g).tolist()])
                ]
                target = np.array(candidates, int)
                correct = [i for i in candidates if p[i, 1:].argmax() == k]
                strong = [i for i in correct if p[i, k + 1] >= settings["add"][k]]
                if not len(target):
                    raise ValueError("Cannot reproduce previous candidate")
                ix = max(strong or correct or candidates, key=lambda i: p[i, k + 1])
                candidate = paths[ix]
                record.update(
                    options=len(candidates),
                    chosenType=junctions.KINDS[int(p[ix, 1:].argmax())],
                    typeScore=round(float(p[ix, k + 1]), 4),
                    requiredScore=settings["add"][k],
                )
                if not correct:
                    label = "ranked as another fold type"
                elif not strong:
                    label = "below the acceptance threshold for its type"
                else:
                    label = (
                        "conflict with an inherited line"
                        if all(
                            any(
                                junctions.conflicts(
                                    paths[i], np.asarray([z["points"][0], z["points"][-1]]), g
                                )
                                for z in prior
                            )
                            for i in strong
                        )
                        else "higher-scoring addition or limit"
                    )
                    for line in prior:
                        b = np.asarray([line["points"][0], line["points"][-1]])
                        if junctions.conflicts(candidate, b, g):
                            hits = [
                                r["kind"]
                                for r in truth
                                if line_match_pairs(
                                    [(r["points"] * g).tolist()], [(b * g).tolist()]
                                )
                            ]
                            state = (
                                "same type marked"
                                if line["kind"] in hits
                                else (
                                    "different type marked"
                                    if hits
                                    else (
                                        "extra on complete roof"
                                        if src["foldsComplete"]
                                        else "unverified on partial roof"
                                    )
                                )
                            )
                            blockers.append(
                                dict(
                                    type=line["kind"],
                                    geometry="near-parallel overlap"
                                    if junctions.support.overlaps(candidate, b, 0.48 / g)
                                    else "interior crossing",
                                    evidence=state,
                                )
                            )
                record["diagnosis"] = label
                record["blockers"] = blockers
                if label != reason:
                    raise ValueError(
                        "Selector audit did not reproduce: " + str((uid, j, label, reason))
                    )
            output.append(record)
            panel.append((j, q, group, candidate))
        panels.append((row, panel))
    if Counter(r["group"] for r in output) != {"long": 31, "selector": 17}:
        raise ValueError("Cohort identities changed")
    OUT.mkdir(parents=True, exist_ok=True)
    corpus.save(OUT / "historical-audit.json", dict(parent=PREVIOUS.name, records=output))
    plot(panels)
    for group in ("long", "selector"):
        print(group, dict(Counter(r["diagnosis"] for r in output if r["group"] == group)))


def plot(panels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    addresses = [
        "24 Cambridge Rd",
        "Tile 80412 · east roof",
        "Unit 4, 29 Cambridge Rd",
        "29 Cambridge Rd",
        "7 Greenville St",
        "Tile 80412 · west roof",
    ]
    for group in ("long", "selector"):
        fig, axes = plt.subplots(
            2, 3, figsize=(13.2, 8.8), layout="constrained", facecolor="#f7f6f0"
        )
        for i, (ax, (row, items)) in enumerate(zip(axes.flat, panels, strict=True)):
            ring = np.asarray(row["rings"][0])
            lo = ring.min(0) - 6
            hi = ring.max(0) + 6
            ax.imshow(image(row))
            ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]))
            ax.set_axis_off()
            ax.set_title(addresses[i], loc="left", fontsize=11)
            for j, q, cohort, c in items:
                if cohort != group:
                    continue
                pts = q["points"]
                ax.plot(*c.T, ls="--", lw=1.2, color="#ffe077")
                line = ax.plot(*pts.T, color="#38efdb", lw=1.2)[0]
                line.set_path_effects(
                    [pe.withStroke(linewidth=2.1, foreground="#052b30"), pe.Normal()]
                )
                ax.annotate(
                    str(j + 1),
                    pts.mean(0),
                    xytext=(1.5, 1.5),
                    textcoords="offset points",
                    fontsize=7,
                    color="white",
                    path_effects=[pe.withStroke(linewidth=2, foreground="#233133")],
                )
        fig.suptitle(
            "31 long marks without an earlier matching candidate"
            if group == "long"
            else "17 matching candidates the earlier model missed",
            fontsize=17,
            fontweight="bold",
        )
        fig.legend(
            handles=[
                Line2D([0], [0], color="#099f98", label="Signed human mark"),
                Line2D(
                    [0],
                    [0],
                    color="#b58b1a",
                    ls="--",
                    label="Nearest previous candidate"
                    if group == "long"
                    else "Previous matching candidate",
                ),
            ],
            loc="outside lower center",
            ncols=2,
            frameon=False,
        )
        fig.savefig(OUT / (group + "-audit.png"), dpi=138)
        plt.close(fig)


if __name__ == "__main__":
    audit()
