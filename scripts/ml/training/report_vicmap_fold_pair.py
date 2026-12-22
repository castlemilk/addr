"""Explain frozen local misses, render two comparison roofs, and archive the measured run."""

import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon

from .. import vicmap_junction_folds as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import mooroolbark_vicmap_corpus as corpus
from .evaluate_vicmap_junction_folds import weights
from .mooroolbark_vicmap_trial import image
from .notched_surface_corpus import encoded
from .train_vicmap_junction_folds import OUT, PARENT, WORK, local_sources, parent, sha


def diagnose():
    seal = json.loads((OUT / "seal.json").read_bytes())
    pool_file = WORK / "held-out-proposals.jsonl"
    if sha(pool_file) != seal["proposals"] or sha(OUT / "drawings.jsonl") != seal["drawings"]:
        raise ValueError("Changed held-out proposals")
    _, test = local_sources()
    ref = {r["id"]: r for r in corpus.records(parent("held-out-human-marks.jsonl"))}
    decision = json.loads((OUT / "policy.json").read_bytes())["fillPolicy"]
    audit = json.loads((OUT / "candidate-audit.json").read_bytes())
    status = {(r["id"], r["mark"]): r for r in audit["records"]}
    findings = []
    visual = {}
    old = {
        r["id"]: r["lines"] for r in corpus.records(parent("drawings.jsonl")) if r["arm"] == "swiss"
    }
    new = {
        r["id"]: r["lines"]
        for r in corpus.records(OUT / "drawings.jsonl")
        if r["arm"] == "fieldwork-fill"
    }
    for row in test:
        uid = row["id"]
        src = ref[uid]
        scene = corpus.frame(row["scene"], src["sourceModelSignature"], src["image"]["sha256"])
        g = row["g"]
        roof = Polygon(row["rings"][0], row["rings"][1:])
        record = []
        with np.load(WORK / "observations" / "test" / (uid + ".npz"), allow_pickle=False) as f:
            prior = json.loads(str(f["prior"]))
            paths = f["paths"][len(prior) :]
            scores = model.probabilities(weights("fieldwork"), f["x"][len(prior) :])
            winners = scores[:, 1:].argmax(1)
        for j, m in enumerate(src["internalLines"]):
            p = corpus.world(m["points"], scene) - row["bounds"][:2]
            entry = status[uid, j]
            k = model.KINDS.index(m["kind"])
            line = LineString(p)
            recorded = dict(kind=m["kind"], points=p)
            if entry["previous"] == "no remaining matching candidate":
                length = line.length * g
                details = dict(
                    id=uid,
                    mark=j,
                    kind=m["kind"],
                    lengthM=round(length, 3),
                    insideEave=round(line.intersection(roof).length / max(line.length, 1e-8), 3),
                )
                reason = entry["state"]
                if reason != "no remaining matching candidate":
                    # Find every individually compatible scored proposal. The main audit already
                    # assigned candidates one-to-one; this diagnostic only explains that subset.
                    u = (p[-1] - p[0]) / max(1e-8, np.linalg.norm(p[-1] - p[0]))
                    delta = paths[:, 1] - paths[:, 0]
                    span = np.linalg.norm(delta, axis=1)
                    roughly = abs(delta @ u) >= 0.98 * span
                    options = [
                        i
                        for i in np.flatnonzero(roughly)
                        if line_match_pairs([(p * g).tolist()], [(paths[i] * g).tolist()])
                    ]
                    same = [i for i in options if winners[i] == k]
                    passed = [i for i in same if scores[i, k + 1] >= decision["add"][k]]
                    best = max(options, key=lambda i: scores[i, k + 1]) if options else None
                    if best is not None:
                        details["bestCorrectTypeScore"] = round(float(scores[best, k + 1]), 4)
                        recorded["candidate"] = paths[best]
                    if entry["state"] == "drawn correctly":
                        reason = "correctly drawn"
                    elif not options:
                        reason = "available only in earlier proposal pool"
                    elif not same:
                        reason = "ranked as another fold type"
                    elif not passed:
                        reason = "below the acceptance threshold for its type"
                    elif all(
                        any(
                            model.conflicts(
                                paths[i], np.asarray([q["points"][0], q["points"][-1]]), g
                            )
                            for q in prior
                        )
                        for i in passed
                    ):
                        reason = "conflict with an inherited line"
                    else:
                        reason = "displaced by a higher-scoring addition or the roof limit"
                details["reason"] = reason
                findings.append(details)
            record.append(recorded)
        visual[uid] = (row, old[uid], new[uid], record)
    corpus.save(
        OUT / "selection-audit.json",
        dict(
            arm="fieldwork-fill",
            counts=dict(Counter(r["reason"] for r in findings)),
            records=findings,
        ),
    )
    return visual


def figure(visual):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as stroke
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = dict(ridge="#ffe06b", hip="#64edde", valley="#ff8df0")
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.7), facecolor="#faf9f4")
    fig.subplots_adjust(left=0.018, right=0.985, top=0.84, bottom=0.10, wspace=0.035, hspace=0.20)
    examples = [
        ("267b0570989eeeb5", "Unit 4, 29 Cambridge Road · complete human drawing"),
        ("4fa078ff5ac6a8d4", "7 Greenville Street · partial human drawing"),
    ]
    for axs, (uid, label) in zip(axes, examples, strict=True):
        row, swiss, after, truth = visual[uid]
        photo = image(row)
        ring = np.asarray(row["rings"][0])
        lo = ring.min(0)
        hi = ring.max(0)
        mid = (lo + hi) / 2
        half = (hi - lo).max() / 2 + 6 / row["g"] * 0.39
        axs[0].text(
            0.00,
            1.025,
            label,
            fontsize=9.5,
            fontweight="bold",
            transform=axs[0].transAxes,
            color="#293c3a",
            clip_on=False,
        )
        for ax, lines in zip(axs, [[], swiss, after, truth], strict=True):
            ax.imshow(photo)
            ax.set_xlim(mid[0] - half, mid[0] + half)
            ax.set_ylim(mid[1] + half, mid[1] - half)
            ax.set_axis_off()
            for line in lines:
                coords = np.asarray(line["points"])
                a = ax.plot(
                    *coords.T, color=colors[line["kind"]], linewidth=1.15, solid_capstyle="round"
                )[0]
                a.set_path_effects(
                    [
                        stroke.withStroke(linewidth=2.1, foreground="#172626", alpha=0.85),
                        stroke.Normal(),
                    ]
                )
    fig.text(
        0.02,
        0.954,
        "What the model draws on two held-out roofs",
        fontsize=19,
        fontweight="bold",
        color="#183532",
    )
    fig.text(
        0.02,
        0.919,
        "Every column uses the same archived Vicmap pixels and roof frame.",
        fontsize=10,
        color="#374c49",
    )
    for ax, t in zip(
        axes[0],
        ["Original aerial", "Swiss model", "Fieldwork-trained · fill only", "Human edits"],
        strict=True,
    ):
        fig.text(ax.get_position().x0, 0.878, t, fontsize=10, fontweight="bold", color="#243d3a")
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=c,
                lw=3,
                label=k.title(),
                path_effects=[
                    stroke.withStroke(linewidth=4.4, foreground="#354443"),
                    stroke.Normal(),
                ],
            )
            for k, c in colors.items()
        ],
        loc="lower left",
        bbox_to_anchor=(0.017, 0.013),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.savefig(OUT / "held-out-comparison.png", dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)


def archive():
    files = {
        n: OUT / n
        for n in (
            "traces.json",
            "fieldwork.json",
            "fieldwork-weights.npz",
            "replay-only-weights.npz",
            "training.json",
            "policy.json",
            "seal.json",
            "drawings.jsonl",
            "scores.json",
            "per-roof.csv",
            "candidate-audit.json",
            "selection-audit.json",
        )
    }
    files["held-out-proposals.jsonl"] = WORK / "held-out-proposals.jsonl"
    for r in local_sources()[0]:
        source = corpus.WORK / "chips" / (r["id"] + ".png")
        image(r)
        files[r["id"] + ".png"] = source
    checks = {k: sha(p) for k, p in files.items()}
    data = dict(
        schema=3,
        series="vicmap-fieldwork-junction-folds",
        parent=PARENT.name,
        corpus=sha(parent("corpus.jsonl")),
        reference=sha(parent("held-out-human-marks.jsonl")),
        heldOutRoofs=6,
        files=checks,
        engine=sha(Path(model.__file__)),
    )
    uid = corpus.digest(encoded(data))[:16]
    data["run"] = uid
    root = PARENT.parent
    dest = root / uid
    if not dest.is_dir():
        with tempfile.TemporaryDirectory(dir=root) as temp:
            stage = Path(temp) / "run"
            stage.mkdir()
            for name, src in files.items():
                shutil.copyfile(src, stage / name)
            (stage / "manifest.json").write_bytes(encoded(data))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(data) or any(
        sha(dest / k) != v for k, v in checks.items()
    ):
        raise ValueError("Immutable run differs from the frozen scores")
    corpus.save(OUT / "run.json", data)
    print("Registered", uid, flush=True)


if __name__ == "__main__":
    figure(diagnose())
    archive()
