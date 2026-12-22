"""Publish sealed comparisons, native-image reference checks and the reproducible experiment."""

import csv
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .. import vicmap_long_folds as native
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import calibrate_vicmap_graph_choice as graph
from . import evaluate_vicmap_long_folds as ev
from . import evaluate_vicmap_optical_repairs as repair
from . import mooroolbark_vicmap_corpus as corpus
from . import mooroolbark_vicmap_trial as trial
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as train
from .audit_vicmap_long_folds import OUT, PREVIOUS, WORK, human_refs, prior_file
from .bench_roof_line_field import accumulated
from .notched_surface_corpus import encoded

NAMES = {
    "0ead4a2d63f58042": "24 Cambridge Road",
    "19e7744ed31b7627": "Tile 80412, east roof",
    "267b0570989eeeb5": "Unit 4, 29 Cambridge Road",
    "37ff5c02f77869d5": "29 Cambridge Road",
    "4fa078ff5ac6a8d4": "7 Greenville Street",
    "a1622e674e939083": "Tile 80412, west roof",
}


def checked_drawings():
    for path, files in [
        (OUT / "repair-seal.json", repair.seal_files()),
        (OUT / "graph-seal.json", graph.graph_files()),
    ]:
        if json.loads(path.read_bytes()) != {k: old.sha(p) for k, p in files.items()}:
            raise ValueError("Changed evidence after sealing")
    seal = json.loads((OUT / "seal.json").read_bytes())
    if seal["predictions"] != old.sha(OUT / "sealed-drawings.jsonl") or seal[
        "candidates"
    ] != old.sha(WORK / "held-out-candidates.jsonl"):
        raise ValueError("Primary drawing changed")
    arms = {}
    for p in (
        OUT / "sealed-drawings.jsonl",
        OUT / "repair-drawings.jsonl",
        OUT / "graph-drawings.jsonl",
    ):
        for row in corpus.records(p):
            if row["role"] == "human":
                arms[row["id"], row["arm"]] = row["lines"]
    for filename, name in (
        (old.parent("drawings.jsonl"), "swiss"),
        (prior_file("drawings.jsonl"), "fieldwork-fill"),
    ):
        for r in corpus.records(filename):
            if r["arm"] == name:
                arms[r["id"], name] = r["lines"]
    return arms


def compare():
    arms = checked_drawings()
    refs = {r["id"]: r for r in corpus.records(old.parent("held-out-human-marks.jsonl"))}
    offset = json.loads((OUT / "capture-alignment.json").read_bytes())["roofs"]
    raw = {}
    sensitivity = {}
    change = Counter()
    sensitivity_rows = []
    detailed = []
    selected = (
        "swiss",
        "fieldwork-fill",
        "control",
        "vicmap",
        "control-repair",
        "vicmap-repair",
        "graph-choice",
    )
    for _, row in train.enrollment()["human"]:
        uid, g = row["id"], row["g"]
        truth = human_refs(row, refs[uid])
        raw[uid] = (row, truth)
        msets = {}
        for arm in selected:
            ls = arms[uid, arm]
            original = {
                k: [(m["points"] * g).tolist() for m in truth if m["kind"] == k]
                for k in native.KINDS
            }
            types, total = ev.markscores(original, ls, g, refs[uid]["foldsComplete"])
            msets[arm] = set()
            for kind in native.KINDS:
                ids = [i for i, r in enumerate(truth) if r["kind"] == kind]
                pred = [
                    (np.asarray(line["points"]) * g).tolist() for line in ls if line["kind"] == kind
                ]
                for i, _ in line_match_pairs(original[kind], pred):
                    msets[arm].add(ids[i])
            detailed.append(
                dict(
                    address=NAMES[uid],
                    id=uid,
                    complete=refs[uid]["foldsComplete"],
                    arm=arm,
                    **total,
                )
            )
            if offset[uid]["twoChecksAgree"]:
                d = np.asarray(offset[uid]["featureOffsetMetres"])
                shifted = {
                    k: [(np.asarray(m) + d).tolist() for m in v] for k, v in original.items()
                }
                alt = ev.markscores(shifted, ls, g, refs[uid]["foldsComplete"])[0]
                if arm in ("swiss", "vicmap"):
                    shifted_ids = set()
                    for kind in native.KINDS:
                        ids = [i for i, m in enumerate(truth) if m["kind"] == kind]
                        preds = [
                            (np.asarray(line["points"]) * g).tolist()
                            for line in ls
                            if line["kind"] == kind
                        ]
                        shifted_ids.update(
                            ids[i] for i, _ in line_match_pairs(shifted[kind], preds)
                        )
                    sensitivity_rows.append(
                        dict(
                            id=uid,
                            arm=arm,
                            originalMarks=sorted(msets[arm]),
                            registeredMarks=sorted(shifted_ids),
                        )
                    )
                bucket = sensitivity.setdefault(arm, {"original": [], "shifted": []})
                bucket["original"].extend(types.values())
                bucket["shifted"].extend(alt.values())
        change.update(
            dict(
                newlyMatched=len(msets["vicmap"] - msets["swiss"]),
                lost=len(msets["swiss"] - msets["vicmap"]),
                preserved=len(msets["swiss"] & msets["vicmap"]),
            )
        )
    with (OUT / "held-out-by-roof.csv").open("w") as f:
        wr = csv.DictWriter(f, fieldnames=detailed[0].keys())
        wr.writeheader()
        wr.writerows(detailed)
    corpus.save(
        OUT / "reference-sensitivity.json",
        dict(
            officialReference="original",
            selection="Two image-only checks agreed before translating any marks. Displacements apply equally to every model. The shifted column is diagnostic only.",
            roofs=[NAMES[k] for k, v in offset.items() if v["twoChecksAgree"]],
            results={a: {k: accumulated(v) for k, v in b.items()} for a, b in sensitivity.items()},
            humanMatchChanges=dict(change),
            marksByRoof=sensitivity_rows,
        ),
    )
    return raw, arms, detailed


def figure(raw, arms, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    samples = ["267b0570989eeeb5", "4fa078ff5ac6a8d4", "0ead4a2d63f58042"]
    palette = {"ridge": "#ffe168", "hip": "#36e7d1", "valley": "#ff88ec"}
    scores = {(r["id"], r["arm"]): r for r in summary}
    fig, axes = plt.subplots(3, 4, figsize=(13.8, 11.8), facecolor="#f8f7f3")
    fig.subplots_adjust(left=0.035, right=0.975, top=0.875, bottom=0.060, hspace=0.36, wspace=0.035)
    fig.text(
        0.035,
        0.965,
        "Roof lines on held-out Mooroolbark aerials",
        size=23,
        weight="bold",
        color="#193b35",
    )
    fig.text(
        0.036,
        0.936,
        "Six roofs in the benchmark. These three show a cleaner drawing, a recovered valley and a regression.",
        size=11,
        color="#3f534c",
    )
    for j, t in enumerate(
        ("Native Vicmap aerial", "Swiss model", "Vicmap-trained model", "Human marks")
    ):
        fig.text(
            axes[0, j].get_position().x0, 0.899, t, size=12, weight="semibold", color="#203c36"
        )
    for i, uid in enumerate(samples):
        row, truth = raw[uid]
        photo = trial.image(row)
        ring = np.asarray(row["rings"][0])
        centre = (ring.min(0) + ring.max(0)) / 2
        half = (ring.max(0) - ring.min(0)).max() / 2 + 0.85 / row["g"]
        for j, (ax, lines) in enumerate(
            zip(axes[i], ([], arms[uid, "swiss"], arms[uid, "vicmap"], truth), strict=True)
        ):
            ax.imshow(photo)
            ax.set(
                xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] + half, centre[1] - half)
            )
            ax.set_axis_off()
            for line in lines:
                pts = np.asarray(line["points"])
                path = ax.plot(
                    *pts.T, lw=1.25, color=palette[line["kind"]], solid_capstyle="round"
                )[0]
                path.set_path_effects(
                    [pe.withStroke(linewidth=2.25, foreground="#152722", alpha=0.87), pe.Normal()]
                )
            if j in (1, 2):
                s = scores[uid, ("swiss", "vicmap")[j - 1]]
                lab = f"{int(s['missed'])} missed   ·   {int(s['confirmedFalse'])} false   ·   {s['coveredM']:.1f} m"
            elif j == 0:
                lab = NAMES[uid]
            else:
                lab = f"{len(truth)} marks   ·   " + (
                    "complete" if scores[uid, "swiss"]["complete"] else "partial"
                )
            ax.text(
                0,
                -0.051,
                lab,
                transform=ax.transAxes,
                fontsize=9.4,
                color="#23473c",
                fontweight="bold" if j == 0 else "normal",
            )
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=c,
                lw=3,
                label=k.title(),
                path_effects=[pe.withStroke(linewidth=4.5, foreground="#39443b"), pe.Normal()],
            )
            for k, c in palette.items()
        ],
        loc="lower left",
        bbox_to_anchor=(0.03, 0.008),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.43,
        0.025,
        "False counts on partially marked roofs include confirmed mistakes only.",
        color="#42564a",
        size=9.5,
    )
    fig.savefig(OUT / "held-out-comparison.png", dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)


def alignment_figure(raw, arms):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    offsets = json.loads((OUT / "capture-alignment.json").read_bytes())["roofs"]
    samples = [key for key in NAMES if offsets[key]["twoChecksAgree"]]
    fig, axes = plt.subplots(
        len(samples), 3, figsize=(10.8, 8.1), squeeze=False, facecolor="#f8f7f3"
    )
    fig.subplots_adjust(left=0.035, right=0.975, top=0.835, bottom=0.065, hspace=0.26, wspace=0.035)
    fig.text(
        0.04,
        0.947,
        "Where the two aerials place the same roof",
        fontsize=20,
        weight="bold",
        color="#193b35",
    )
    fig.text(
        0.04,
        0.910,
        "The second and third panels use the same human marks. The offset comes from roof pixels alone.",
        fontsize=10,
        color="#41564a",
    )
    for j, t in enumerate(
        ("Frozen Vicmap drawing", "Human marks in map coordinates", "Human marks aligned to Vicmap")
    ):
        fig.text(
            axes[0, j].get_position().x0, 0.865, t, color="#23473c", fontsize=11, weight="semibold"
        )
    for i, uid in enumerate(samples):
        row, truth = raw[uid]
        ring = np.asarray(row["rings"][0])
        mid = (ring.min(0) + ring.max(0)) / 2
        half = (ring.max(0) - ring.min(0)).max() / 2 + 1 / row["g"]
        d = np.array(offsets[uid]["featureOffsetMetres"]) / row["g"]
        for j, ax in enumerate(axes[i]):
            photo = trial.image(row)
            ax.imshow(photo)
            ax.set(xlim=(mid[0] - half, mid[0] + half), ylim=(mid[1] + half, mid[1] - half))
            ax.set_axis_off()
            lines = arms[uid, "vicmap"] if j == 0 else truth
            for m in lines:
                xy = np.asarray(m["points"]) + (d if j == 2 else 0)
                path = ax.plot(
                    *xy.T,
                    color={"ridge": "#ffe168", "hip": "#36e7d1", "valley": "#ff88ec"}[m["kind"]],
                    lw=1.13,
                )[0]
                path.set_path_effects(
                    [pe.withStroke(linewidth=1.9, foreground="#152722", alpha=0.9), pe.Normal()]
                )
            label = (
                [
                    NAMES[uid],
                    "Original scoring frame",
                    f"{offsets[uid]['offsetM']:.2f} m measured offset",
                ]
            )[j]
            ax.text(
                0,
                -0.06,
                label,
                transform=ax.transAxes,
                fontsize=10,
                weight="bold" if j == 0 else "normal",
                color="#23473c",
            )
    fig.text(
        0.04,
        0.018,
        "Both human drawings are partial. Gold shows ridges, aqua shows hips and pink shows valleys.",
        fontsize=9,
        color="#42564a",
    )
    fig.savefig(OUT / "reference-alignment.png", dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)


def archive():
    files = {p.name: p for p in OUT.iterdir() if p.is_file() and p.name != "run.json"}
    for name in [
        "held-out-candidates.jsonl",
        "repair-candidates.jsonl",
        "cross-fit.json",
        *[f"cross-{i}.npz" for i in range(4)],
    ]:
        files[name] = WORK / name
    for _, r in sum(train.enrollment().values(), []):
        p = corpus.WORK / "chips" / (r["id"] + ".png")
        if old.sha(p) != r["chipSha256"]:
            raise ValueError("Changed native photo")
        files["vicmap/" + p.name] = p
    sources = [
        Path(native.__file__),
        Path(repair.optics.__file__),
        Path(graph.router.__file__),
        Path(ev.__file__),
        Path(repair.__file__),
        Path(graph.__file__),
        Path(train.__file__),
        Path(__file__),
        Path(__file__).with_name("audit_vicmap_long_folds.py"),
        Path(__file__).with_name("check_vicmap_fold_registration.py"),
        Path(__file__).with_name("predict_vicmap_long_folds.py"),
    ]
    for path in sources:
        files["recipe/" + path.name] = path
    hashes = {k: old.sha(p) for k, p in files.items()}
    data = dict(
        schema=3,
        series="vicmap-long-folds",
        parent=PREVIOUS.name,
        corpus=old.sha(old.parent("corpus.jsonl")),
        reference=old.sha(old.parent("held-out-human-marks.jsonl")),
        heldOutHumanRoofs=6,
        freshLocalAIChecks=2,
        swissConfirmationRoofs=67,
        files=hashes,
    )
    uid = corpus.digest(encoded(data))[:16]
    data["run"] = uid
    dest = PREVIOUS.parent / uid
    if not dest.is_dir():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "run"
            stage.mkdir()
            for k, p in files.items():
                dst = stage / k
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst)
            (stage / "manifest.json").write_bytes(encoded(data))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(data) or any(
        old.sha(dest / k) != v for k, v in hashes.items()
    ):
        raise ValueError("Contents of registered run differ")
    corpus.save(OUT / "run.json", data)
    print("Verified", uid, len(hashes), "artifacts", flush=True)


if __name__ == "__main__":
    raw, arms, totals = compare()
    figure(raw, arms, totals)
    alignment_figure(raw, arms)
    archive()
