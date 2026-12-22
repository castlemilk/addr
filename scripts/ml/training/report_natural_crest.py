"""Render native photograph evidence, labelled synthetic-test provenance and an immutable model archive."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from . import evaluate_crest_junctions as last
from .notched_surface_corpus import encoded

OUT = last.test.OUT
model = last.test.model
old = last.old
INK = "#173530"
PAPER = "#f9f8f2"
TEAL = "#45f2d2"
AMBER = "#ffcf63"
PINK = "#ff7d9c"
HALO = [pe.Stroke(linewidth=3, foreground="#142d2b"), pe.Normal()]


def panel(ax, im, roof):
    ax.imshow(im, interpolation="nearest")
    x0, y0, x1, y1 = roof.bounds
    size = max(x1 - x0, y1 - y0) * 1.24
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    ax.set_xlim(cx - size / 2, cx + size / 2)
    ax.set_ylim(cy + size / 2, cy - size / 2)
    ax.set_axis_off()


def line(ax, p, color, dash="-", width=1.8):
    p = np.array(p)
    ax.plot(*p.T, color=color, ls=dash, lw=width, path_effects=HALO, solid_capstyle="round")


def header(fig, title, sub):
    fig.suptitle(title, x=0.04, y=0.987, ha="left", fontsize=17, weight="bold", color=INK)
    fig.text(0.04, 0.928, sub, color=INK, fontsize=10)


def legend(fig, items):
    fig.legend(
        [Line2D([], [], color=c, lw=2.6, ls=s) for _, c, s in items],
        [label for label, _, _ in items],
        ncol=len(items),
        loc="lower left",
        bbox_to_anchor=(0.035, 0.003),
        frameon=False,
        fontsize=9,
        handlelength=2,
    )


def save(fig, name):
    fig.savefig(OUT / name, dpi=145, facecolor=PAPER)
    plt.close(fig)


def figures():
    last.frozen()
    before = {r["id"]: r for r in old.corpus.records(last.previous.OUT / "drawings.jsonl")}
    final = {r["id"]: r for r in old.corpus.records(last.OUT / "drawings.jsonl")}
    sources = {
        r["id"]: r for r in old.corpus.records(last.roofs.cases.corpus.SURVEY / "test.jsonl")
    }
    audit = old.read(last.OUT / "rechecks.json")
    success = max(
        (r for r in audit["trials"] if r["action"] == "place-end" and r["afterErrorM"] <= 0.5),
        key=lambda r: r["beforeErrorM"],
    )
    over = next(k for k in sources if k.startswith("ID_99E31801"))
    fig, axs = plt.subplots(2, 3, figsize=(10.1, 7.55), facecolor=PAPER)
    fig.subplots_adjust(left=0.038, right=0.986, top=0.83, bottom=0.071, wspace=0.07, hspace=0.28)
    header(
        fig,
        "Where the ridge should stop",
        "Original aerials at the same scale in each row. Surveyed endpoints are marked with an open circle.",
    )
    for row, (uid, slot, ref, corner) in enumerate(
        (
            (success["id"], success["slot"], success["referenceMark"], success["referenceEnd"]),
            (over, 1, 0, 1),
        )
    ):
        s = sources[uid]
        im, roof, g = old.fit.field.photo_roof(last.roofs.ROLE, s)
        marks = [q for q in s["internalLines"] if q["kind"] in ("ridge", "hip", "valley")]
        truth = np.array(marks[ref]["points"])
        target = truth[corner]
        d = final[uid]
        initial = d["before"] if row == 0 else before[uid]["after"]
        initial_slot = slot if row == 0 else before[uid]["locations"][str(slot)]
        for col, ax in enumerate(axs[row]):
            panel(ax, im, roof)
            if col:
                pts = (
                    initial[initial_slot]["points"]
                    if col == 1
                    else d["after"][d["locations"][str(slot)]]["points"]
                )
                line(ax, pts, PINK if col == 1 else TEAL, width=2.4)
                line(ax, truth, AMBER, "--", 0.95)
                if row == 1:
                    for m in marks:
                        if (
                            m["kind"] == "hip"
                            and np.linalg.norm(np.array(m["points"]) - target, axis=1).min() < 1
                        ):
                            line(ax, m["points"], AMBER, ":", 1.1)
                ax.plot(*target, "o", ms=8, mfc="none", mec=AMBER, mew=1.65, path_effects=HALO)
            if row == 0:
                title = (
                    "Original aerial",
                    f"Previous ridge · {success['beforeErrorM']:.2f} m short",
                    f"Final ridge · {success['afterErrorM']:.2f} m from mark",
                )[col]
            else:
                actual = np.array(d["after"][d["locations"][str(slot)]]["points"])
                u = (truth[1] - truth[0]) / np.linalg.norm(truth[1] - truth[0])
                diff = ((actual - target) @ u).max() * g
                title = (
                    "Original aerial",
                    "Trial · 1.55 m beyond the hips",
                    f"Final ridge · {abs(diff):.2f} m "
                    + ("past" if diff > 0 else "before")
                    + " the hips",
                )[col]
            ax.set_title(title, loc="left", fontsize=10.2, weight="bold", color=INK, pad=5)
    legend(
        fig, [("Earlier drawing", PINK, "-"), ("Final drawing", TEAL, "-"), ("Survey", AMBER, "--")]
    )
    save(fig, "crest-ends.png")
    residual = next(
        r
        for r in old.read(last.OUT / "length-audit.json")["newOvershoots"]
        if r["group"] == last.GROUP
    )
    uid = residual["id"]
    native = next(r for r in last.previous.native.photos(last.GROUP) if r["id"] == uid)
    im, roof, _ = old.fit.field.photo_roof(last.roofs.ROLE, native)
    d = final[uid]
    ref = np.array(residual["survey"])
    target = ref[residual["end"]]
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 4.5), facecolor=PAPER)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.73, bottom=0.12, wspace=0.07)
    fig.suptitle(
        "A remaining overshoot on the final holdout",
        x=0.04,
        y=0.98,
        ha="left",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.877,
        "The model joined two fragments. The surviving fragment carried an overlong end into the final drawing.",
        color=INK,
        fontsize=9.8,
    )
    for col, ax in enumerate(axs):
        panel(ax, im, roof)
        if col == 1:
            for i, j in d["locations"].items():
                if j == residual["afterSlot"]:
                    line(ax, d["before"][int(i)]["points"], PINK)
        elif col == 2:
            line(ax, d["after"][residual["afterSlot"]]["points"], TEAL, width=2.4)
        if col:
            line(ax, ref, AMBER, "--", 0.95)
            ax.plot(*target, "o", ms=8, mfc="none", mec=AMBER, mew=1.7, path_effects=HALO)
        ax.set_title(
            (
                "Original aerial",
                "Previous ridge fragments",
                f"Final ridge · {residual['afterSignedM']:.2f} m past stop",
            )[col],
            loc="left",
            fontsize=10.2,
            weight="bold",
            color=INK,
        )
    legend(
        fig,
        [
            ("Previous fragments", PINK, "-"),
            ("Final line", TEAL, "-"),
            ("Survey and true stop", AMBER, "--"),
        ],
    )
    save(fig, "remaining-overshoot.png")
    fig, axs = plt.subplots(2, 3, figsize=(10, 7.6), facecolor=PAPER)
    fig.subplots_adjust(left=0.04, right=0.985, top=0.83, bottom=0.075, wspace=0.075, hspace=0.28)
    header(
        fig,
        "The two false parallel ridges",
        "The coloured line is the flagged model ridge. The dashed line is the independent survey.",
    )
    for ix, r in enumerate(audit["falseParallels"]):
        s = sources[r["id"]]
        im, roof, g = old.fit.field.photo_roof(last.roofs.ROLE, s)
        for col, ax in enumerate(axs[ix]):
            panel(ax, im, roof)
            if col:
                arm = "before" if col == 1 else "after"
                line(ax, r[arm]["points"], PINK if col == 1 else TEAL, width=2.5)
                for m in r["survey"]:
                    line(ax, m, AMBER, "--", 1.3)
            title = (
                r["id"][3:11] + " · original",
                "Previous false ridge",
                f"Final · {r['previousExtraM']:.2f} m tail removed",
            )[col]
            ax.set_title(title, loc="left", fontsize=10.1, weight="bold", color=INK, pad=5)
    legend(
        fig,
        [
            ("Previous false ridge", PINK, "-"),
            ("Remaining false segment", TEAL, "-"),
            ("Surveyed crest", AMBER, "--"),
        ],
    )
    save(fig, "false-parallels-originals.png")
    # Isolate the old controlled test from all measured, unaltered-photo comparisons.
    flags = old.read(last.roofs.bound("six-genuine-stops.json"))
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 4.9), facecolor=PAPER)
    fig.subplots_adjust(top=0.79, left=0.04, right=0.98, bottom=0.09, wspace=0.04)
    header(
        fig,
        "Why a tree appeared on this roof",
        "The previous controlled test digitally placed foliage over a known roof end.",
    )
    flag = next(r for r in flags if r["id"].startswith("ID_AB52E097"))
    s = sources[flag["id"]]
    im, roof, g = old.fit.field.photo_roof(last.roofs.ROLE, s)
    item = next(
        v
        for v in last.roofs.cases.stimuli(
            im, roof, g, s["internalLines"], s["id"], True, "new-photographed-eave"
        )
        if v[:2] == (flag["case"], "true-stop")
    )
    synthetic = item[2]
    for ax, pic, title in zip(
        axs,
        (im, synthetic),
        ("Archived original aerial", "Earlier test input · simulated foliage"),
        strict=True,
    ):
        panel(ax, pic, roof)
        ax.set_title(title, loc="left", color=INK, fontsize=11, weight="bold")
    fig.text(
        0.04,
        0.03,
        "The performance figures in this report use original photos.",
        fontsize=9,
        color=INK,
    )
    save(fig, "old-test-provenance.png")


def archive():
    last.frozen()
    ml = Path(__file__).resolve().parents[1]
    paths = {
        p.relative_to(OUT).as_posix(): p
        for p in OUT.rglob("*")
        if p.is_file() and p.name != "run.json"
    }
    recipe = [
        ml / n
        for n in (
            "natural_crest.py",
            "natural_crest_model.py",
            "crest_tip.py",
            "crest_junction.py",
            "predict_natural_crest.py",
            "tests/test_vicmap_natural_crest.py",
        )
    ]
    recipe.extend(
        ml / "training" / (n + ".py")
        for n in (
            "natural_crest_roofs",
            "learn_natural_crest",
            "select_natural_crest",
            "evaluate_natural_crest",
            "audit_natural_crest",
            "crest_confirmation_photos",
            "learn_crest_tips",
            "test_crest_endpoints_native",
            "learn_crest_junctions",
            "evaluate_crest_junctions",
            "audit_crest_lengths",
            "report_natural_crest",
        )
    )
    paths.update({"recipe/" + p.relative_to(ml).as_posix(): p for p in recipe})
    manifest = dict(
        schema=1,
        series="native-crest-junctions",
        parent=last.roofs.PARENT.name,
        parentManifest=model.sha(last.roofs.PARENT / "manifest.json"),
        files={k: model.sha(v) for k, v in paths.items()},
    )
    uid = hashlib.sha256(encoded(manifest)).hexdigest()[:16]
    manifest["run"] = uid
    dest = last.roofs.PARENT.parent / uid
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "checked"
            stage.mkdir()
            for name, file in paths.items():
                target = stage / name
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(file, target)
            (stage / "manifest.json").write_bytes(encoded(manifest))
            stage.rename(dest)
    if (dest / "manifest.json").read_bytes() != encoded(manifest) or any(
        model.sha(dest / k) != v for k, v in manifest["files"].items()
    ):
        raise ValueError("Archived result differs from reviewed result")
    old.corpus.save(
        OUT / "run.json", dict(run=uid, manifest=str(dest / "manifest.json"), status="review")
    )
    print("Archived", uid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("figures", "archive"))
    args = p.parse_args()
    {"figures": figures, "archive": archive}[args.stage]()
