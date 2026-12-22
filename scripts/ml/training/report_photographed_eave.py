"""Show the native source, both true-stop controls, and the before/after scores."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from . import canopy_eave_cases as cases
from . import evaluate_photographed_eave as judge
from .notched_surface_corpus import encoded

OUT = cases.OUT
CORAL, AQUA, GOLD, INK, PAPER = "#ff997c", "#59efda", "#ffd778", "#203a36", "#f7f6ef"
HALO = [pe.Stroke(linewidth=3.3, foreground="#132e29"), pe.Normal()]


def image_panel(ax, im, box):
    ax.imshow(im, interpolation="nearest")
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[3], box[1])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def focus_figure(f):
    with Image.open(cases.corpus.WORK / "chips" / (cases.FOCUS + ".png")) as photo:
        im = np.array(photo)
    fig, ax = plt.subplots(1, 3, figsize=(12.0, 4.6), facecolor=PAPER)
    fig.subplots_adjust(left=0.026, right=0.985, wspace=0.052, top=0.81, bottom=0.20)
    fig.text(0.027, 0.91, "7 Greenville Street", fontsize=21, fontweight="bold", color=INK)
    old = np.array(f["before"]["points"])
    new = np.array(f["after"]["points"])
    rear = int(np.argmax(old[:, 1]))
    last = cases.old.read(cases.bound(cases.PARENT, "greenville.json"))["accepted"][0]
    prior_eave = np.array(last["inferredEavePixels"])
    for i, label in enumerate(
        ["Original Vicmap aerial", "Previous ridge end", "Ridge to the photographed eave"]
    ):
        a = ax[i]
        image_panel(a, im, (42, 161, 111, 210))
        a.set_title(label, loc="left", color=INK, fontsize=12.5, fontweight="bold", pad=8)
        if i == 1:
            a.plot(*old.T, color=CORAL, lw=2.3, path_effects=HALO)
            a.plot(*prior_eave.T, color=GOLD, lw=1.3, ls="--", path_effects=HALO)
            a.plot(*old[rear], marker="s", ms=7, mec=INK, mfc=CORAL)
        if i == 2:
            q = next(m for m in f["changes"] if m["end"] == rear)
            e = np.array(q["eavePixels"])
            nearest = e[np.argmin(np.linalg.norm(e - new[rear], axis=1))]
            a.plot(*e.T, c=GOLD, lw=1.7, path_effects=HALO)
            a.plot(
                *np.stack([new[rear], nearest]).T, c=GOLD, lw=1.4, ls=(0, (3, 2)), path_effects=HALO
            )
            a.plot(*new.T, c=AQUA, lw=2.0, path_effects=HALO)
            a.plot(*old[rear], marker="s", ms=5, mec=INK, mfc=CORAL)
            a.plot(*new[rear], marker="o", ms=8, mec=AQUA, mfc=INK, mew=2)
    handles = [
        Line2D([], [], ls="", marker="s", mfc=CORAL, mec=INK, label="Previous tip"),
        Line2D([], [], ls="", marker="o", mfc=INK, mec=AQUA, mew=2, label="Proposed tip"),
        Line2D([], [], c="#956c24", label="Visible eave"),
        Line2D([], [], c="#956c24", ls="--", label="Projected eave"),
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.095),
        frameon=False,
        labelcolor=INK,
        fontsize=10.4,
    )
    fig.text(
        0.026,
        0.048,
        f"Rear endpoint moves {f['rearChangeM']:.2f} m down the same ridge axis. The tree covers the intersection.",
        color=INK,
        fontsize=10.0,
    )
    fig.savefig(OUT / "7-greenville-eave.png", dpi=139, facecolor=PAPER)
    plt.close(fig)


def control_figure(flags):
    sources = {r["id"]: (k, r) for k, r in cases.groups()["original"]}
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.7), facecolor=PAPER)
    fig.subplots_adjust(left=0.08, right=0.98, wspace=0.045, hspace=0.13, top=0.84, bottom=0.12)
    fig.text(
        0.035, 0.945, "Rechecking the two genuine stops", color=INK, fontsize=19, fontweight="bold"
    )
    fig.text(
        0.035,
        0.898,
        "Controlled obstructions from the original 75 surveyed photos. The starting ridge end is known.",
        color=INK,
        fontsize=10.5,
    )
    for i, row in enumerate(flags):
        k, r = sources[row["id"]]
        im, roof, g = cases.old.fit.field.photo_roof(k, r)
        ex = next(
            v
            for v in cases.stimuli(
                im, roof, g, r["internalLines"], r["id"], True, "independent-confirmation"
            )
            if v[0] == row["case"] and v[1] == "true-stop"
        )
        _, _, pic, _, lines, end, target = ex
        p = np.array(lines[0]["points"])
        u = p[end] - p[1 - end]
        u /= np.linalg.norm(u)
        tip = np.array(row["previous"])
        now = np.array(row["after"])
        centre = 0.65 * target + 0.35 * tip
        radius = max(18, 2.8 / g)
        box = [
            centre[0] - radius * 1.45,
            centre[1] - radius,
            centre[0] + radius * 1.45,
            centre[1] + radius,
        ]
        for j, label in enumerate(["Test photograph", "Earlier decision", "Revised decision"]):
            ax = axes[i, j]
            image_panel(ax, pic, box)
            if i == 0:
                ax.set_title(label, color=INK, loc="left", fontsize=12, fontweight="bold", pad=7)
            if j:
                selected = tip if j == 1 else now
                c = CORAL if j == 1 else AQUA
                start = target - u * radius * 2
                ax.plot(*np.stack([start, selected]).T, color=c, lw=2.0, path_effects=HALO)
                ax.plot(*selected, color=c, marker="s" if j == 1 else "o", ms=6, mec=INK)
                ax.plot(*target, ms=9, mec=GOLD, mfc="none", mew=1.5, marker="o")
            if j == 0:
                ax.text(
                    0.035,
                    0.06,
                    row["id"][3:11],
                    transform=ax.transAxes,
                    color="white",
                    fontsize=10,
                    bbox=dict(boxstyle="square,pad=.22", fc="#233a32", ec="none", alpha=0.86),
                )
    fig.text(
        0.08,
        0.052,
        "Gold ring marks the genuine stop. Coral and aqua show the earlier and revised decisions.",
        color=INK,
        fontsize=10.0,
    )
    fig.savefig(OUT / "two-real-stops.png", dpi=125, facecolor=PAPER)
    plt.close(fig)


def report():
    read = cases.old.read
    f = read(OUT / "greenville.json")
    flags = read(OUT / "two-real-stops.json")
    focus_figure(f)
    control_figure(flags)
    prior = read(OUT / "original-stress.json")
    fresh = read(OUT / "fresh-stress.json")
    extra = read(OUT / "confirmation/stress.json")
    totals = read(OUT / "scores.json")
    totals["confirmation"] = read(OUT / "confirmation/scores.json")
    only_ridges = {
        arm: judge.accumulated(
            [
                read(OUT / "ridge-scores.json")["fresh"][arm],
                read(OUT / "confirmation/ridges.json")[arm],
            ]
        )
        for arm in ("before", "after")
    }
    training = read(OUT / "training.json")
    policy = read(OUT / "policy.json")
    paired = read(OUT / "paired-policy.json")
    field = read(OUT / "fieldwork.json")
    before, after = f["before"], f["after"]
    q = next(v for v in f["changes"] if v["end"] == 1)
    counts = read(OUT / "enrollment.json")
    text = [
        "# Following the ridge to the photographed eave",
        f"At 7 Greenville Street the earlier model used a line projected from the stored outline. The revised model traces the exposed rear eave in the native Vicmap image and intersects it with the incoming ridge axis. The rear endpoint moves {f['rearChangeM']:.2f} m, from a ridge length of {before['drawnM']:.2f} m to {after['drawnM']:.2f} m. The revised ridge covers {after['covered']['coveredM']:.2f} m of the {after['covered']['markedM']:.2f} m human edit. It extends {after['pastHumanM']:.2f} m past that mark at the tree end. The intersection under foliage remains an estimate. [Review the model proposal in Fieldwork]({field['url']})",
        "![Native aerial with both model endpoints](7-greenville-eave.png)",
        "## Recovery under controlled tree cover",
        "The same surveyed ridges were deliberately shortened in both model arms. A miss is an endpoint more than 0.50 m from the surveyed end. Recovered metres measure how much of the deliberately removed portion the drawing covers. Each end, the native aerial, the simulated canopy and the clipped outline are paired across versions.",
    ]
    table = [
        "| Shortened ridges | Ends | Endpoint misses | Removed length recovered | Total length removed |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for title, doc in (
        ("Original comparison", prior),
        ("First fresh batch", fresh),
        ("Additional fresh batch", extra),
    ):
        a, b = doc["groups"]["beside"], doc["groups"]["covered"]

        total = {key: a[key] + b[key] for key in a if key in b}

        table.append(
            f"| {title} | {total['ends']} | {total['beforeMisses']} → {total['afterMisses']} | {total['previousRecoveredM']:.2f} → {total['recoveredM']:.2f} m | {total['missingLengthM']:.2f} m |"
        )
    text.append("\n".join(table))
    original = prior["groups"]
    ends = sum(original[k]["ends"] for k in ("beside", "covered"))
    misses = sum(original[k]["afterMisses"] for k in ("beside", "covered"))
    available = sum(original[k]["oracleWithinHalf"] for k in ("beside", "covered"))
    text.append(
        f"Of the {misses} endpoints still missed on the original {ends} trials, {ends - available} had no candidate within the 0.50 m tolerance. For the other {available - (ends - misses)}, the model had a candidate in range but failed to select it. The reference is used only to diagnose those decisions."
    )
    for name, doc in (("original", prior), ("first fresh", fresh), ("additional fresh", extra)):
        gg = doc["groups"]
        st, flat, hip = gg["true-stop"], gg["false-crease"], gg["intact-junction"]
        text.append(
            f"On the {name} controlled comparison, unnecessary extensions at genuine stops went from {st['previousMoves']} to {st['moves']} of {st['ends']}. Extensions to false creases went from {flat['previousMoves']} to {flat['moves']} of {flat['ends']}. The revised model extended {hip['moves']} of {hip['ends']} intact hip junctions."
        )
    text += ["## The two earlier overshoots"]
    for flag in flags:
        old_shift, new_shift = flag["previousShift"], flag["afterShift"]
        text.append(
            f"Roof {flag['id'][3:11]} went from {old_shift:.2f} m to {new_shift:.2f} m beyond its genuine stop. The crop is from the same frozen controlled trial used for the earlier comparison."
        )
    text += [
        "![Original stop tests, old extensions and revised decisions](two-real-stops.png)",
        "## Original, unaltered aerials",
        "The whole-roof benchmark counts one-to-one matches by fold type. Covered length includes partial agreement within the 0.50 m corridor. Five of the six local human reviews are partial, so the local false count includes only confirmed errors.",
    ]
    table = [
        "| Roof set | Missed lines | Confirmed false lines | Marked length covered | Full lines |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("local-human", "6 Mooroolbark human edits"),
        ("historical-surveys", "751 earlier surveys"),
        ("original-75", "75 previous tree-test roofs"),
        ("fresh", f"{len(counts['fresh'])} new surveys"),
        ("confirmation", f"{extra['roofs']} additional new surveys"),
    ):
        a, b = totals[key]["before"], totals[key]["after"]
        table.append(
            f"| {label} | {a['missed']:,} → {b['missed']:,} | {a['confirmedFalse']:,} → {b['confirmedFalse']:,} | {a['coveredM']:,.2f} → {b['coveredM']:,.2f} of {b['markedM']:,.2f} m | {a['full']} → {b['full']} |"
        )
    text.append("\n".join(table))
    a, b = only_ridges["before"], only_ridges["after"]
    text.append(
        f"Across both fresh batches, ridges alone accounted for {a['missed']} → {b['missed']} misses, {a['confirmedFalse']} → {b['confirmedFalse']} false ridges and {a['coveredM']:.2f} → {b['coveredM']:.2f} m of marked ridge length."
    )
    un = fresh["groups"]["unshifted-stop"]
    text.append(
        f"In the additional fresh control that leaves the real rooftop photograph in place and lengthens just the mapped outline, the earlier model extended {un['previousMoves']} of {un['ends']} true stops. The revised model extended {un['moves']}. The canopy in this control is simulated."
    )
    text += [
        "## Training and replay",
        f"The models learned from {training['candidates']:,} candidate ends on {len(training['roofs'])} contributing roofs from {training['eligibleRoofs']} separate training roofs. The crop classifier learned to recognise a genuine ridge and whether it continues. The geometry model compared possible eaves, the two roof faces, foliage and the nearer stopping point. {policy['developmentRoofs']} development roofs selected the combination. All original and fresh test photos and roof IDs were excluded from fitting and calibration.",
        f"A further comparison learned from {paired['pairs']:,} paired examples where the same ridge continued or stopped. Development selected the geometry model for deciding whether to extend. The separate image classifier supplies ridge evidence when judging the photographed eave and resolving deferred decisions. Refinement of previously supported ends gained {paired['registration']['validation']['gainM']:.2f} m of endpoint agreement on positive development examples and incurred {paired['registration']['validation']['falseExtensionM']:.2f} m on negatives. The exact ends remain model proposals for review.",
        f"The Greenville decision used a {q['mode']} eave. The edge had consistent contrast across {q['alignedFraction']:.0%} of the usable flank samples. The earlier human edit and the user screenshot were reserved for review. Normal inference reads only the native photograph, its mapped outline, scale and the incoming model drawing.",
        "```sh\npython -m scripts.ml.training.evaluate_photographed_eave predict 4fa078ff5ac6a8d4\n```",
        "[Training evidence](training.json) · [Original endpoint cases](original-tips.jsonl) · [Fresh endpoint cases](fresh-tips.jsonl) · [Whole-roof results](per-roof.csv) · [Fieldwork receipt](fieldwork.json)",
    ]
    (OUT / "README.md").write_text("\n\n".join(text) + "\n")


def archive():
    ml = Path(__file__).resolve().parents[1]
    files = {
        p.relative_to(OUT).as_posix(): p
        for p in OUT.rglob("*")
        if p.is_file() and p.name != "run.json"
    }
    names = (
        "canopy_eave_cases",
        "learn_photographed_eave",
        "resolve_photographed_eave",
        "photographed_eave_patches",
        "evaluate_photographed_eave",
        "confirm_photographed_eave",
        "fieldwork_photographed_eave",
        "report_photographed_eave",
    )
    files.update({"recipe/" + n + ".py": ml / "training" / (n + ".py") for n in names})
    for p in (ml / "vicmap_photographed_eave.py", ml / "tests/test_vicmap_photographed_eave.py"):
        files["recipe/" + p.name] = p
    files["native/" + cases.FOCUS + ".png"] = cases.corpus.WORK / "chips" / (cases.FOCUS + ".png")
    manifest = dict(
        schema=1,
        series="vicmap-photographed-eave",
        parent=cases.PARENT.name,
        parentManifest=judge.learn.sha(cases.PARENT / "manifest.json"),
        files={k: judge.learn.sha(p) for k, p in files.items()},
    )
    uid = cases.corpus.digest(encoded(manifest))[:16]
    manifest["run"] = uid
    dest = cases.PARENT.parent / uid
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "archive"
            stage.mkdir()
            for key, src in files.items():
                target = stage / key
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
            (stage / "manifest.json").write_bytes(encoded(manifest))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(manifest) or any(
        judge.learn.sha(dest / p) != d for p, d in manifest["files"].items()
    ):
        raise ValueError("Archival readback differs")
    cases.corpus.save(OUT / "run.json", manifest)
    print("Verified frozen comparison", uid, flush=True)


if __name__ == "__main__":
    judge.frozen()
    report()
    archive()
