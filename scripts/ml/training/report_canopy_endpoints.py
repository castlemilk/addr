"""Make review plates from the source photographs and the frozen decision logs."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import canopy_endpoint_roofs as roofs
from . import evaluate_canopy_endpoint_selection as test
from . import report_photographed_eave as style
from .notched_surface_corpus import encoded


def six_stops():
    cases = roofs.cases
    sources = {r["id"]: r for r in cases.corpus.records(cases.corpus.SURVEY / "test.jsonl")}
    flags = []
    for split in ("fresh", "confirmation"):
        flags.extend(
            r
            for r in cases.corpus.records(roofs.OUT / (split + "-endpoints.jsonl"))
            if r["group"] == "true-stop" and r["previousMove"] > 0
        )
    if len(flags) != 6:
        raise ValueError("Previous six genuine stops did not replay")
    fig, axs = plt.subplots(3, 4, figsize=(13.4, 10.25), facecolor=style.PAPER)
    fig.subplots_adjust(left=0.025, right=0.98, bottom=0.065, top=0.90, wspace=0.12, hspace=0.27)
    for j, flag in enumerate(flags):
        row = sources[flag["id"]]
        original, roof, g = cases.old.fit.field.photo_roof("ch-eave-confirm", row)
        _, _, photo, cut, folds, end, tip = next(
            v
            for v in cases.stimuli(
                original, roof, g, row["internalLines"], row["id"], True, "new-photographed-eave"
            )
            if v[:2] == (flag["case"], "true-stop")
        )
        i = j // 2
        left, right = axs[i, 2 * (j % 2) : 2 * (j % 2) + 2]
        oldtip = np.asarray(flag["before"])
        now = np.asarray(flag["after"])
        pts = np.asarray(folds[0]["points"])
        u = pts[end] - pts[1 - end]
        u /= np.linalg.norm(u)
        span = np.ptp(np.asarray(cut.exterior.coords), axis=0)
        center = np.asarray(cut.centroid.coords)[0]
        box = [
            center[0] - 0.58 * span.max(),
            center[1] - 0.58 * span.max(),
            center[0] + 0.58 * span.max(),
            center[1] + 0.58 * span.max(),
        ]
        style.image_panel(left, photo, box)
        left.plot(*pts.T, color=style.AQUA, linewidth=1.5, path_effects=style.HALO)
        left.plot(*tip, "o", mfc="none", mec=style.GOLD, ms=6)
        left.set_title(
            flag["id"][3:11] + " · " + flag["case"].split("/")[-1],
            loc="left",
            size=10,
            color=style.INK,
        )
        centre = (tip + oldtip) / 2
        radius = max(15, 2.7 / g)
        style.image_panel(
            right,
            photo,
            [centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius],
        )
        right.plot(
            *np.stack([tip - u * radius, oldtip]).T,
            color=style.CORAL,
            ls="--",
            lw=2.2,
            path_effects=style.HALO,
        )
        right.plot(
            *np.stack([tip - u * radius, now]).T, color=style.AQUA, lw=1.6, path_effects=style.HALO
        )
        right.plot(*oldtip, "s", ms=6, mec=style.INK, mfc=style.CORAL)
        right.plot(*now, "o", ms=4, mec=style.INK, mfc=style.AQUA)
        right.plot(*tip, "o", ms=10, mfc="none", mec=style.GOLD, mew=1.7)
        right.set_title(
            f"{flag['previousMove']:.2f} m → {flag['move']:.2f} m",
            size=10,
            color=style.INK,
            loc="left",
        )
    fig.text(0.026, 0.96, "Six genuine ridge stops", fontsize=19, color=style.INK, weight="bold")
    fig.text(
        0.026,
        0.925,
        "Controlled tree cover on surveyed roofs. Each pair shows the whole roof and the tested end.",
        color=style.INK,
        fontsize=11,
    )
    fig.text(
        0.026,
        0.024,
        "Gold ring   surveyed stop       Coral square   previous tip       Aqua dot   revised tip",
        color=style.INK,
        fontsize=11,
    )
    fig.savefig(roofs.OUT / "six-genuine-stops.png", facecolor=style.PAPER, dpi=127)
    plt.close(fig)
    cases.corpus.save(roofs.OUT / "six-genuine-stops.json", flags)


def native_examples():
    audit = roofs.old.read(roofs.OUT / "unaltered-endpoint-audit.json")
    changes = audit["geometryChanges"]
    frames = {r["id"]: (k, r) for group in test.inputs()[:2] for k, r in group}
    rows = {r["id"]: r for r in roofs.old.corpus.records(roofs.OUT / "drawings.jsonl")}
    refs = roofs.parent.judge.references(list(frames.values()))
    fig, axes = plt.subplots(
        len(changes), 3, squeeze=False, figsize=(10.8, 7.3), facecolor=style.PAPER
    )
    fig.subplots_adjust(left=0.04, right=0.97, bottom=0.09, top=0.86, wspace=0.08, hspace=0.20)
    for j, change in enumerate(changes):
        uid, i = change["id"], change["slot"]
        row = rows[uid]
        role, r = frames[uid]
        im, roof, g = roofs.old.fit.field.photo_roof(role, r)
        rim = np.array(roof.exterior.coords)
        center = (rim.min(0) + rim.max(0)) / 2
        wide = np.ptp(rim, axis=0).max() * 0.59
        box = [center[0] - wide, center[1] - wide, center[0] + wide, center[1] + wide]
        for a, title in zip(
            axes[j], ("Original aerial", "Previous ridge", "Revised ridge"), strict=True
        ):
            style.image_panel(a, im, box)
            if j == 0:
                a.set_title(title, loc="left", color=style.INK, size=12, weight="bold")
        axes[j, 0].text(
            0.03,
            0.04,
            uid[3:11],
            transform=axes[j, 0].transAxes,
            color="white",
            bbox=dict(fc=style.INK, ec="none", alpha=0.85, pad=2),
        )
        for ax, arm, color in (
            (axes[j, 1], "before", style.CORAL),
            (axes[j, 2], "after", style.AQUA),
        ):
            for ref in refs[uid][1]:
                if ref["kind"] == "ridge":
                    ax.plot(
                        *np.array(ref["points"]).T,
                        color=style.GOLD,
                        ls="--",
                        lw=2,
                        path_effects=style.HALO,
                    )
            ax.plot(
                *np.array(row[arm][i]["points"]).T, color=color, lw=1.8, path_effects=style.HALO
            )
        axes[j, 2].text(
            0.03,
            0.04,
            f"+{change['addedM']:.2f} m",
            transform=axes[j, 2].transAxes,
            color="white",
            bbox=dict(fc=style.INK, ec="none", alpha=0.85, pad=2),
        )
    fig.text(
        0.04,
        0.955,
        "Two false ridges grew on fresh aerials",
        fontsize=19,
        color=style.INK,
        weight="bold",
    )
    fig.text(
        0.04,
        0.907,
        "The gold dashed line is the surveyed ridge. Each prediction extended a different line.",
        fontsize=11,
        color=style.INK,
    )
    fig.savefig(roofs.OUT / "fresh-false-ridges.png", dpi=127, facecolor=style.PAPER)
    plt.close(fig)


def report():
    test.frozen()
    read = roofs.old.read
    out = roofs.OUT
    score = read(out / "scores.json")
    train = read(out / "training.json")
    photo = read(out / "whole-wing-photo.json")
    audit = read(out / "unaltered-endpoint-audit.json")
    original = read(out / "original-controlled.json")
    more = [read(out / (name + "-controlled.json")) for name in ("fresh", "confirmation")]

    def sums(docs, key):
        return sum(r[k][key] for r in docs for k in ("beside", "covered"))

    def natural_line(label, ds):
        def value(arm, key):
            return sum(r[arm][key] for r in ds)

        return (
            f"| {label} | {value('before', 'missed')} → {value('after', 'missed')} | "
            f"{value('before', 'confirmedFalse')} → {value('after', 'confirmedFalse')} | "
            f"{value('before', 'coveredM'):,.2f} → {value('after', 'coveredM'):,.2f} m | {value('after', 'markedM'):,.2f} m |"
        )

    p = [
        "# Tracing a ridge through trees",
        "At 7 Greenville Street the model follows the ridge to the rear eave. The prior and revised drawings both measure 19.39 m and cover the full 16.80 m human mark. The photographed eave is visible beside the crown. Its intersection with the ridge remains inferred, 2.46 m beyond the old mark. [Open the existing Fieldwork proposal](https://fieldwork-annotations.ben-ebsworth.workers.dev/?project=mooroolbark-review&item=vicmap-photographed-eave-4fa078ff5ac6a8d4-7b60389c7d)",
        "## Unaltered photographs",
        "Predictions were sealed before opening the survey lines. Both versions received the same original image, outline and upstream folds. A second fresh set was selected using only tree-coloured regions that cross the mapped roof edge. The 174 new roofs are Swiss survey photographs. The local comparison uses the six available Mooroolbark human edits, five of which mark selected folds only.",
        "\n".join(
            [
                "| Roof set | Missed lines | Confirmed false lines | Marked length covered | Marked length |",
                "| --- | ---: | ---: | ---: | ---: |",
                natural_line("135 fresh roofs", [score["all"]["new-135"]]),
                natural_line(
                    "39 additional fresh roofs with visible canopy", [score["all"]["new-canopy"]]
                ),
                natural_line(
                    "All 174 fresh roofs", [score["all"]["new-135"], score["all"]["new-canopy"]]
                ),
                natural_line(
                    "Ridges alone on all 174",
                    [score["ridges"]["new-135"], score["ridges"]["new-canopy"]],
                ),
                natural_line("Previous 120 survey roofs", [score["all"]["previous-120"]]),
                natural_line("6 Mooroolbark human edits", [score["all"]["local-human"]]),
            ]
        ),
        "The line scorer pairs each prediction with at most one marked fold of the same type. Covered length also credits partial agreement within 0.50 m. Two existing false ridges on the fresh set grew by a total of 3.88 m. The false-line count was unchanged because both were already false before extension.",
        "![Two false ridges that grew on original aerials](fresh-false-ridges.png)",
        "## Controlled obstructions",
        "These are the same surveyed ridge ends used in the previous comparison. Each positive example shortens a known ridge and places a simulated crown near it. Its paired stopping example has the same candidate geometry but the photographed roof ends sooner. The endpoint tolerance is 0.50 m. Recovered length is capped at the portion deliberately removed.",
        "\n".join(
            [
                "| Set | Endpoint misses | Removed length recovered | Genuine stops incorrectly extended |",
                "| --- | ---: | ---: | ---: |",
            ]
            + [
                f"| {label} | {sums(ds, 'beforeMiss')} → {sums(ds, 'afterMiss')} | {sums(ds, 'previousCovered'):.2f} → {sums(ds, 'covered'):.2f} of {sums(ds, 'missing'):.2f} m | {sum(z['true-stop']['previousMoves'] for z in ds)} → {sum(z['true-stop']['moves'] for z in ds)} |"
                for label, ds in (
                    ("Original 102 shortened ends", [original]),
                    ("Additional 231 shortened ends", more),
                )
            ]
        ),
        f"Of the 82 previously skipped accurate candidates, {sums([original], 'fixedFromShortlist')} now reach the surveyed end. {sums([original], 'lost')} formerly correct endpoints fall outside tolerance. On the original negatives, the false crease was suppressed, all 102 intact hip junctions held and three other genuine stops were extended by 1.84 m, 1.64 m and 2.73 m. The older 1.62 m and 1.66 m overshoots still stop correctly. The additional 231 intact hip junctions and 70 flat creases gained zero extensions. In the 106 controls that keep the real photograph in place and warp just the outline, false extensions rose from one to three.",
        "## Six genuine stops rechecked",
        "\n".join(
            ["| Roof and test | Previous overshoot | Revised overshoot |", "| --- | ---: | ---: |"]
            + [
                f"| {r['id'][3:11]}, end {r['case'].split('/')[-2]}, tree {r['case'].split('/')[-1]} | {r['previousMove']:.2f} m | {r['move']:.2f} m |"
                for r in read(out / "six-genuine-stops.json")
            ]
        ),
        "![The six paired stop decisions](six-genuine-stops.png)",
        "## Why the natural benchmark stalled",
        "Of 120 marked ridges on the fresh roofs, 36 had no aligned incoming model ridge. For the aligned incoming ridges, the audit found 60 drawn tips more than 0.50 m short along the ridge direction. Twenty-nine were within 2.20 m of tree-coloured pixels in the projected path. Only four of those 29 had a candidate within 0.50 m of the surveyed end. The 25 others need a better proposed end. The two false ridge extensions also show why the incoming line needs independent verification before it can be lengthened. These figures are a post-evaluation diagnosis.",
        "## Training and use",
        f"The geometry model learned from {train['candidates']:,} candidate ends on {len(train['roofs']):,} contributing roofs. Separate heads estimate whether the ridge continues and where it should land. They measure the exposed shoulders, alignment of other eaves and the roof material inside and outside each proposed end. A second model trained from scratch for {photo['epochs']} epochs on {photo['photos']:,} photographed roof views from {photo['roofs']} roofs, including {photo['pairs']:,} matched stop and continuation pairs. It sees the opposite ridge end and the full wing. The 261 development roofs selected the decision rules. Training and development were separated from each other and from the survey test roofs by roof, source-image hash and survey cell. Greenville was a known review example. The 174 fresh survey drawings were locked before scoring.",
        "The checkpoint is available for review. The native comparison does not support making it the default. The existing Fieldwork proposal already contains the Greenville geometry. No human edits were changed.",
        "This command reproduces the registered Greenville drawing in the project ML environment.",
        "```sh\npython -m scripts.ml.training.evaluate_canopy_endpoint_selection predict 4fa078ff5ac6a8d4\n```",
        "For another native image, provide its eave ring, holes, metres per pixel and upstream fold lines in their original pixel coordinates. The command returns the revised ridge ends and their evidence.",
        "```sh\npython -m scripts.ml.predict_canopy_ridge aerial.png geometry.json\n```",
        "[Per-roof scores](per-roof.csv) · [Natural endpoint audit](unaltered-endpoint-audit.json) · [Six rechecks](six-genuine-stops.json) · [Training evidence](training.json) · [Wide-view model](whole-wing-photo.json) · [Sealed comparison](seal.json)",
    ]
    if len(audit["geometryChanges"]) != 2:
        raise ValueError("Natural examples changed")
    (out / "README.md").write_text("\n\n".join(p) + "\n")


def archive():
    out = roofs.OUT
    parent = roofs.PARENT
    ml = Path(__file__).resolve().parents[1]
    paths = {
        p.relative_to(out).as_posix(): p
        for p in out.rglob("*")
        if p.is_file() and p.name != "run.json"
    }
    names = (
        "canopy_endpoint_roofs",
        "learn_canopy_endpoints",
        "select_canopy_endpoint",
        "unaltered_canopy_roofs",
        "canopy_wing_photos",
        "check_canopy_wing",
        "evaluate_canopy_endpoint_selection",
        "audit_canopy_endpoint_selection",
        "report_canopy_endpoints",
    )
    paths.update({"recipe/" + n + ".py": ml / "training" / (n + ".py") for n in names})
    for file in (
        ml / "predict_canopy_ridge.py",
        ml / "vicmap_canopy_endpoint.py",
        ml / "tests/test_vicmap_canopy_endpoint.py",
    ):
        paths["recipe/" + file.name] = file
    manifest = dict(
        schema=1,
        series="vicmap-canopy-endpoint-selection",
        parent=parent.name,
        parentManifest=test.learn.prior.sha(parent / "manifest.json"),
        files={k: test.learn.prior.sha(v) for k, v in paths.items()},
    )
    uid = roofs.cases.corpus.digest(encoded(manifest))[:16]
    manifest["run"] = uid
    dest = parent.parent / uid
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as t:
            stage = Path(t) / "archive"
            stage.mkdir()
            for k, v in paths.items():
                where = stage / k
                where.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(v, where)
            (stage / "manifest.json").write_bytes(encoded(manifest))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(manifest) or any(
        test.learn.prior.sha(dest / k) != h for k, h in manifest["files"].items()
    ):
        raise ValueError("Archive readback differs from the frozen result")
    roofs.old.corpus.save(out / "run.json", manifest)
    print("Verified", uid, flush=True)


if __name__ == "__main__":
    six_stops()
    native_examples()
    report()
    archive()
