"""Package native Vicmap evidence, learned weights, benchmark results and a visual comparison."""

import json
import shutil
import tempfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import evaluate_vicmap_fold_recovery as ev
from . import learn_vicmap_crossings as crossing
from . import mooroolbark_vicmap_corpus as corpus
from . import recover_skipped_vicmap_folds as recover
from . import train_vicmap_fold_field as train
from . import train_vicmap_junction_folds as old
from .fieldwork_native_fold_check import OUT, WORK
from .notched_surface_corpus import encoded
from .report_vicmap_long_folds import NAMES

LABELS = dict(
    zip(
        ev.ARMS,
        (
            "Swiss baseline",
            "Previous Vicmap",
            "Pixel model alone",
            "Pixel model, conservative",
            "Swiss + learned recovery",
            "Swiss + conservative recovery",
            "Previous Vicmap + learned additions",
            "Learned crossing decisions",
            "Conservative crossing decisions",
            "Vicmap review drawing",
            "Bounded review drawing",
        ),
        strict=True,
    )
)
GROUPS = {
    "human": "Six Mooroolbark roofs with human edits",
    "added-check": "Two fresh Mooroolbark roofs with partial native AI checks",
    "check": "Two earlier held-out Mooroolbark roofs with partial AI checks",
    "ch-check": "67 fully surveyed Swiss roofs",
}


def read(name):
    return json.loads((OUT / name).read_bytes())


def native_diagnostics():
    """Identify whether a native reference has a correctly typed candidate that scored high enough."""
    receipt = read("fieldwork.json")
    a = recover.load(WORK / "additions" / "check" / (receipt["roofId"] + ".npz"))
    if str(a["chip"]) != receipt["sourceSha256"] or len(a["truth"]):
        raise ValueError(
            "Native candidate audit received different imagery or annotated predictions"
        )
    g, paths = float(a["g"]), a["paths"]
    p, extent, _ = recover.predicted(a["x"], a["surface"], OUT / "addition-weights.npz")
    kind = np.argmax(p[:, 1:], axis=1)
    lengths = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
    score = (
        p[np.arange(len(paths)), kind + 1]
        * (0.5 + 0.5 * np.clip(extent, 0, 1))
        * (1 + 0.25 * np.minimum(lengths, 14) / 14)
    )
    card = read("addition-policy.json")
    policy = card["options"][card["selected"]]
    count_original = len(json.loads(str(a["prior"])))
    details = []
    for mark in receipt["lines"]:
        target = (np.asarray(mark["points"]) * g).tolist()
        hits = [
            i
            for i in range(count_original, len(paths))
            if ev.line_match_pairs([target], [(paths[i] * g).tolist()])
        ]
        typed = [i for i in hits if recover.model.KINDS[kind[i]] == mark["kind"]]
        strongest = max(typed, key=lambda i: score[i]) if typed else None
        details.append(
            dict(
                id=mark["id"],
                geometryMatches=len(hits),
                correctlyTyped=len(typed),
                aboveThreshold=sum(score[i] >= policy["add"] for i in typed).item() if typed else 0,
                bestTypedScore=round(float(score[strongest]), 3) if strongest is not None else None,
                bestTypedPoints=paths[strongest].tolist() if strongest is not None else None,
            )
        )
    corpus.save(
        OUT / "native-candidate-check.json",
        dict(threshold=policy["add"], drawnIn="native-comparison.json", lines=details),
    )


def skipped_diagnostics():
    refs = {r["id"]: r for r in corpus.records(old.parent("held-out-human-marks.jsonl"))}
    focus = {
        (r["id"], r["mark"]): r for r in read("cohorts.json")["records"] if r["group"] == "long"
    }
    out = []
    with np.load(OUT / "crossing-weights.npz") as raw:
        weights = dict(raw)
    for role, roof in train.prepared()["check"]:
        if role != "human":
            continue
        uid = roof["id"]
        g = roof["g"]
        q = crossing.prepared(("check", role, roof))
        truth = ev.human_refs(roof, refs[uid])
        ls = [a["line"] for a in q["choices"]]
        states = ev.annotated(truth, ls, g)
        scores = crossing.margins(q["choices"], weights)
        for i, s in states.items():
            if (uid, i) not in focus:
                continue
            candidate = next(
                (
                    j
                    for j, x in enumerate(ls)
                    if x["kind"] == truth[i]["kind"] and x["points"] == s["drawn"]
                ),
                None,
            )
            clash = q["choices"][candidate]["clash"] if candidate is not None else -1
            out.append(
                dict(
                    address=NAMES[uid],
                    id=uid,
                    mark=i,
                    kind=truth[i]["kind"],
                    rawStage=focus[uid, i]["models"]["review"]["state"],
                    typedShortlistMatch=s["matched"],
                    competingKind=q["base"][clash]["kind"] if clash >= 0 else None,
                    editConfidence=round(float(scores[candidate]), 4)
                    if candidate is not None
                    else None,
                )
            )
    corpus.save(
        OUT / "long-line-decisions.json",
        dict(
            marks=len(out),
            matchedOnTypedShortlist=sum(m["typedShortlistMatch"] for m in out),
            lines=out,
        ),
    )


def figure():
    receipt = read("fieldwork.json")
    uid = receipt["roofId"]
    roster = {r["id"]: r for _, r in train.prepared()["check"]}
    pairs = {
        (r["id"], r["arm"]): r["lines"]
        for filename in (
            "drawings.jsonl",
            "addition-drawings.jsonl",
            "carry-drawings.jsonl",
            "crossing-drawings.jsonl",
            "review-drawings.jsonl",
        )
        for r in corpus.records(OUT / filename)
    }
    data = read("cohorts.json")["records"]
    choices = [r for r in data if r["group"] == "long"]
    # Use a recovered example if available. Ties go to the largest marked span.
    best = max(
        choices,
        key=lambda m: (
            m["models"]["review"]["matched"],
            m["models"]["crossing"]["matched"],
            m["models"]["local-recovery"]["matched"],
            m["models"]["recovery"]["matched"],
            m["models"]["field"]["matched"],
            m["lengthM"],
        ),
    )
    arm = next(
        (
            a
            for a in ("review", "crossing", "local-recovery", "recovery", "field")
            if best["models"][a]["matched"]
        ),
        "local-recovery",
    )
    rid = best["id"]
    refs = next(
        r for r in corpus.records(old.parent("held-out-human-marks.jsonl")) if r["id"] == rid
    )
    mark = ev.human_refs(roster[rid], refs)[best["mark"]]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.3))
    fig.patch.set_facecolor("#faf9f5")
    colors = dict(ridge="#22ead5", valley="#ff9d5f", hip="#bda9ff")

    def panel(ax, roofid, lines, title):
        im, roof, _ = train.photo_roof("human", roster[roofid])
        ax.imshow(im, interpolation="nearest")
        x0, y0, x1, y1 = roof.bounds
        ax.set_xlim(max(0, x0 - 8), min(im.width, x1 + 8))
        ax.set_ylim(min(im.height, y1 + 8), max(0, y0 - 8))
        for line in lines:
            pts = np.asarray(line["points"])
            pattern = "--" if line.get("decision") == "uncertain" else "-"
            ax.plot(*pts.T, pattern, color="#132626", linewidth=3, alpha=0.85)
            ax.plot(*pts.T, pattern, color=colors[line["kind"]], linewidth=1.5)
        ax.set_title(title, loc="left", fontsize=11, pad=6)
        ax.axis("off")

    panel(axes[0, 0], uid, receipt["lines"], "Native Vicmap · Fieldwork check")
    panel(axes[0, 1], uid, pairs[uid, "swiss"], "29 Cambridge · Swiss")
    panel(axes[0, 2], uid, pairs[uid, "review"], "29 Cambridge · review drawing")
    panel(axes[1, 0], rid, [mark], "Human edit · " + NAMES[rid])
    panel(axes[1, 1], rid, pairs[rid, "swiss"], "Swiss drawing")
    panel(axes[1, 2], rid, pairs[rid, arm], LABELS[arm])
    for ax in axes[1]:
        pts = np.asarray(mark["points"])
        ax.scatter(*pts.T, s=47, facecolors="none", edgecolors="#ffdc51", linewidths=1.5)
    fig.subplots_adjust(left=0.022, right=0.985, top=0.894, bottom=0.065, hspace=0.18, wspace=0.055)
    fig.text(
        0.027, 0.963, "Roof lines on native Vicmap", fontsize=19, weight="bold", color="#153335"
    )
    fig.text(
        0.028,
        0.921,
        "Ridge in turquoise    ·    Hip in lavender    ·    Valley in orange    ·    Dashed valley awaits human review",
        fontsize=10,
    )
    fig.text(
        0.028,
        0.021,
        "Gold rings locate the endpoints of the signed human edit in all three lower panels.",
        fontsize=10,
    )
    fig.savefig(OUT / "native-and-recovery.png", dpi=155)
    plt.close(fig)


def archive():
    files = {p.name: p for p in OUT.iterdir() if p.is_file() and p.name != "run.json"}
    for name in (
        "held-out-pool.jsonl",
        "addition-pool.jsonl",
        *[f"{head}-fold-{i}.npz" for head in ("rank", "add") for i in range(3)],
    ):
        files[name] = WORK / name
    project = Path("scripts/ml")
    sources = [
        *project.glob("vicmap_fold_*.py"),
        *(
            project / "training" / (n + ".py")
            for n in (
                "train_vicmap_fold_field",
                "rank_vicmap_fold_vectors",
                "vicmap_fold_replay",
                "fieldwork_native_fold_check",
                "recover_skipped_vicmap_folds",
                "learn_vicmap_crossings",
                "calibrate_vicmap_review_drawing",
                "merge_vicmap_fold_recovery",
                "predict_vicmap_fold_recovery",
                "evaluate_vicmap_fold_recovery",
                "report_vicmap_fold_recovery",
            )
        ),
    ]
    for p in sources:
        files["recipe/" + p.name] = p
    training_recipe = WORK / "fitted-trainer.py"
    if old.sha(training_recipe) != read("field-training.json")["trainer"]:
        raise ValueError("Unverified original dense training recipe")
    files["recipe/as-fitted/train_vicmap_fold_field.py"] = training_recipe
    for role in train.prepared().values():
        for k, r in role:
            if k.startswith("ch-"):
                continue
            path = corpus.WORK / "chips" / (r["id"] + ".png")
            if old.sha(path) != r["chipSha256"]:
                raise ValueError("Changed Vicmap photo")
            files["vicmap/" + path.name] = path
    hashes = {k: old.sha(p) for k, p in files.items()}
    data = dict(
        schema=1,
        series="vicmap-native-fold-recovery",
        parent=ev.PARENT.name,
        reference=old.sha(old.parent("held-out-human-marks.jsonl")),
        files=hashes,
    )
    uid = corpus.digest(encoded(data))[:16]
    data["run"] = uid
    dest = ev.PARENT.parent / uid
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "run"
            stage.mkdir()
            for k, p in files.items():
                target = stage / k
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
            (stage / "manifest.json").write_bytes(encoded(data))
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    if (dest / "manifest.json").read_bytes() != encoded(data) or any(
        old.sha(dest / k) != h for k, h in hashes.items()
    ):
        raise ValueError("Archived run differs from frozen evidence")
    corpus.save(OUT / "run.json", data)
    print("Verified", uid, len(files), "artifacts", flush=True)


if __name__ == "__main__":
    native_diagnostics()
    skipped_diagnostics()
    figure()
    archive()
