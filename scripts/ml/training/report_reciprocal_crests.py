"""Describe held-out reciprocal results, including regressions and disputed photographic stops."""

from collections import Counter

import numpy as np
from matplotlib import pyplot as plt

from . import evaluate_reciprocal_crests as measure
from . import report_ridge_selection as plots

old, data, cases, OUT = measure.old, measure.data, measure.cases, measure.OUT


def comparison(root):
    return old.read(OUT / root / "scores.json")


def roof_figure():
    panel = "confirmation"
    rows = data.records(panel)
    stats = old.read(OUT / panel / "per-pair.json")
    draws = list(old.corpus.records(OUT / panel / "drawings.jsonl"))
    changed = [
        i
        for i, r in enumerate(stats)
        if r["marks"]
        and (
            abs(r["after"]["coveredM"] - r["before"]["coveredM"]) > 0.02
            or abs(r["after"]["unsupportedM"] - r["before"]["unsupportedM"]) > 0.02
        )
    ]
    if not changed:
        changed = [i for i, r in enumerate(stats) if r["marks"]]

    def benefit(i):
        r = stats[i]
        return (
            r["after"]["coveredM"]
            - r["before"]["coveredM"]
            - r["after"]["unsupportedM"]
            + r["before"]["unsupportedM"]
        )

    strongest = max(changed, key=benefit)
    other = min([i for i in changed if i != strongest] or changed, key=benefit)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), layout="constrained", facecolor="#faf9f5")
    for n, idx in enumerate((strongest, other)):
        r = rows[idx]
        s = stats[idx]
        d = draws[idx]
        raw = cases.image(r)
        xy = np.concatenate([np.array(r[k]["ring"]) for k in ("sourceEave", "peerEave")])
        lo, hi = xy.min(0) - 12, xy.max(0) + 12
        for j, name in enumerate(("survey", "before", "after")):
            ax = axes[n, j]
            plots.layout(ax, raw)
            for k in ("sourceEave", "peerEave"):
                plots.line(ax, r[k]["ring"], "#f1c56d", ":", 0.75)
            if name == "survey":
                for mark in s["marks"]:
                    plots.line(ax, mark["near"], "#fff3d9", width=1.6)
                    plots.line(ax, mark["far"], "#16edc6", width=2.2)
                sub = r["source"][3:11] + "  ·  " + str(len(s["marks"])) + " surveyed"
            else:
                for k, (q, own) in enumerate(
                    zip(d[name]["lines"], d[name]["ownedSource"], strict=True)
                ):
                    plots.line(ax, own, "#fff3d9", width=1.6)
                    plots.line(
                        ax,
                        q["points"],
                        "#f78064" if k in s[name]["falseIndices"] else "#16edc6",
                        width=2.1,
                    )
                sub = f"{s[name]['coveredM']:.2f} m covered   ·   {s[name]['unsupportedM']:.2f} m unsupported"
            ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]))
            if n == 0:
                ax.set_title(
                    ("Survey reference", "Earlier model", "Two-direction model")[j],
                    loc="left",
                    fontsize=12,
                    weight="bold",
                )
            ax.text(0, -0.015, sub, transform=ax.transAxes, fontsize=8, va="top")
    fig.suptitle(
        "Two adjoining pairs from the 55-pair confirmation test",
        fontsize=14,
        weight="bold",
        x=0.015,
        ha="left",
    )
    fig.supxlabel(
        "The rows show the largest and smallest changes in covered metres minus unsupported metres among changed, labelled roofs.",
        fontsize=8,
    )
    fig.savefig(OUT / "confirmation-comparison.png", dpi=150, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def flagged():
    earlier = old.read(data.earlier.OUT / "offset/recheck.json")
    rows = old.read(OUT / "offset/per-pair.json")
    i = next(
        i
        for i, s in enumerate(rows)
        if s["source"] == earlier["source"] and s["peer"] == earlier["peer"]
    )
    draw = list(old.corpus.records(OUT / "offset/drawings.jsonl"))[i]
    g = earlier["g"]
    target = np.array(rows[i]["marks"][0]["far"]) * g
    v = measure.model.geo.unit(target[1] - target[0])
    n = measure.model.geo.normal(v)
    photo = earlier["photographs"]["primary"]
    parsed = {}
    for arm in ("before", "after"):
        links = draw[arm]["lines"]
        choices = []
        for q in links:
            p = np.array(q["points"]) * g
            choices.append(
                dict(
                    lengthM=float(np.linalg.norm(p[1] - p[0])),
                    sideOffsetM=((p - target) @ n).tolist(),
                    shortByM=float((target[1] - p[1]) @ v),
                    distanceToPhotographedForkM=float(
                        np.linalg.norm(p[1] - np.array(photo["points"]) * g)
                    ),
                    points=q["points"],
                )
            )
        parsed[arm] = dict(
            misses=rows[i][arm]["misses"], false=rows[i][arm]["false"], paths=choices
        )
    plane = old.read(data.earlier.OUT / "plane-recheck.json")
    d = next(iter(old.corpus.records(OUT / "plane/drawings.jsonl")))
    check = old.read(data.earlier.PARENT / "flagged-join.json")
    tgt = np.array(check["fits"]["peer"]["nativePoints"]) * g
    plane_measured = {}
    for arm in ("before", "after"):
        vals = []
        for path in d[arm]["lines"]:
            arr = np.array(path["points"]) * g
            vals.append(
                min((np.linalg.norm(z - tgt, axis=1).tolist() for z in (arr, arr[::-1])), key=max)
            )
        plane_measured[arm] = vals
    out = dict(
        source=earlier["source"],
        surveyLengthM=earlier["surveyLengthM"],
        photographs=earlier["photographs"],
        drawings=parsed,
        plane=dict(
            source=plane["source"],
            lengthM=plane["surveyLengthM"],
            endpointErrorsM=plane_measured,
            official=comparison("plane")["totals"],
        ),
    )
    old.corpus.save(OUT / "flagged-joins.json", out)
    return out


def write():
    f = flagged()
    roof_figure()
    related = comparison("review")
    fresh = comparison("confirmation")
    train = old.read(OUT / "weights.json")
    lines = [
        "## Tracing independently from both buildings",
        f"A second selector traced each pair in both directions, then compared the shared contact, bearing and supported end on each side. Its three heads learned from {train['sampledPaths']:,} sampled alternatives on {train['pairs']} separate fitting pairs. The operating point was chosen on 266 other pairs. The first 95-pair group had already been scored before this change. The independent confirmation used {fresh['pairs']} additional roof pairs on native 10 cm imagery in tile {', '.join(fresh['tiles'])}. [Fitted weights](reciprocal/weights.json) · [Development results](reciprocal/operating-point.json) · [Untouched confirmation roofs](reciprocal/confirmation-roofs.json)",
        "| Population | Drawing | Missed crossings | False joins | Surveyed length covered | Unsupported length | At least 90% complete |\n|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, title in (
        ("confirmation", "Untouched confirmation"),
        ("fresh", "First test, rechecked"),
        ("review", "First review"),
        ("offset", "Second review"),
    ):
        s = comparison(name)
        for k, label in (("before", "Earlier"), ("after", "Two directions")):
            v = s["totals"][k]
            lines[-1] += (
                f"\n| {title}, {s['pairs']} pairs | {label} | {v['misses']} / {v['eligible']} | {v['false']} | {v['coveredM']:.2f} / {v['markedM']:.2f} m ({v['coveredM'] / v['markedM']:.1%}) | {v['unsupportedM']:.2f} m | {v['full']} |"
            )
    h = related["changes"]
    lines.append(
        f"The earlier checkpoint drew {h['oldMatchedBefore']} out of the original 31 candidate-present misses. The reciprocal model draws {h['oldMatchedAfter']}. Of the 23 still skipped, it recovers {h['skippedRecovered']}, with {h['skippedConnected']} connected on both buildings. [Historical cases](reciprocal/review/per-pair.json) · [Fresh confirmation by roof](reciprocal/confirmation/per-pair.json)"
    )
    reasons = Counter(r["outcome"] for r in old.read(OUT / "skipped-decisions.json"))
    lines.append(
        f"The final drawing threshold rejected a matching two-direction route on {reasons['reciprocal route below final threshold']} of those roofs. On {reasons['no retained two-direction match']} further cases the individual directions contained matches but the shortlist had already dropped a compatible combination. [All 23 candidate decisions and probabilities](reciprocal/skipped-decisions.json)"
    )
    lines.append(
        "![Two survey comparisons on original photos from the untouched set](reciprocal/confirmation-comparison.png)"
    )
    same = f["drawings"]["before"]["paths"] == f["drawings"]["after"]["paths"]
    for arm in ("before",) if same else ("before", "after"):
        p = f["drawings"][arm]["paths"]
        if p:
            p = p[0]
            reading = (
                "both models draw"
                if same
                else (
                    "the earlier model draws" if arm == "before" else "the reciprocal model draws"
                )
            )
            lines.append(
                f"At 15F8A3F0, {reading} a {p['lengthM']:.2f} m line. It lies {abs(p['sideOffsetM'][0]):.2f} m to the side of the survey crest at the shared wall. It ends {abs(p['shortByM']):.2f} m {'short of' if p['shortByM'] >= 0 else 'beyond'} the survey tip and {p['distanceToPhotographedForkM']:.2f} m from the three-face junction detected in the 2024 photograph."
            )
        else:
            lines.append(
                f"On the flagged 15F8A3F0 pair the {arm} drawing contains no cross-boundary ridge."
            )
    lines.append(
        f"The St Gallen plane intersection still measures {f['plane']['lengthM']:.2f} m. The earlier and reciprocal models respectively draw {len(f['plane']['endpointErrorsM']['before'])} and {len(f['plane']['endpointErrorsM']['after'])} continuation on that pair. [Both disputed joins](reciprocal/flagged-joins.json)"
    )
    lines.append(
        "The local command `--reciprocal-ridges --second-aerial FILE` reproduces the confirmation setting with two same-window original photographs. Each invocation returns a source drawing and owned continuations."
    )
    return "\n\n".join(lines) + "\n"
