"""Report retained ridge length, parallel conflicts and the remaining valley training cases."""

import json

import numpy as np
from PIL import Image, ImageDraw

from . import confirm_wing_guard as run
from . import queue_wing_reviews as local_queue
from .prepare_parallel_folds import saved
from .report_roof_structure import font as report_font

OUT = run.OUT


def endpoint_example(roofs):
    options = [
        (roof, pair)
        for roof in roofs
        for pair in roof["pairs"]
        if not pair["matchingProposals"]
        and pair["otherEndpointGapM"] >= 2
        and np.linalg.norm(np.diff(pair["surveyedValley"], axis=0)) * roof["metresPerPixel"] >= 6
    ]
    typical = np.median([pair["otherEndpointGapM"] for _, pair in options])
    roof, pair = min(options, key=lambda row: abs(row[1]["otherEndpointGapM"] - typical))
    sources = run.trial.prior.data.labels.crests
    tile = roof["tile"]
    folder, spec = sources.bern_sets()[tile]
    _, photo, outline, g, _, _ = next(
        r for r in sources.registered_roofs(folder, tile, spec) if r[0] == roof["id"]
    )
    if run.trial.old.data.cases.data.input_hash(photo, outline, g) != roof["inputHash"]:
        raise ValueError("Training example does not match the registered aerial")
    width, height = 285, 212
    left, top, right, bottom = outline.bounds
    step = max((right - left + 14) / width, (bottom - top + 14) / height)
    origin = np.array([left + right - width * step, top + bottom - height * step]) / 2
    original = photo.transform(
        (width, height),
        Image.Transform.AFFINE,
        (step, 0, origin[0], 0, step, origin[1]),
        resample=Image.Resampling.BICUBIC,
    ).convert("RGB")
    sheet = Image.new("RGB", (3 * width, height + 36), "#f7f6f0")
    title = ImageDraw.Draw(sheet)
    for j, (caption, label, color) in enumerate(
        (
            ("Training aerial", None, None),
            ("Model proposal", "competingProposal", "#ffb956"),
            ("Surveyed valley", "surveyedValley", "#75f8ce"),
        )
    ):
        view = original.copy()
        if label:
            points = [tuple(x) for x in (np.asarray(pair[label]) - origin) / step]
            pen = ImageDraw.Draw(view)
            pen.line(points, fill="#193a38", width=5)
            pen.line(points, fill=color, width=2)
            for x, y in points:
                pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline="#193a38")
        title.text((j * width + 9, 8), caption, fill="#193a38", font=report_font(17, bold=True))
        sheet.paste(view, (j * width, 36))
    sheet.save(OUT / "valley-endpoints.jpg", quality=93)
    return pair


def example(data):
    totals = run.draws()
    refs = json.loads((run.last.OUT / "examples.json").read_bytes())
    wrong = next(r["uid"] for r in refs if "valley" in r["competingReferenceMatches"])
    gained = max(
        (
            r
            for r in data
            if r["panel"] == "new"
            and r["v33.2"]["ridge"]["matched"] > r["v32.1"]["ridge"]["matched"]
        ),
        key=lambda r: r["v33.2"]["ridge"]["coveredM"] - r["v32.1"]["ridge"]["coveredM"],
        default=None,
    )
    pairs = (
        [(gained["id"], "Recovered ridge on the new survey", "v32.1", "ridge")] if gained else []
    ) + [(wrong, "Adjacent lines on the earlier survey", "v33.1", "valley")]
    W, H = 320, 232
    sheet = Image.new("RGB", (3 * W, len(pairs) * (H + 65) + 15), "#f7f6f0")
    text = ImageDraw.Draw(sheet)
    font = report_font(15)
    bold = report_font(19, bold=True)
    chosen = []
    for i, (uid, title, earlier, kind) in enumerate(pairs):
        r = totals[uid]
        folder, manifest = (
            (run.DATA, run.MANIFEST) if r["panel"] == "new" else (run.last.DATA, run.last.MANIFEST)
        )
        spec = run.trial.old.read(manifest)["tiles"][r["tile"]]
        _, im, roof, g, shift, tri = next(
            x
            for x in run.trial.prior.data.labels.crests.registered_roofs(folder, r["tile"], spec)
            if x[0] == uid
        )
        ground = run.trial.prior.data.labels.swiss_lines(tri, g, shift)
        y = i * (H + 65)
        text.text((10, y + 5), title, font=bold, fill="#16362c")
        for j, label in enumerate(
            (
                earlier + " automatic ridges",
                "v33.2 automatic ridges",
                "Surveyed " + kind + "s",
            )
        ):
            text.text((10 + j * W, y + 30), label, font=font, fill="#29483a")
        x0, y0, x1, y1 = roof.bounds
        step = max((x1 - x0 + 12) / W, (y1 - y0 + 12) / H)
        origin = np.array([(x0 + x1 - step * W) / 2, (y0 + y1 - step * H) / 2])
        oldids = {q["id"] for q in r["v32.1"]["lines"]}
        for j, v in enumerate((earlier, "v33.2", "survey")):
            view = im.transform(
                (W, H),
                Image.Transform.AFFINE,
                (step, 0, origin[0], 0, step, origin[1]),
                resample=Image.Resampling.BICUBIC,
            ).convert("RGB")
            draw = ImageDraw.Draw(view)
            lines = (
                [q for q in r[v]["lines"] if q["kind"] == "ridge"]
                if j < 2
                else [{"points": q} for q in ground[kind]]
            )
            for q in lines:
                coords = [tuple(z) for z in (np.asarray(q["points"]) - origin) / step]
                color = (
                    ("#ffd2f0" if kind == "valley" else "#fff3d4")
                    if j == 2
                    else "#ffb542"
                    if q["id"] not in oldids
                    else "#66ecbe"
                )
                draw.line(coords, fill="#203b32", width=4)
                draw.line(coords, fill=color, width=2)
            sheet.paste(view, (j * W, y + 54))
        if kind == "valley":
            disputed = [
                q for q in r["v33.2"]["wingReview"] if q["source"] == "checkAdjacentCrestOrValley"
            ]
            index = {a for a, _ in run.trial.compare("valley", ground["valley"], disputed, g)}
            covered = {
                a
                for a, _ in run.trial.compare(
                    "valley",
                    ground["valley"],
                    [q for q in r["v33.2"]["lines"] if q["kind"] == "valley"],
                    g,
                )
            }
            chosen.append(
                dict(
                    id=uid,
                    kind=kind,
                    disputedLengthM=round(
                        float(np.linalg.norm(np.diff(disputed[0]["points"], axis=0)) * g), 2
                    ),
                    surveyMatches=len(index),
                    drawnAsValley=len(index & covered),
                )
            )
    sheet.save(OUT / "ridge-and-valley.jpg", quality=94)
    return chosen


def publish():
    stats = run.trial.old.read(OUT / "results.json")["panels"]
    type_check = run.trial.old.read(OUT / "polarity-test.json")
    proposal_check = run.trial.old.read(OUT / "polarity-proposal-results.json")["panels"]
    training = run.trial.old.read(OUT / "valley-endpoint-training.json")
    training_pairs = training["counts"]
    shown = endpoint_example(training["roofs"])
    rows = saved(OUT / "per-roof.json.gz")
    cases = example(rows)
    human = run.trial.old.read(run.trial.OUT / "results.json")["panels"]["human Mooroolbark"]
    checked = 0
    for uid, im, roof, g in run.trial.prior.frames(("human", "Mooroolbark", "")):
        base = run.trial.drawings()["human", "Mooroolbark", uid]["v32.1"]
        out = run.model.predict(im, roof, g)
        if any(out[k] != base[k] for k in ("apexes", "lines", "roofFaces")):
            raise ValueError("Local automatic geometry differs; grade new graphs before reporting")
        checked += 1
    if checked != human["roofs"]:
        raise ValueError("Missing local drawing")
    across = run.trial.old.read(run.trial.OUT / "29-cambridge-ridge.json")
    cases.append(dict(id="37ff5c02f77869d5", source="Mooroolbark", **across))
    run.atomic_json(OUT / "diagnostic-cases.json", cases)
    new = stats["new"]
    earlier = stats["previous"]
    document = [
        "# Whole-wing ridge and valley comparison",
        "",
        f"The model now checks for two separately visible crests before adding a ridge beside an existing one. We tested the change on {new['roofs']} unseen roofs on Swiss survey sheet 1167-13. The earlier {earlier['roofs']} roofs were replayed after they revealed the parallel-line issue. The six signed Mooroolbark drawings were rerun from the source aerials.",
        "",
        "## Automatic drawings",
        "",
        "The primary comparison reads v32.1 → v33.2. False means a contradicted line on the available reference. The complete Swiss surveys also count extra roof faces. The distance tolerance is 0.5 m, the angle tolerance is 10°, and at least half of each fold must agree in both directions. Covered length also credits partial traces. A face match requires 50% intersection over union.",
        "",
        "| Roof sample | Feature | Marks | Misses | Confirmed false or extra | Reference length covered |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, block, versions in [
        (f"New survey ({new['roofs']})", new, ("v32.1", "v33.2")),
        (f"Earlier survey ({earlier['roofs']})", earlier, ("v32.1", "v33.2")),
        ("Mooroolbark human edits (6)", human, ("v32.1", "v32.1")),
    ]:
        for k in ("ridge", "valley", "hip", "apex", "faces"):
            a, b = [block[v][k] for v in versions]
            wrong = "extra" if k == "faces" else "contradicted"
            bad = f"{a[wrong]} → {b[wrong]}" if a.get(wrong) is not None else "ungraded"
            length = (
                f"{a['coveredM']:.1f} → {b['coveredM']:.1f} / {a['markedM']:.1f} m"
                if "coveredM" in a
                else "—"
            )
            document.append(
                f"| {name} | {k} | {a['marked']} | {a['missed']} → {b['missed']} | {bad} | {length} |"
            )
    document += [
        "",
        "Five local drawings are partial. Eight further local valley predictions have no confirmed human verdict. The 19 local apex references are shared ridge and hip junctions. On the new survey, complete diagrams matched on "
        + str(new["v32.1"]["complete"])
        + " → "
        + str(new["v33.2"]["complete"])
        + " roofs. On the "
        + str(new["v33.2"]["valleyRoofs"])
        + " roofs with surveyed valleys, "
        + str(new["v33.2"]["completeWithValleys"])
        + " diagrams had every face, line and apex correct.",
        "",
        "## Why the parallel check matters",
        "",
        "![Automatic drawings beside survey ridges and a surveyed valley](ridge-and-valley.jpg)",
        "",
        "Amber marks the additional automatic ridge, green the earlier ridge, and the right column shows independent surveyed geometry. One 29.11 m addition on the earlier sheet coincided with a surveyed valley. The parallel check moves that candidate to review. It also withholds a 24.37 m true ridge that runs close to an earlier misplaced line. That roof needs one correctly placed crest. On the new sheet the check removes one extra ridge and retains the same ridge length as v33.1.",
        "",
        "## Mooroolbark",
        "",
        f"At 29 Cambridge Road the signed ridge is {across['humanLengthM']:.1f} m long. The automatic drawing covers {across['v33']['lengthCoveredM']:.1f} m. The model-ranked review options cover {across['review']['lengthCoveredM']:.1f} m without passing the endpoint tolerance. Comparing all {across['geometricCandidate']['fullSpanAlternatives']} full-span alternatives with the human edit identified one covering {across['geometricCandidate']['lengthCoveredM']:.1f} m.",
        "",
        "[Open 29 Cambridge Road](http://127.0.0.1:3008/scenes?scene=house-30286&object=37ff5c02f77869d5&layer=model&valleys=wingguard&frame=all&lots=all&status=all) · [Ridge endpoint comparison](../roof-wing-axes-v33/29-cambridge.jpg)",
        "",
        "At 24 Cambridge Road the top suggested valley matches a missed human branch. Across the six signed drawings the shortlist matched one additional valley in 18 suggestions. The automatic drawing finds 10 of 22 marked valleys. [Open the 24 Cambridge review overlay](http://127.0.0.1:3008/scenes?scene=house-30296&object=0ead4a2d63f58042&layer=model&valleys=wingguard&crestReview=1&frame=all&lots=all&status=all)",
        "",
        "## Fieldwork training batch",
        "",
        "The eight item-level agent assessments record crop coordinates and a question about the proposed internal crease. The source pixels were verified against each original aerial. Human reviewers can trace both ends, identify another feature or leave the line unresolved. These checks await human decisions before use as training labels.",
        "",
        "| Address | Review finding |",
        "|---|---|",
    ]
    reviews = run.trial.old.read(local_queue.OUT / "fieldwork-valley-reviews.json")["items"]
    for r in reviews:
        document.append(f"| [{r['address']}]({r['fieldwork']}) | {r['finding'].capitalize()} |")
    types = type_check["totals"]
    document += [
        "",
        "## Can the model place a valley automatically?",
        "",
        "A separate model learns how the aerial changes on each side of a possible fold. It trained on 2,015 roofs, with 344 separate roofs for calibration. Its first test supplied the surveyed endpoints and asked it to identify the fold type. Its second test hid the internal survey lines and asked it to select at most one extra valley per roof from the automatic proposals. Both used the same frozen weights.",
        "",
        f"On {type_check['roofs']} separately reserved buildings from the same Swiss survey area, the first test identified {types['matched']} of {types['valleys']} valleys of at least four metres and called {types['falseValleys']} of {types['otherFolds']} other folds valleys. One further reserved property had a multipart footprint outside the supported geometry. The automatic test below includes all marked lengths and scores actual placement.",
        "",
        "| Automatic valley trial against v33.2 | Marked | Misses | Confirmed false | Unresolved | Marked length covered |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, block in proposal_check.items():
        a, b = block["before"], block["after"]
        document.append(
            f"| {key} ({block['roofs']}) | {a['marked']} | {a['missed']} → {b['missed']} | "
            f"{a['confirmedFalsePositives']} → {b['confirmedFalsePositives']} | {a['unresolved']} → {b['unresolved']} | "
            f"{a['matchedM']:.1f} → {b['matchedM']:.1f} / {a['markedM']:.1f} m |"
        )
    document += [
        "",
        "The automatic trial recovered zero additional valleys in either area and stays experimental.",
        "",
        f"The training pack now has {training_pairs['pairs']} pairs from {training_pairs['roofs']} separate Swiss training roofs. Each pairs a surveyed valley with an actual incorrect proposal that starts within 0.75 m of the same endpoint and ends at least 1 m away from the marked destination. For {training_pairs['noMatchingProposal']} of these valleys the candidate generator did not offer any matching line. The pack includes native image coordinates for both ends. The next fit should predict the opposite endpoint and score whether the roof slopes towards the line from both sides. Evaluate how often the resulting segments close the correct roof faces on fresh roofs.",
        "",
        "![Original Swiss training aerial, misplaced model proposal and surveyed valley](valley-endpoints.jpg)",
        "",
        f"On this training roof the proposal starts {shown['nearEndpointGapM']:.1f} m from the surveyed corner and finishes {shown['otherEndpointGapM']:.1f} m from the other endpoint. It illustrates one of the cases where no proposal matched the valley. [Training pairs with surveyed endpoints](valley-endpoint-training.json)",
        "",
        "[Fixed weights and calibration](polarity-fit.json) · [Test with surveyed endpoints](polarity-test.json) · [Automatic placement test](polarity-proposal-results.json)",
        "",
        "[Per-roof results](per-roof.csv) · [Sealed evaluation](drawing-seal.json) · [Registered survey sources](bern.json) · [Earlier 194-roof confirmation](../roof-wing-ridges-v33.1/README.md) · [Independent Christchurch and signed Mooroolbark comparisons](../roof-wing-axes-v33/README.md) · [Verified Fieldwork reviews](../roof-wing-axes-v33/fieldwork-valley-reviews.json)",
        "",
        "To reproduce the ridge comparison with the registered sources, run the reserve, seal and score stages of `scripts.ml.training.confirm_wing_guard`. The valley trials use `scripts.ml.training.train_fold_polarity` and `scripts.ml.training.evaluate_fold_polarity`. Rebuild the training pairs with `scripts.ml.training.prepare_valley_endpoint_pairs`, then render this report with `scripts.ml.training.report_wing_guard`.",
    ]
    (OUT / "README.md").write_text("\n".join(document) + "\n")


if __name__ == "__main__":
    publish()
