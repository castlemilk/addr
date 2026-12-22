"""Render the returned drawings and localize the remaining misses on the original 28 roofs."""

from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from .. import roof_terrace_relief as relief
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..roof_terrace_evidence import RoofImage
from . import terrace_samples as data
from .fit_terrace_relief import surface
from .local_terrace_trial import OUT, TARGET, WORK, jobs
from .report_terrace_routing import font
from .small_eave_returns import read, shell, write
from .terrace_step_reference import surveyed_steps


def errors(items):
    rows = []
    for _, f, r in items:
        im, peers = data.bank.aerial.photographs(f, r)
        roof = shell(r)
        g = r["g"]
        readers = [RoofImage(q, roof, g) for q in [im, *peers]]
        p, s, x = relief.observations(readers, roof, g, surface(r))
        ans = read(f / "answers.json")[r["id"]]
        truth = (surveyed_steps(np.array(ans["mesh"]), ans["pixelOrigin"], g) * g).tolist()
        drawn = read(WORK / "heights" / (r["id"] + ".json")).get("terraceSteps", [])
        rendered = [(np.array(v["points"]) * g).tolist() for v in drawn]
        matched = {i for i, _ in line_match_pairs(truth, rendered)}
        natural = (p * g).tolist()
        covers = {i for i, _ in line_match_pairs(truth, natural + rendered)}
        for i in range(len(truth)):
            rows.append(
                dict(
                    roof=r["id"],
                    ref=i,
                    lengthM=round(float(np.linalg.norm(np.subtract(*truth[i]))), 3),
                    state="drawn"
                    if i in matched
                    else "candidate"
                    if i in covers
                    else "no candidate",
                )
            )
    write(
        OUT / "remaining-steps.json",
        dict(counts=dict(Counter(q["state"] for q in rows)), steps=rows),
    )


def poly(draw, points, mapper, color, width):
    co = [tuple(map(float, p)) for p in mapper(np.asarray(points))]
    draw.line(co, fill="#15242a", width=width + 2, joint="curve")
    draw.line(co, fill=color, width=width, joint="curve")


def picture(job, dest, is_platform):
    _, folder, r = job
    im, _ = data.bank.aerial.photographs(folder, r)
    roof = shell(r)
    g = r["g"]
    a = read(folder / "answers.json")[r["id"]]
    gold = surveyed_steps(np.array(a["mesh"]), a["pixelOrigin"], g)
    before = read(WORK / "before" / (r["id"] + ".json"))
    after = read(WORK / "heights" / (r["id"] + ".json"))
    if is_platform:
        line = gold[np.argmin(np.linalg.norm(gold[:, 1] - gold[:, 0], axis=1))]
    else:
        old = [(np.asarray(v["points"]) * g).tolist() for v in before.get("terraceSteps", [])]
        new = [(np.asarray(v["points"]) * g).tolist() for v in after.get("terraceSteps", [])]
        old_matches = {i for i, _ in line_match_pairs((gold * g).tolist(), old)}
        new_matches = {i for i, _ in line_match_pairs((gold * g).tolist(), new)}
        line = gold[min(new_matches - old_matches)]
    lo, hi = np.floor(np.asarray(roof.bounds[:2]) - 11), np.ceil(np.asarray(roof.bounds[2:]) + 11)
    centre = line.mean(axis=0)
    span = max(63.0, np.ptp(line, axis=0).max() * 1.65)
    zoom0 = np.floor(centre - span * 0.5)
    zoom1 = np.ceil(centre + span * 0.5)
    W = 1130
    w = 255
    h = 245
    img = Image.new("RGB", (W, 396), "#f7f6ef")
    d = ImageDraw.Draw(img)
    title = "The 3.03 m platform edge" if is_platform else "A terrace step on a fresh mixed roof"
    d.text((22, 11), title, font=font(28, True), fill="#173b35")
    d.text(
        (23, 49),
        "Three-level roof  ·  independent Swiss test"
        if is_platform
        else "One matched boundary on a building with both flat and pitched sections",
        font=font(16),
        fill="#3b5350",
    )
    labels = ["Roof and detail area", "Previous drawing", "Revised drawing", "Surveyed steps"]
    for i, label in enumerate(labels):
        x0 = 22 + i * 278
        d.text((x0, 81), label, font=font(18, True), fill="#183d38")
        a0, a1 = (lo, hi) if i == 0 else (zoom0, zoom1)
        box_ = tuple(np.r_[a0, a1].astype(int))
        photo = im.crop(box_)
        k = min(w / photo.width, h / photo.height)
        size = (round(photo.width * k), round(photo.height * k))
        frame = Image.new("RGB", (w, h), "#233732")
        offset = (np.asarray([w, h]) - size) // 2
        frame.paste(photo.resize(size, Image.Resampling.LANCZOS), tuple(offset))
        fd = ImageDraw.Draw(frame)

        def transform(p, origin=a0, scale=k, padding=offset):
            return (p - origin) * scale + padding

        if i == 0:
            q = transform(np.stack((zoom0, zoom1))).flatten()
            fd.rectangle(tuple(q), outline="#ffc05a", width=3)
        if i in (1, 2):
            drawing = before if i == 1 else after
            for v in drawing.get("lines", []):
                poly(fd, v["points"], transform, "#92cacf", 1)
            for v in drawing.get("terraceSteps", []):
                poly(fd, v["points"], transform, "#ffc05a", 3)
        if i == 3:
            for q in gold:
                poly(fd, q, transform, "#72e3cc", 3)
        img.paste(frame, (x0, 111))
    d.text(
        (22, 367),
        "Gold shows model steps. Mint shows the separately mapped roof boundaries.",
        font=font(15),
        fill="#3b5350",
    )
    img.save(dest, quality=93, subsampling=0)


def main():
    q = read(OUT / "comparison.json")
    items = [*jobs(), *jobs(True)]
    original = [j for j in items if j[0] == "original"]
    errors(original)
    target = next(j for j in original if j[2]["id"] == TARGET)
    picture(target, OUT / "platform-comparison.jpg", True)
    mixed = next(
        r
        for r in q["rows"]
        if r["group"] == "confirmation"
        and r["referenceFamily"] == "mixed"
        and r["before"]["steps"]["missed"]
        and r["heights"]["steps"]["missed"] == 0
        and r["heights"]["steps"]["false"] == 0
    )
    picture(
        next(j for j in items if j[2]["id"] == mixed["roof"]),
        OUT / "mixed-roof-comparison.jpg",
        False,
    )
    print(read(OUT / "remaining-steps.json")["counts"], mixed["roof"], flush=True)


if __name__ == "__main__":
    main()
