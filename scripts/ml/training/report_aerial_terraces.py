"""Render the sealed platform drawing and the line-by-line photographic candidate audit."""

import csv

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString

from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import aerial_terrace_trial as trial
from . import terrace_samples as data
from .report_terrace_routing import font
from .small_eave_returns import read
from .terrace_step_reference import surveyed_steps


def audit():
    previous = read(trial.previous.OUT / "remaining-steps.json")["steps"]
    states = {(q["roof"], q["ref"]): q["state"] for q in previous}
    path = trial.OUT / "step-audit.csv"
    with path.open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(
            [
                "roof",
                "reference_index",
                "length_m",
                "previous_height_assisted_group",
                "aerial_v2_candidate",
                "aerial_v3_candidate",
                "aerial_v2_drawn",
                "aerial_v3_drawn",
                "v3_candidate_xy_in_original_pixels",
            ]
        )
        for _, folder, row in (j for j in trial.jobs() if j[0] == "original"):
            uid = row["id"]
            g = row["g"]
            ans = read(folder / "answers.json")[uid]
            truth = (surveyed_steps(np.array(ans["mesh"]), ans["pixelOrigin"], g) * g).tolist()
            marks = {}
            for stage in ("before", "after"):
                graph = read(trial.WORK / stage / (uid + ".json"))
                marks[stage] = (
                    np.array([q["points"] for q in graph.get("terraceSteps", [])]).reshape(-1, 2, 2)
                    * g
                )
            with np.load(trial.WORK / "photographic" / (uid + ".npz")) as samp:
                p = samp["previous"] * g
                bay = (
                    np.asarray(read(trial.WORK / "bay-candidates" / (uid + ".json"))).reshape(
                        -1, 2, 2
                    )
                    * g
                )
                before = np.concatenate([p, marks["before"]])
                after = np.concatenate([p, samp["p"] * g, bay, marks["after"]])
            chosen = [
                dict(line_match_pairs(truth, x.tolist()))
                for x in (before, after, marks["before"], marks["after"])
            ]
            for i, edge in enumerate(truth):
                xy = after[chosen[1][i]] / g if i in chosen[1] else None
                table.writerow(
                    [
                        uid,
                        i,
                        round(LineString(edge).length, 3),
                        states[uid, i],
                        *[int(i in c) for c in chosen],
                        " ".join(f"{a:.2f},{b:.2f}" for a, b in xy) if xy is not None else "",
                    ]
                )


def draw():
    _, folder, row = next(j for j in trial.jobs() if j[2]["id"] == trial.previous.TARGET)
    uid, g = row["id"], row["g"]
    im, _ = data.bank.aerial.photographs(folder, row)
    b, a = (read(trial.WORK / part / (uid + ".json")) for part in ("before", "after"))
    ans = read(folder / "answers.json")[uid]
    survey = surveyed_steps(np.array(ans["mesh"]), ans["pixelOrigin"], g)
    target = survey[np.argmin(np.linalg.norm(survey[:, 1] - survey[:, 0], axis=1))]
    centre = target.mean(axis=0)
    details = (int(centre[0] - 35), int(centre[1] - 39), int(centre[0] + 35), int(centre[1] + 39))
    W, H = 1184, 437
    img = Image.new("RGB", (W, H), "#f8f7ef")
    d = ImageDraw.Draw(img)
    d.text((22, 15), "The 3.03 m platform edge", font=font(32, True), fill="#193b38")
    d.text(
        (23, 58),
        "Two registered Swiss aerials supplied the image evidence. The survey supplies the reference.",
        font=font(17),
        fill="#395451",
    )
    pads = [
        (20, "Roof and detail area"),
        (310, "Previous aerial model"),
        (600, "Updated aerial model"),
        (890, "Surveyed edge"),
    ]
    for i, (left, title) in enumerate(pads):
        d.text((left, 94), title, font=font(20, True), fill="#153a37")
        crop = (0, 0, *im.size) if i == 0 else details
        source = im.crop(crop)
        scale = min(271 / source.width, 264 / source.height)
        pic = source.resize(
            (round(source.width * scale), round(source.height * scale)), Image.Resampling.BILINEAR
        )
        x = left + (271 - pic.width) // 2
        y = 130 + (264 - pic.height) // 2
        img.paste(pic, (x, y))

        def coords(p, origin=crop[:2], factor=scale, offset=(x, y)):
            return [tuple(q) for q in ((np.array(p) - origin) * factor + offset)]

        if i == 0:
            d.rectangle(
                coords([[details[0], details[1]], [details[2], details[3]]]),
                outline="#ffcd50",
                width=3,
            )
        elif i == 3:
            path = coords(target)
            d.line(path, fill="#042b2b", width=6)
            d.line(path, fill="#ffd354", width=3)
        else:
            for q in (b if i == 1 else a).get("terraceSteps", []):
                pts = np.array(q["points"])
                # Only marks in this detail are visible in the crop.
                if not all(
                    details[0] <= u <= details[2] and details[1] <= v <= details[3] for u, v in pts
                ):
                    continue
                path = coords(pts)
                d.line(path, fill="#173337", width=6)
                d.line(path, fill="#4af5d6", width=3)
    notes = [
        "Full original aerial",
        "Shared side missing",
        "One shared side drawn",
        "3.03 m of 3.03 m covered",
    ]
    for (left, _), note in zip(pads, notes, strict=True):
        d.text((left, 405), note, font=font(16), fill="#294945")
    img.save(trial.OUT / "platform-comparison.png", optimize=True)


if __name__ == "__main__":
    audit()
    draw()
