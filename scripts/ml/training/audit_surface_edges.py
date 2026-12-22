"""Post-lock ablation. Keep the allocation, candidate bank and existing review vetoes fixed."""

import hashlib

import cv2
import numpy as np
from shapely import from_wkt

from . import check_surface_edges as run
from .check_surface_edges import OUT, ROOT, bank, data, images, last, model, read, write

MODES = ("before", "geometry", "shadow", "blend", "after")


def without_photo(f):
    # Disable the new wall darkness checks and the front refit. Retain heights,
    # the earlier model's image features and the exact map distances.
    return dict(f, fit=None, cues=[0.0, 0.0, 128.0, 0.0, *f["cues"][4:]])


def group(g, models, control):
    base, weights, learned = models
    first, second = run.inputs(g)
    proposals = read(OUT / (g + ".json"))
    rows = []
    for j in run.jobs(g):
        src, near, folder = data.inputs(j)
        parts = bank.load(j)
        layer = images.load(j)
        combined = [
            pair
            for r, obs in zip(parts, layer, strict=True)
            for pair in zip(r["parts"], obs, strict=True)
        ]
        blind = [(q, without_photo(f)) for q, f in combined]
        raw = model.predict(blind, weights, 0)
        shadow = model.predict(combined, weights, 0)
        blend = model.predict(combined, weights, learned["blend"])
        pos = 0
        raster = None
        choices = []
        for i, (a, r, obs) in enumerate(zip(src, parts, layer, strict=True)):
            k = str(len(rows) + i)
            uid = a["uid"]
            prior = run.previous(first, second, k)
            item = proposals.get(k, {})
            locked = item.get("change")
            outlines = {key: prior for key in MODES}
            outlines["after"] = locked or prior
            span = slice(pos, pos + len(obs))
            pos = span.stop
            if obs and not prior and not second.get(k, {}).get("query"):
                choices_by_mode = {}
                for key, v, measurement, settings in [
                    ("geometry", raw, [without_photo(f) for f in obs], control),
                    ("shadow", shadow, obs, control),
                    ("blend", blend, obs, learned),
                ]:
                    idx = model.select(r["parts"], measurement, v[span], settings["threshold"])
                    if idx is not None:
                        choices_by_mode[key] = r["parts"][idx]
                if choices_by_mode:
                    if raster is None:
                        raster = data.raster(j[-1])
                        profiles = data.collected(j)
                    rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
                    if (
                        hashlib.sha256(rgb.tobytes()).hexdigest() != a["sha"]
                        or profiles[i]["uid"] != uid
                    ):
                        raise ValueError("Incorrect crop")
                    earlier = model.old.propose(
                        from_wkt(a["p"]),
                        rgb,
                        data.G,
                        base,
                        neighbours=near[uid],
                        surface=raster,
                        origin=profiles[i]["origin"],
                    )
                    if earlier and not any(
                        earlier.get(v)
                        for v in (
                            "accepted",
                            "wallReview",
                            "sectionReview",
                            "separateCovers",
                            "footprintReview",
                        )
                    ):
                        outlines.update(choices_by_mode)
                if bool(locked) != bool(outlines["blend"]):
                    raise ValueError(("Action mismatch", g, k))
            choices.append(outlines)
        file = ROOT / (j[1] + "-labels.json")
        if last.digest(file) != j[2][2]:
            raise ValueError("Wrong survey")
        for a, t, picks in zip(src, read(file), choices, strict=True):
            if t["uid"] != a["uid"]:
                raise ValueError("Mismatched target")
            p, ref = from_wkt(a["p"]), from_wkt(t["reference"])
            result = {k: last.measure(p, ref, d, data.G, near[a["uid"]]) for k, d in picks.items()}
            rows.append(dict(group=g, uid=a["uid"], kind=t["kind"], **result))
    return rows


def main():
    run.verify()
    models = model.load()
    control = read(OUT / "fit.json")["trials"][0]
    if control["blend"] != 0:
        raise ValueError("Wrong control")
    report = read(OUT / "report.json")
    result = dict(stamp=last.digest(run.LOCK))
    for title, groups in run.COHORTS.items():
        rows = [row for g in groups for row in group(g, models, control)]
        summary = {}
        for k in MODES:
            levels = [r[k] for r in rows if r["kind"] == "level"]
            val = dict(
                misses=sum(not d["recovered"] for d in levels),
                false=sum(r[k]["false"] for r in rows),
                overlap=float(np.mean([d["iou"] for d in levels])),
                excessM2=sum(d["excessM2"] for d in levels),
                neighbour=sum(r[k]["neighbour"] for r in rows),
            )
            if k in ("before", "after"):
                expected = report[title]["level"][k]
                if (
                    expected["misses"] != val["misses"]
                    or abs(val["overlap"] - expected["iou"]) > 1e-8
                    or val["false"] != expected["false"] + report[title]["intact"][k]["false"]
                ):
                    raise ValueError("Unable to reproduce score")
            summary[k] = val
        result[title] = summary
        print(
            title,
            [(s["misses"], s["false"], round(s["overlap"] * 100, 3)) for s in summary.values()],
        )
    write(OUT / "layers.json", result)


if __name__ == "__main__":
    main()
