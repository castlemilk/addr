"""Evaluate complete outlines and surface-level proposals in the original Vicmap frames."""

import argparse
import json
from collections import Counter

import cv2
import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from ..roof_association import canopy_extension, coupled_surfaces, features
from ..roof_footprint_parts import describe
from ..roof_level_support import segments
from .replay_footprint_parts import LOCAL, PRIOR, exterior, footprint, polygon, splits
from .replay_wing_continuity import aggregate, measure
from .train_roof_association import OUT, PREV, agree, load_model, predict
from .train_wing_continuity import digest, read, write


def repair(r, rgb, model, params):
    """An isolated attachment and a connected group need different evidence."""
    original = polygon(r["footprint"])
    main = Polygon(r["main"], r["holes"])
    prior = dict(
        main=r["main"],
        holes=r["holes"],
        parts=r["parts"],
        decision="kept",
        footprint=r["footprint"],
        diagnostics={},
    )
    if not r["options"] or r["holes"]:
        return prior
    g = r["g"]
    offset = np.array(r["frame"]["offset"])
    lines = segments(rgb, g) - offset
    revised = None
    if r.get("mode") == "step" and r["decision"] == "height unresolved" and len(r["parts"]) == 1:
        candidate = canopy_extension(main, Polygon(r["parts"][0]), rgb, offset, lines, g)
        if candidate:
            patch, info = candidate
            revised = [main, patch]
            prior.update(decision="projected corner", diagnostics=info)
    elif len(r["options"]) == 1 and not r["parts"]:
        o = r["options"][0]
        if o["mode"] not in ("eave", "block"):
            return prior
        x = features(
            rgb, lines + offset, translate(main, *offset), np.array(o["part"][:4]) + offset, g
        )
        texture = describe(rgb, g, [np.array(o["part"][:4]) + offset], lines + offset)
        one, two = predict(np.column_stack([x[None], texture]), params)
        joint = float(one[0])
        review = agree(model, joint, float(two[0])) and o["decision"] == "review"
        prior.update(
            decision="review" if review else "kept",
            diagnostics=dict(isolated=joint, texture=float(two[0])),
        )
        if o["mode"] == "block" and Polygon(o["part"]).area > main.area:
            # A seed smaller than its neighbour is outside the strip classifier's
            # training range. Require a crossing eave and its far return.
            group = coupled_surfaces(main, o["part"], lines, rgb, offset, g)
            if group:
                revised, info = group
                prior["diagnostics"].update(info)
                prior.update(decision="connected group")
    if revised is None:
        return prior
    rings = [exterior(x) for x in revised]
    total = footprint(revised[0], rings[1:])
    if total.interiors or total.geom_type != "Polygon":
        raise ValueError("Unexpected topology")
    prior.update(main=rings[0], parts=rings[1:], footprint=dict(ring=exterior(total), holes=[]))
    if original.intersection(total).area < 0.7 * original.area:
        raise ValueError("Lost the seed")
    return prior


def freeze():
    cv2.setNumThreads(1)
    model, params = load_model()
    ids = splits()
    base = read(PREV / "predictions.json")
    if digest(PREV / "predictions.json") != read(PREV / "results.json")["predictions"] or base[
        "inputs"
    ] != digest(LOCAL / "local-inputs.json"):
        raise ValueError("Archive drift")
    rows = {}
    for k, r in base["rows"].items():
        if k in ids:
            raise ValueError("Leakage")
        path = PREV / r["frame"]["src"]
        if digest(path) != r["frame"]["chipSha256"]:
            raise ValueError("Changed context")
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        z = repair(r, rgb, model, params)
        z.update(source=r["frame"]["chipSha256"], origin=r["frame"]["offset"])
        rows[k] = z
    if len(rows) != 190:
        raise ValueError("Changed cohort")
    write(
        OUT / "predictions.json",
        dict(model=digest(OUT / "model.json"), source=digest(PREV / "predictions.json"), rows=rows),
    )
    print(Counter(o["decision"] for o in rows.values()))


def score():
    base = read(PREV / "predictions.json")["rows"]
    previous = read(PREV / "results.json")
    labels = {r["id"]: r for r in read(LOCAL / "local-labels.json")}
    lock = read(OUT / "predictions.json")
    if (
        lock["model"] != digest(OUT / "model.json")
        or lock["source"] != digest(PREV / "predictions.json")
        or digest(PREV / "cases.json") != previous["cases"]
        or digest(LOCAL / "local-labels.json") != previous["references"]
        or previous["queue"] != digest(PRIOR / "skipped.json")
    ):
        raise ValueError("Stale input")
    cases = []
    for v in read(PREV / "cases.json"):
        k = v["id"]
        r = base[k]
        proposal = lock["rows"][k]
        g = r["g"]
        truth = polygon(labels[k])
        if (
            r["photo"] != labels[k]["photo"]
            or v["group"] != labels[k]["group"]
            or not truth.equals(Polygon(v["ref"], v["refHoles"]))
        ):
            raise ValueError("Wrong reference")
        before = polygon(r["footprint"])
        after = polygon(proposal["footprint"])
        main = Polygon(proposal["main"], proposal["holes"])
        if not after.equals(footprint(main, proposal["parts"])):
            raise ValueError("Projection mismatch")
        metrics = {
            key: measure(v, p, truth, g, None) for key, p in [("prior", before), ("new", after)]
        }
        for field in ("recovered", "falseAddition", "iou"):
            if abs(metrics["prior"][field] - v["metrics"]["new"][field]) > 1.0e-7:
                raise ValueError("Wrong baseline")
        added = after.difference(before)
        delta = dict(
            inside=added.intersection(truth).area * g * g,
            outside=added.difference(truth).area * g * g,
            lost=before.difference(after).intersection(truth).area * g * g,
        )
        item = {
            key: v[key]
            for key in (
                "id",
                "group",
                "title",
                "code",
                "kind",
                "target",
                "original",
                "ref",
                "holes",
                "refHoles",
                "offset",
                "size",
            )
        }
        item.update(
            before=exterior(before),
            after=exterior(after),
            oldParts=r["parts"],
            parts=proposal["parts"],
            main=proposal["main"],
            src="../" + v["src"],
            decision=proposal["decision"],
            evidence=proposal["diagnostics"],
            metrics=metrics,
            delta=delta,
            area=[Polygon(ring).area * g * g for ring in [proposal["main"], *proposal["parts"]]],
        )
        cases.append(item)
        if not after.equals(before):
            print(
                v["code"],
                [round(m["iou"] * 100, 3) for m in metrics.values()],
                metrics["new"]["share"],
                delta,
                item["area"],
            )
    stats = {}
    for group, n in (("edited", 56), ("accepted", 134)):
        items = [v for v in cases if v["group"] == group]
        if len({v["id"] for v in items}) != n:
            raise ValueError("Cohort changed")
        stats[group] = {name: aggregate(items, name) for name in ["prior", "new"]}
        print(group, stats[group]["new"])
    write(OUT / "cases.json", cases)
    write(
        OUT / "results.json",
        dict(
            stats=stats,
            predictions=digest(OUT / "predictions.json"),
            references=previous["references"],
            queue=previous["queue"],
            cases=digest(OUT / "cases.json"),
        ),
    )
    survey = read(OUT / "survey.json")
    if survey["model"] != lock["model"]:
        raise ValueError("Wrong attachment model")
    (OUT / "data.js").write_text(
        "const benchmark="
        + json.dumps(
            dict(rows=cases, stats=stats, survey=survey, model=read(OUT / "model.json")),
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["predict", "score"])
    if ap.parse_args().stage == "predict":
        freeze()
    else:
        score()
