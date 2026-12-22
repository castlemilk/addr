"""Keep local predictions separate from the scorer and preserve the frozen benchmark."""

import argparse
import json
from collections import Counter

import cv2
import numpy as np
from shapely.geometry import Polygon

from ..roof_level_support import axes, decide, photo_features, segments
from ..roof_missing_wings import proposals
from .roof_redraw import source
from .score_patch_support import polygon
from .train_level_support import OUT, SUPPORT, digest, image, infer, read, write
from .train_patch_support import PRIOR
from .train_redrawn_eaves import DRAWINGS, LOCAL

FRAMES = PRIOR.parent / "frames.json"
GUIDES = LOCAL.parent / "eave-returns" / "guides.json"


def freeze():
    cv2.setNumThreads(1)
    before = read(SUPPORT / "predictions.json")
    if (
        digest(SUPPORT / "predictions.json") != read(SUPPORT / "results.json")["drawings"]
        or digest(DRAWINGS) != before["baseline"]
        or digest(GUIDES) != before["guides"]
    ):
        raise ValueError("Baseline changed")
    start = read(DRAWINGS)
    guides = read(GUIDES)
    frames = {r["id"]: r for r in read(FRAMES)["cases"]}
    model = read(OUT / "model.json")
    weights = {}
    for name, sha in model["heads"].items():
        if digest(OUT / (name + ".npz")) != sha:
            raise ValueError("Stale weights")
        weights[name] = dict(np.load(OUT / (name + ".npz")))
    ids = set()
    for group in ["train", "calibration", "survey", "repeat", "confirmation", "unseen"]:
        group_ids = read(OUT / (group + "-ids.json"))
        if ids.intersection(group_ids):
            raise ValueError("Shared roofs")
        ids.update(group_ids)
    frozen = {}
    for row in read(LOCAL / "local-inputs.json"):
        key = row["id"]
        prev = before["predictions"][key]
        if (
            key in ids
            or prev["photo"] != row["image"]["sha256"]
            or prev["g"] != row["metresPerPixel"]
        ):
            raise ValueError("Mismatched view")
        p = polygon(start[key]["after"])
        g = prev["g"]
        rgb = np.asarray(image(row))
        lines = segments(rgb, g)
        basis = axes(lines, p.bounds)
        offset = np.zeros(2, int)
        wide = rgb
        path = row["image"]["path"]
        if key in frames:
            meta = frames[key]
            wide, offset = source(meta, True)
            wide = wide[:, :, ::-1].copy()
            h, w = rgb.shape[:2]
            x0, y0 = offset
            if meta["frame"] != row["sourceFrame"] or not np.array_equal(
                wide[y0 : y0 + h, x0 : x0 + w], rgb
            ):
                raise ValueError("Wider view not aligned")
            path = ".run/roof-redraw/chips/" + meta["context"]["id"] + ".png"
            lines = segments(wide, g) - offset
        opts = proposals(rgb, p, g)
        extra = []
        for z, b in zip(opts, prev["options"], strict=True):
            if z.kind != b["kind"] or not np.allclose(z.points, b["points"], rtol=0, atol=1.0e-6):
                raise ValueError("Proposal drift")
            extra.append([0, b["score"], b["previousScore"], b["mask"], b["hip"], *b["joint"]])
        guide = guides[key]
        if guide and (
            guide["frame"] != row["sourceFrame"]
            or guide["photo"] != prev["photo"]
            or guide["revision"] != 1
        ):
            raise ValueError("Invalid detector trace")
        pick = dict(index=None, route="keep", panels=[], adjustment=None)
        scores = []
        if opts:
            x = photo_features(rgb, g, opts)
            a, risk = [infer(x, weights[name]) for name in ["surface", "level"]]
            scores = np.column_stack([a, risk, a * (1 - risk)]).tolist()
            pick = decide(
                p,
                g,
                opts,
                np.array(extra),
                a,
                risk,
                model,
                prev["winner"],
                lines,
                basis,
                polygon(guide) if guide else None,
            )
        i = pick["index"]
        ring = (
            pick["adjustment"]["ring"]
            if pick["adjustment"]
            else opts[i].ring.tolist()
            if i is not None
            else start[key]["after"]["ring"]
        )
        if not Polygon(ring).is_valid:
            raise ValueError("Invalid result")
        if pick["route"] == "retained" and not Polygon(ring).equals(Polygon(prev["ring"])):
            raise ValueError("Baseline mismatch")
        frozen[key] = dict(
            **pick,
            scores=scores,
            ring=ring,
            photo=prev["photo"],
            src="../../../../../../" + path,
            offset=offset.tolist(),
            size=list(wide.shape[:2][::-1]),
        )
    if len(frozen) != 190 or frozen.keys() != before["predictions"].keys():
        raise ValueError("Different inventory")
    write(
        OUT / "predictions.json",
        dict(
            model=digest(OUT / "model.json"),
            before=digest(SUPPORT / "predictions.json"),
            frames=digest(FRAMES),
            rows=frozen,
        ),
    )
    print("Frozen", Counter(v["route"] for v in frozen.values()), flush=True)


def score():
    from .check_eave_choice import needs_inward_edit
    from .roof_review_checks import agreement

    locked = read(OUT / "predictions.json")
    if (
        locked["model"] != digest(OUT / "model.json")
        or locked["before"] != digest(SUPPORT / "predictions.json")
        or locked["frames"] != digest(FRAMES)
    ):
        raise ValueError("Frozen inputs changed")
    prior = read(SUPPORT / "results.json")
    if (
        digest(LOCAL / "local-labels.json") != prior["references"]
        or digest(PRIOR / "skipped.json") != prior["targets"]
    ):
        raise ValueError("Changed references")
    labels = {r["id"]: r for r in read(LOCAL / "local-labels.json")}
    old = read(SUPPORT / "predictions.json")["predictions"]
    initial = read(DRAWINGS)
    gallery = (PRIOR / "data.js").read_text()
    originals = {
        r["code"]: r
        for r in json.loads(gallery[gallery.index("{") : gallery.rfind("}") + 1])["models"]
    }
    numbers = {r["id"]: r["n"] for r in read(FRAMES)["cases"]}
    checks = {int(r["code"]): r for r in read(PRIOR / "skipped.json")}
    rows = []
    for base in read(SUPPORT / "cases.json"):
        n = base["n"]
        key = base["id"]
        code = str(n) + ("" if key in numbers else "b")
        prev = old[key]
        after = locked["rows"][key]
        label = labels[key]
        g = prev["g"]
        if label["photo"] != after["photo"] or label["group"] != base["group"]:
            raise ValueError("Stale reference")
        truth = polygon(label)
        ref = checks.get(n) if label["group"] == "edited" else None
        target = Polygon(ref["points"]) if ref else None
        option = base["target"]
        if ref and not target.equals(Polygon(prev["options"][option]["points"])):
            raise ValueError("Target mismatch")
        baseline = polygon(initial[key]["after"])
        edits = {}
        for name, ring, idx in [
            ("existing", initial[key]["after"]["ring"], None),
            ("prior", prev["ring"], prev["winner"]),
            ("new", after["ring"], after["index"]),
        ]:
            out = Polygon(ring, initial[key]["after"].get("holes", []))
            a = out.difference(baseline)
            c = baseline.difference(out)
            if not out.is_valid:
                raise ValueError("Invalid polygon")
            covered = a.intersection(truth).area
            precision = covered / a.area if a.area > 1e-7 else None
            changed = precision is not None
            part = target.intersection(truth) if ref else None
            share = min(1.0, a.intersection(part).area / part.area) if ref else 0.0
            exact = bool(
                ref and changed and a.symmetric_difference(target).area < 1e-6 and c.area < 1e-6
            )
            m = agreement(out, truth, g)
            if (
                name != "new"
                and abs(m["iou"] - base["existing" if name == "existing" else "new"]["iou"]) > 1e-7
            ):
                raise ValueError("Earlier result drift")
            edits[name] = dict(
                **m,
                chosen=bool(ref and idx == option),
                exact=exact,
                changed=changed,
                share=share,
                recovered=bool(ref and changed and share >= 0.65 and precision >= 0.65),
                falseAddition=bool(changed and precision < 0.65),
                extra=(a.area - covered) * g * g,
                added=covered * g * g,
                lost=c.intersection(truth).area * g * g,
                largeOmission=needs_inward_edit(truth, out, g),
            )
        separate = [panel for panel in after["panels"] if panel["display"]]
        projection = None
        if separate:
            # Optional plan-view comparison. The components stay separate in
            # the model output. The reference has no height information.
            projected = Polygon(after["ring"], initial[key]["after"].get("holes", []))
            for component in separate:
                projected = projected.union(Polygon(component["points"]))
            projection = agreement(projected, truth, g)
        rows.append(
            dict(
                id=key,
                code=code,
                title=originals[code]["title"],
                group=base["group"],
                kind=base["kind"],
                target=ref["points"] if ref else None,
                original=initial[key]["after"]["ring"],
                before=prev["ring"],
                after=after["ring"],
                ref=label["ring"],
                holes=initial[key]["after"].get("holes", []),
                refHoles=label.get("holes", []),
                route=after["route"],
                panels=separate,
                projection=projection,
                src=after["src"],
                size=after["size"],
                offset=after["offset"],
                metrics=edits,
            )
        )
    stats = {}
    for group, count in [("edited", 56), ("accepted", 134)]:
        views = [v for v in rows if v["group"] == group]
        if len(views) != count:
            raise ValueError("Changed cohort")
        stats[group] = {}
        for name in ["existing", "prior", "new"]:
            sums = {
                k: sum(v["metrics"][name][k] for v in views)
                for k in (
                    "falseAddition",
                    "changed",
                    "chosen",
                    "exact",
                    "recovered",
                    "extra",
                    "added",
                    "lost",
                    "largeOmission",
                    "missingM2",
                    "excessM2",
                )
            }
            sums["iou"] = sum(v["metrics"][name]["iou"] for v in views) / count
            sums["missed"] = dict(
                Counter(
                    v["kind"] for v in views if v["kind"] and not v["metrics"][name]["recovered"]
                )
            )
            sums["better"] = sum(
                v["metrics"][name]["iou"] > v["metrics"]["prior"]["iou"] + 1e-7 for v in views
            )
            sums["worse"] = sum(
                v["metrics"][name]["iou"] < v["metrics"]["prior"]["iou"] - 1e-7 for v in views
            )
            stats[group][name] = sums
    assert stats["edited"]["prior"]["exact"] == 5 and len([v for v in rows if v["kind"]]) == 20
    print(stats["edited"]["new"], stats["accepted"]["new"])
    print(
        [
            (v["code"], v["route"], v["metrics"]["new"]["iou"])
            for v in rows
            if v["route"] not in ("keep", "retained")
        ]
    )
    write(
        OUT / "results.json",
        dict(
            stats=stats,
            frozen=digest(OUT / "predictions.json"),
            references=prior["references"],
            queue=prior["targets"],
        ),
    )
    write(OUT / "cases.json", rows)
    (OUT / "data.js").write_text(
        "const result="
        + json.dumps(dict(stats=stats, rows=rows), allow_nan=False, separators=(",", ":"))
        + ";\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["predict", "score", "all"], nargs="?", default="all")
    stage = ap.parse_args().stage
    if stage != "score":
        freeze()
    if stage != "predict":
        score()
