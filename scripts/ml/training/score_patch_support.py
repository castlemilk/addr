"""Freeze a label-free replay, then measure the locked opportunities and both cohorts."""

import argparse
import json
from collections import Counter

import cv2
import numpy as np
import torch
from shapely.geometry import Polygon

from ..roof_patch_support import decide, predict
from .select_patch_support import load_net
from .train_patch_support import CACHE, OUT, PRIOR, digest, read, write
from .train_redrawn_eaves import DRAWINGS, LOCAL, source


def polygon(data):
    return Polygon(data["ring"], data.get("holes", []))


def freeze():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    old = read(CACHE / "local-frozen.json")
    if (
        digest(CACHE / "local-frozen.json") != read(PRIOR / "results.json")["frozen"]
        or digest(DRAWINGS) != old["baseline"]
    ):
        raise ValueError("Old drawings changed")
    baseline = read(DRAWINGS)
    recipe = read(OUT / "selector.json")
    if recipe["selector"] != digest(OUT / "choice.npz") or recipe["pixel"] != digest(
        OUT / "roof.pt"
    ):
        raise ValueError("Stale selector")
    net = load_net()
    weights = dict(np.load(OUT / "choice.npz"))
    from .check_eave_returns import GUIDES

    guidefile = LOCAL.parent / "eave-returns" / "guides.json"
    if digest(guidefile) != GUIDES:
        raise ValueError("Changed detector traces")
    guides = read(guidefile)
    old_model = read(PRIOR / "model.json")
    policy = read(OUT / "policy.json")
    if (
        policy["selector"] != recipe["selector"]
        or policy["old"] != old_model["sha256"]
        or old["model"] != policy["old"]
    ):
        raise ValueError("Stale policy")
    predictions = {}
    for r in read(LOCAL / "local-inputs.json"):
        k = r["id"]
        p = polygon(baseline[k]["after"])
        g = r["metresPerPixel"]
        photo = r["image"]["sha256"]
        rgb = source(dict(id=k, store="local", sha256=photo))[0][:, :, ::-1].copy()
        options, scores, winner, x = predict(net, weights, rgb, p, g)
        last = old["predictions"][k]
        if g != last["g"] or photo != last["photo"]:
            raise ValueError("Input mismatch")
        audit = []
        for z, q, s, f in zip(last["proposals"], options, scores, x, strict=True):
            if z["kind"] != q.kind or not np.allclose(q.points, z["points"], rtol=0, atol=1e-6):
                raise ValueError("Different candidate set")
            audit.append(
                dict(
                    kind=q.kind,
                    points=q.points.tolist(),
                    score=float(s),
                    previousScore=z["score"],
                    mask=float(f[2]),
                    rim=float(f[3]),
                    hip=float(f[4]),
                    joint=f[-42:-37].tolist(),
                )
            )
        trace = guides[k]
        if trace and (
            trace["frame"] != r["sourceFrame"] or trace["photo"] != photo or trace["revision"] != 1
        ):
            raise ValueError("Detector is not the original version")
        first = winner
        winner, route = decide(
            x,
            scores,
            np.asarray([z["previousScore"] for z in audit]),
            np.array(old_model["thresholds"]),
            weights["floors"],
            policy,
            p,
            options,
            polygon(trace) if trace else None,
            g,
        )
        predictions[k] = dict(
            first=first,
            route=route,
            photo=photo,
            g=g,
            options=audit,
            winner=winner,
            previous=last["selected"],
            ring=options[winner].ring.tolist()
            if winner is not None
            else baseline[k]["after"]["ring"],
        )
    if len(predictions) != 190 or predictions.keys() != old["predictions"].keys():
        raise ValueError("Wrong local inventory")
    write(
        OUT / "predictions.json",
        dict(
            baseline=old["baseline"],
            policy=digest(OUT / "policy.json"),
            guides=digest(guidefile),
            pixel=recipe["pixel"],
            selector=recipe["selector"],
            predictions=predictions,
        ),
    )


def neighbours_check():
    """Replay two independent frames with pre-review detector data outside the 190."""
    from ..roof_missing_wings import predict as earlier
    from .check_eave_returns import neighbours
    from .predict_shadow_eaves import image
    from .roof_review_checks import agreement

    root = LOCAL.parent / "eave-returns"
    views = neighbours(read(LOCAL / "local-inputs.json"))
    detectors = read(root / "adjacent-guides.json")
    baseline = read(DRAWINGS)
    prev = dict(np.load(PRIOR / "completion.npz"))
    weights = dict(np.load(OUT / "choice.npz"))
    net = load_net()
    policy = read(OUT / "policy.json")
    if policy["old"] != digest(PRIOR / "completion.npz") or policy["selector"] != digest(
        OUT / "choice.npz"
    ):
        raise ValueError("Changed checkpoints")
    frozen = {}
    for r in views:
        k = r["id"]
        p = polygon(baseline[k]["after"])
        g = r["metresPerPixel"]
        rgb = np.asarray(image(r))
        guide = detectors[k]
        if (
            guide["frame"] != r["sourceFrame"]
            or guide["photo"] != r["image"]["sha256"]
            or guide["revision"] != 1
        ):
            raise ValueError("Changed guide")
        opts, scores, _, x = predict(net, weights, rgb, p, g)
        old, previous, j = earlier(rgb, p, g, prev)
        if any(
            o.kind != q.kind or not np.array_equal(o.points, q.points)
            for o, q in zip(old, opts, strict=True)
        ):
            raise ValueError("Different proposals")
        i, route = decide(
            x,
            scores,
            np.asarray(previous),
            prev["floors"],
            weights["floors"],
            policy,
            p,
            opts,
            polygon(guide),
            g,
        )
        current = baseline[k]["after"]["ring"]
        frozen[k] = dict(
            id=k,
            sha256=r["image"]["sha256"],
            g=g,
            route=route,
            options=len(opts),
            previous=j,
            new=i,
            existing=current,
            priorRing=opts[j].ring.tolist() if j is not None else current,
            newRing=opts[i].ring.tolist() if i is not None else current,
        )
    write(OUT / "adjacent-predictions.json", frozen)
    rows = []
    for y in read(root / "adjacent-labels.json"):
        v = frozen[y["id"]]
        if v["sha256"] != y["photo"]:
            raise ValueError("Changed reference")
        stats = {
            n: agreement(Polygon(v[n]), polygon(y), v["g"])
            for n in ("existing", "priorRing", "newRing")
        }
        rows.append(dict(id=y["id"], **stats, route=v["route"], options=v["options"]))
    write(OUT / "adjacent-scores.json", rows)


def score():
    from .check_eave_choice import needs_inward_edit
    from .roof_review_checks import agreement
    from .small_eave_returns import metric

    frozen = read(OUT / "predictions.json")
    if (
        frozen["selector"] != digest(OUT / "choice.npz")
        or frozen["policy"] != digest(OUT / "policy.json")
        or frozen["pixel"] != digest(OUT / "roof.pt")
        or frozen["baseline"] != digest(DRAWINGS)
    ):
        raise ValueError("Scoring a different model")
    old = read(CACHE / "local-frozen.json")["predictions"]
    base = read(DRAWINGS)
    prior = {z["id"]: z for z in read(PRIOR / "local.json")}
    labels = {z["id"]: z for z in read(LOCAL / "local-labels.json")}
    saved = read(PRIOR.parent / "current.json")
    meta = {z["id"]: z for z in saved["cases"]}
    alias = {z["id"]: z["target"] for z in saved["aliases"]}
    checks = {int(v["code"]): v for v in read(PRIOR / "skipped.json")}
    all_cases = []
    for k, v in frozen["predictions"].items():
        q = labels[k]
        j = prior[k]
        number = j["n"]
        r = meta.get(k)
        if not r:
            if k not in alias or q["group"] != "accepted":
                raise ValueError("Unverified alias")
        elif r["revision"] != q["revision"]:
            raise ValueError("Revision changed")
        if v["photo"] != q["photo"] or j["scope"] != q["group"]:
            raise ValueError("Stale reference")
        g = v["g"]
        start = base[k]["after"]
        truth = polygon(q)
        original = polygon(start)
        ref = checks.get(number) if q["group"] == "edited" else None
        wanted = None
        if ref:
            matches = [
                i
                for i, p in enumerate(v["options"])
                if p["kind"] == ref["kind"] and Polygon(p["points"]).equals(Polygon(ref["points"]))
            ]
            if len(matches) != 1:
                raise ValueError("Ambiguous target")
            wanted = matches[0]
        item = dict(
            id=k, n=number, group=q["group"], target=wanted, kind=ref["kind"] if ref else None
        )
        for name, ring, idx in [
            ("existing", start["ring"], None),
            ("previous", old[k]["ring"], v["previous"]),
            ("new", v["ring"], v["winner"]),
        ]:
            p = Polygon(ring, start.get("holes", []))
            if not p.is_valid or original.difference(p).area > 1e-4:
                raise ValueError("Altered prior roof")
            diff = p.difference(original)
            if (
                idx is not None
                and diff.symmetric_difference(Polygon(v["options"][idx]["points"])).area > 1e-4
            ):
                raise ValueError("Patch mismatch")
            metrics = agreement(p, truth, g)
            if (
                name != "new"
                and abs(metrics["iou"] - j["before" if name == "existing" else "after"]["iou"])
                > 1e-7
            ):
                raise ValueError("Old scores changed")
            precision = diff.intersection(truth).area / diff.area if idx is not None else 0.0
            changed = idx is not None
            m = metric(truth, p, g)
            item[name] = dict(
                **metrics,
                addition=idx,
                changed=changed,
                recovered=changed and wanted == idx,
                coversTarget=bool(
                    ref
                    and diff.intersection(Polygon(ref["points"])).area / Polygon(ref["points"]).area
                    >= 0.65
                ),
                useful=changed and precision >= 0.65,
                falseAddition=changed and precision < 0.65,
                substantialMiss=needs_inward_edit(truth, p, g),
                inwardMisses=m["misses"],
                extraTurns=m["extras"],
            )
        all_cases.append(item)
    results = {}
    for group, n in [("edited", 56), ("accepted", 134)]:
        rows = [z for z in all_cases if z["group"] == group]
        if len(rows) != n:
            raise ValueError("Cohort size")
        targets = [r for r in rows if r["kind"]]
        if group == "edited" and Counter(r["kind"] for r in targets) != {"corner": 5, "wing": 15}:
            raise ValueError("Wrong 20")
        results[group] = {}
        for name in ("existing", "previous", "new"):
            agg = {
                key: sum(r[name][key] for r in rows)
                for key in (
                    "missingM2",
                    "excessM2",
                    "changed",
                    "useful",
                    "falseAddition",
                    "recovered",
                    "coversTarget",
                    "substantialMiss",
                    "inwardMisses",
                    "extraTurns",
                )
            }
            agg["iou"] = sum(r[name]["iou"] for r in rows) / n
            agg["lostOverlap"] = sum(r[name]["iou"] < r["existing"]["iou"] - 1e-8 for r in rows)
            agg["improved"] = sum(r[name]["iou"] > r["existing"]["iou"] + 1e-8 for r in rows)
            agg["misses"] = len(targets) - agg["recovered"]
            agg["missedByKind"] = dict(
                Counter(r["kind"] for r in targets if not r[name]["recovered"])
            )
            results[group][name] = agg
    write(OUT / "cases.json", all_cases)
    write(
        OUT / "results.json",
        dict(
            results=results,
            drawings=digest(OUT / "predictions.json"),
            targets=digest(PRIOR / "skipped.json"),
            references=digest(LOCAL / "local-labels.json"),
        ),
    )
    predictions = frozen["predictions"]
    skip = {int(r["code"]): r for r in read(PRIOR / "skipped.json")}
    displayed = []
    for r in all_cases:
        pred = predictions[r["id"]]
        patch = pred["options"][pred["winner"]] if pred["winner"] is not None else None
        target = skip.get(r["n"]) if r["target"] is not None else None
        displayed.append(
            dict(
                **r,
                code=str(r["n"]) + ("b" if r["id"] not in meta else ""),
                wanted=target["points"] if target else None,
                inside=target["inside"] if target else None,
                outside=target["outside"] if target else None,
                ring=pred["ring"],
                patch=patch["points"] if patch else None,
                kindUsed=patch["kind"] if patch else None,
                route=pred["route"],
            )
        )
    (OUT / "scores.js").write_text(
        "const report = "
        + json.dumps(dict(rows=displayed, results=results), allow_nan=False, separators=(",", ":"))
        + ";\n"
    )
    print(results)
    print([(r["n"], r["group"], r["new"]["useful"]) for r in all_cases if r["new"]["changed"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["predict", "score", "all"])
    stage = parser.parse_args().stage
    if stage != "score":
        freeze()
    if stage != "predict":
        score()
    if stage == "all":
        neighbours_check()
