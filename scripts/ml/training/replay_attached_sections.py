"""Freeze local and survey proposals, then join the reference data in a separate pass."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt
from shapely.affinity import translate
from shapely.geometry import Polygon

from .. import roof_section_selection as drawing
from ..roof_level_support import segments
from . import check_section_returns as corner
from . import collect_attached_sections as local
from . import fit_section_selection as choice
from . import section_evidence as profiles
from .predict_shadow_eaves import image, read
from .replay_eave_continuity import last
from .select_patch_support import infer
from .train_attached_sections import (
    GROUPS,
    OUT,
    PREVIOUS,
    SOURCE,
    WORK,
    digest,
    load_group,
    roster,
    write,
)


def weights():
    m = read(OUT / "model.json")
    q = read(OUT / "decision.json")
    if (
        m["weights"] != digest(OUT / "sections.npz")
        or m["code"] != digest(SOURCE)
        or q["base"] != digest(OUT / "model.json")
        or q["weights"] != digest(OUT / "surface.npz")
        or q["code"] != digest(Path(choice.__file__))
        or q["turns"] != digest(Path(corner.turns.__file__))
        or q["check"] != digest(Path(corner.__file__))
        or q["profiles"] != digest(Path(profiles.__file__))
        or m["parent"] != digest(PREVIOUS / "model.json")
    ):
        raise ValueError("Different section verifier")
    with np.load(OUT / "sections.npz") as a, np.load(OUT / "surface.npz") as b:
        return dict(
            weights=dict(a),
            surface=dict(b),
            method=q["method"],
            cut=q["calibration"][q["method"]]["threshold"],
            splits=m["splits"],
        )


def ranks(x, ctx, model):
    z = choice.products(infer(x, model["weights"]), infer(ctx, model["surface"]))
    return z[model["method"]]


def decide(scores, turns, rings, supports, g, cut, load_rgb, *, neighbours=(), seams=()):
    scores = choice.verified(scores, turns)
    i = int(scores.argmax())
    if scores[i] <= cut:
        return
    rgb = load_rgb()
    # Stop if the first choice is unsafe. Do not silently substitute the runner-up.
    stop = drawing.caution(
        rings[i], supports[i], rgb.shape[:2][::-1], g, neighbours=neighbours, seams=seams
    )
    if stop:
        return dict(deferred=stop, index=i, score=float(scores[i]))
    p = Polygon(turns[i]["outline"])
    extra = None
    if len(rings[i]) == 5 and (scores > cut).sum() > 1:
        allowed = [
            s > cut
            and not drawing.caution(
                r, sup, rgb.shape[:2][::-1], g, neighbours=neighbours, seams=seams
            )
            for s, r, sup in zip(scores, rings, supports, strict=True)
        ]
        p, extra = drawing.back_step(rgb, segments(rgb, g), g, p, rings, i, allowed)
    return dict(
        index=i,
        outline=list(p.exterior.coords),
        score=float(scores[i]),
        returns=turns[i]["returns"],
        step=extra,
    )


def propose_section(
    p, rgb, g, model, *, scope="footprint", protected=False, neighbours=(), seams=()
):
    """Score an unseen native RGB photo. No survey or saved correction is required.

    Return None to retain the input. A deferred decision never contains a drawing.
    Always supply any known neighbouring polygons and internal allocation lines.
    """
    if (
        protected
        or scope != "footprint"
        or not np.isfinite(g)
        or g <= 0
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
    ):
        return None
    cs, x = local.observe(p, rgb, g)
    if not cs:
        return None
    rings = [c.ring for c in cs]
    checks = corner.verify(rgb, p, g, rings)
    z = ranks(x, profiles.profiles(rgb, g, rings), model)
    pick = decide(
        z,
        checks,
        rings,
        [c.support for c in cs],
        g,
        model["cut"],
        lambda: rgb,
        neighbours=neighbours,
        seams=seams,
    )
    if not pick or pick.get("deferred"):
        return pick
    delta = Polygon(pick["outline"]).difference(p)
    # Check the actual new perimeter too. It can include a measured return
    # beyond the initially scored rectangle.
    if delta.geom_type != "Polygon" or delta.is_empty or delta.interiors:
        return dict(deferred="ambiguous connection")
    if any(delta.intersection(other).area > 1.0e-6 for other in neighbours) or any(
        delta.intersects(line) for line in seams
    ):
        return dict(deferred="protected boundary")
    return dict(pick, part=list(delta.exterior.coords), review=True, level="unverified")


def local_predict(model):
    base = last.base
    cache = read(WORK / "local.json")
    data = WORK / "local.npy"
    original = read(PREVIOUS / "predictions.json")
    if (
        cache["inputs"] != local.bindings()
        or cache["data"] != digest(data)
        or cache["source"] != digest(SOURCE)
        or cache["collector"] != digest(Path(local.__file__))
    ):
        raise ValueError("Local search changed")
    x = np.load(data)
    inputs = read(base.ASSOCIATION / "predictions.json")["rows"]
    source = read(base.PREV / "predictions.json")["rows"]
    if cache["rows"].keys() != inputs.keys():
        raise ValueError("Missing local rows")
    changes = original["changes"].copy()
    idx = 0
    results = {}
    for uid, r in cache["rows"].items():
        row = inputs[uid]
        if not r.get("choices"):
            continue
        if uid in changes or row["parts"] or row["footprint"]["holes"]:
            raise ValueError("Cannot replace a prior component")
        frame = source[uid]["frame"]
        path = WORK / "chips" / (uid + ".png") if r["pad"] else base.PREV / frame["src"]
        if (
            digest(path) != r["photo"]
            or r["source"] != row["source"]
            or frame["offset"] != r["offset"]
        ):
            raise ValueError("Changed wider photo")
        off = np.array(r["offset"]) + r["pad"]
        rgb = cv2.imread(str(path))[:, :, ::-1].copy()
        g = source[uid]["g"]
        p = translate(base.polygon(row["footprint"]), *off)
        rings = [np.array(s["ring"]) + off for s in r["choices"]]
        checks = corner.verify(rgb, p, g, rings)
        z = ranks(x[idx : idx + len(rings)], profiles.profiles(rgb, g, rings), model)
        idx += len(rings)
        pick = decide(
            z,
            checks,
            rings,
            [c["support"] for c in r["choices"]],
            g,
            model["cut"],
            lambda rgb=rgb: rgb,
        )
        results[uid] = dict(
            scores=z.tolist(),
            valid=[bool(c["outline"]) for c in checks],
            wide=r["photo"],
            selected=None,
        )
        if not pick:
            continue
        if pick.get("deferred"):
            results[uid].update(pick)
            continue
        out = Polygon(pick["outline"])
        part = out.difference(p)
        if (
            part.geom_type != "Polygon"
            or part.interiors
            or p.difference(out).area > 1.0e-6
            or p.boundary.intersection(part.boundary).length * g < 1.5
        ):
            raise ValueError("Invalid attachment")
        j = pick["index"]
        evidence = {k: v for k, v in pick.items() if k != "outline"}
        evidence.update(
            outer=r["choices"][j],
            offset=off.tolist(),
            widerSha=r["photo"],
            attached=(np.asarray(part.exterior.coords) - off).tolist(),
            level="unverified",
            join=(rings[j][[0, -1]] - off).tolist(),
        )
        changes[uid] = dict(
            outline=(np.asarray(out.exterior.coords) - off).tolist(),
            evidence=evidence,
            review=True,
            photo=r["source"],
        )
        results[uid]["selected"] = j
        print("selected", uid, j, pick["score"], pick["step"], round(part.area * g * g, 3))
    if idx != len(x):
        raise ValueError("Changed local list")
    write(
        OUT / "predictions.json",
        dict(
            rows=len(inputs),
            changes=changes,
            base=digest(PREVIOUS / "predictions.json"),
            model=digest(OUT / "model.json"),
            decision=digest(OUT / "decision.json"),
            checks=results,
            draw=digest(Path(drawing.__file__)),
            replay=digest(Path(__file__)),
            local=digest(WORK / "local.json"),
        ),
    )


def survey_predict(group, model):
    rows, x, _ = load_group(group, model["splits"])
    candidates = corner.load(group)
    z = ranks(x, profiles.load(group), model)
    photos = {r["input"]["id"]: r["input"] for _, r in roster(group)}
    i = 0
    selected = {}
    deferred = {}
    for j, row in enumerate(rows):
        end = i + row["count"]
        if end > i:
            pick = decide(
                z[i:end],
                candidates[i:end],
                row["candidates"],
                row["support"],
                row["g"],
                model["cut"],
                lambda r=row: np.asarray(image(photos[r["uid"]])),
            )
            if pick:
                if pick.get("deferred"):
                    deferred[str(j)] = pick
                else:
                    selected[str(j)] = pick
        i = end
    if i != len(z):
        raise ValueError("Length mismatch")
    return dict(selected=selected, deferred=deferred, source=digest(WORK / (group + ".json")))


def predict():
    cv2.setNumThreads(1)
    model = weights()
    local_predict(model)
    tests = {g: survey_predict(g, model) for g in GROUPS[2:]}
    write(
        OUT / "stress-predictions.json", dict(groups=tests, local=digest(OUT / "predictions.json"))
    )


def stress_score():
    frozen = read(OUT / "stress-predictions.json")
    if frozen["local"] != digest(OUT / "predictions.json"):
        raise ValueError("Forecast changed")
    data = []
    for key, forecast in frozen["groups"].items():
        path = WORK / (key + ".json")
        if digest(path) != forecast["source"]:
            raise ValueError("Survey cohort changed")
        for i, r in enumerate(read(path)["items"]):
            pick = forecast["selected"].get(str(i))
            truth, p = from_wkt(r["reference"]), from_wkt(r["start"])
            q = Polygon(pick["outline"]) if pick else p
            was = p.intersection(truth).area / p.union(truth).area
            now = q.intersection(truth).area / q.union(truth).area
            miss = truth.difference(p)
            change = q.difference(p)
            hit = change.intersection(miss).area
            wrong = bool(change.area > 1e-7 and hit < 0.65 * change.area)
            data.append(
                dict(
                    uid=r["uid"],
                    group=key,
                    case=i,
                    kind=r["kind"],
                    count=r["count"],
                    was=was,
                    now=now,
                    changed=bool(pick),
                    false=wrong,
                    more=bool(pick and pick["step"]),
                    recovered=bool(hit and hit >= 0.65 * miss.area and not wrong),
                    missedM2=miss.area * r["g"] ** 2,
                    added=hit * r["g"] ** 2,
                    excess=(change.area - hit) * r["g"] ** 2,
                )
            )
    results = {}
    for key in ("intact", "masked", "level"):
        rows = [r for r in data if r["kind"] == key]
        totals = dict(
            n=len(rows),
            withCandidates=sum(bool(r["count"]) for r in rows),
            worse=sum(r["now"] + 1.0e-7 < r["was"] for r in rows),
            before=np.mean([r["was"] for r in rows]),
            after=np.mean([r["now"] for r in rows]),
        )
        for k in ("changed", "false", "more", "recovered", "missedM2", "added", "excess"):
            totals[k] = sum(r[k] for r in rows)
        results[key] = totals
        print(key, totals)
    write(
        OUT / "stress.json",
        dict(
            summary=results,
            changed=[r for r in data if r["changed"]],
            predictions=digest(OUT / "stress-predictions.json"),
        ),
    )


def score():
    weights()
    pred = read(OUT / "predictions.json")
    if (
        pred["decision"] != digest(OUT / "decision.json")
        or pred["replay"] != digest(Path(__file__))
        or pred["draw"] != digest(Path(drawing.__file__))
        or pred["local"] != digest(WORK / "local.json")
    ):
        raise ValueError("Forecast changed")
    last.base.score(OUT, PREVIOUS)
    print("new", read(OUT / "local.json")["stats"]["edited"]["new"])
    stress_score()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["predict", "score"])
    {"predict": predict, "score": score}[parser.parse_args().action]()
