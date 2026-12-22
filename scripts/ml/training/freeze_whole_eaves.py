"""Predict using an isolated photo and rough outline. Seal before assessment."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from .. import roof_extent_repairs as repair
from . import freeze_eave_shadow_join as parent
from . import route_whole_eaves as route
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_whole_eaves import OUT, WORK, prior, verify

LOCAL = prior.gate.replay.run.LOCAL
REG = prior.OUT / "registration.json"
PRED = WORK / "frozen.json"
LOCK = OUT / "freeze.json"
STRICT = 0.97


def dump(p):
    return [list(p.exterior.coords), [list(h.coords) for h in p.interiors]]


def poly(data):
    return Polygon(*data)


def local_inputs():
    reg = read(REG)
    frames = read(parent.FRAMES)["rows"]
    wide = read(archive.OLD / "wide.json")["id"]
    for x in read(LOCAL):
        r = x["input"]
        k = r["code"]
        path = old.original(r, frames, wide)
        frame = reg[k]
        if frame["sha"] != r["sha"]:
            raise ValueError("Photo changed")
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"))
        yield dict(
            code=k,
            p=Polygon(r["before"], r["holes"]),
            rgb=rgb,
            g=r["g"],
            kind="local",
            photo=dict(path=str(path), sha256=r["sha"]),
            origin=frame["origin"],
            frame=repair.capture(frame),
        )


def clean(x):
    # A collapsed, zero-area interior ring invalidates one input. No area changes.
    e = x["eave"]
    holes = [h for h in e["holes"] if len({tuple(pt) for pt in h}) >= 3]
    poly = Polygon(e["ring"], holes)
    if not poly.is_valid or poly.area != Polygon(e["ring"], e["holes"]).area:
        raise ValueError("Invalid reference " + x["id"])
    return dict(x, eave=dict(e, holes=holes))


def damage():
    cases = old.source("holdout")
    roster = read(archive.GROUPS["holdout"].MANIFEST)["cases"]
    for j, i in enumerate(verify()["evaluation"]["indices"]):
        x = clean(cases[i])
        if [x["id"], x["tile"], x["image"]["sha256"]] != roster[i]:
            raise ValueError("Wrong roster")
        r, y = route.decode(x, j + 200000, ("clip", "corner", "extra")[j % 3])
        yield r, None
        yield dict(r, p=y, kind="intact"), None
    yield None


def behind_leaves(p, items, rgb, g):
    # A ragged detour with two sustained perpendicular rails is distinct from a clean setback.
    out = p
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    for _, b, kind, _vec in items:
        if kind != "corner" or len(b.exterior.coords) < 6 or not 1.5 < b.area * g * g < 24:
            continue
        pixels = hsv[repair.mask(b, rgb.shape) > 0]
        canopy = (
            (pixels[:, 0] >= 31)
            & (pixels[:, 0] <= 90)
            & (pixels[:, 1] > 42)
            & (pixels[:, 2] > 25)
        )
        if canopy.mean() < 0.30:
            continue
        proposal = repair.change(out, 1, b)
        if proposal and proposal.length < out.length - 1 / g:
            out = proposal
    return out


def candidate(r, neural, items, ratings, cutoff):
    p, g = r["p"], r["g"]
    tree = behind_leaves(p, items, r["rgb"], g)
    trial, actions = repair.decide(tree, items, ratings, cutoff)
    strict, selected = repair.decide(tree, items, ratings, STRICT)
    row = dict(
        code=r["code"],
        photo=r["photo"],
        g=g,
        kind=r["kind"],
        actions=actions,
        selected=selected,
        options=len(items),
        shapes={
            k: dump(u)
            for k, u in dict(
                before=p, hull=p.convex_hull, mask=neural, trees=tree, trial=trial, strict=strict
            ).items()
        },
    )
    return row


def full_view(data, examples):
    """One hypothesis per record. Never merge saved records or change the scoring boundary."""
    for r, row in zip(examples, data, strict=True):
        p = r["p"]
        extent = r["frame"]
        outside = extent.exterior.intersection(p.boundary.buffer(1.1)).length
        row["frame"] = dump(extent)
        row["clipped"] = outside > 10
        best = None
        q = poly(row["shapes"]["trial"])
        for s in examples:
            if r is s or not row["clipped"]:
                continue
            delta = np.asarray(s["origin"]) - r["origin"]
            if np.abs(delta).max() > max(r["rgb"].shape + s["rgb"].shape):
                continue
            other = translate(s["p"], *delta)
            overlap = p.intersection(other).area
            if overlap <= 0.60 * min(p.area, other.area) or overlap < 0.2 * max(
                p.area, other.area
            ):
                continue
            if not repair.same_grid(r, s):
                continue
            if best is None or overlap > best[0]:
                best = overlap, other, s["code"]
        reason = "single view"
        whole = q
        if best:
            _, other, code = best
            twin = next(v for v in data if v["code"] == code)
            twin_input = next(v for v in examples if v["code"] == code)
            peer = translate(
                poly(twin["shapes"]["trees"]), *(np.asarray(twin_input["origin"]) - r["origin"])
            )
            joint = poly(row["shapes"]["trees"]).union(peer)
            if joint.geom_type == "Polygon" and joint.is_valid and not joint.interiors:
                whole = joint.simplify(0.45)
                reason = "overlapping views"
                row["peer"] = code
        if reason == "single view" and row["clipped"]:
            addition = poly(row["shapes"]["mask"]).difference(extent)
            for b in repair.parts(addition):
                if b.area * r["g"] ** 2 < 1:
                    continue
                enlarged = whole.union(b.buffer(0.7)).simplify(0.75)
                if (
                    enlarged.geom_type == "Polygon"
                    and enlarged.is_valid
                    and not enlarged.interiors
                    and enlarged.area < 1.9 * p.area
                ):
                    whole = enlarged
                    reason = "outside crop"
        row["whole"] = dump(whole)
        row["source"] = reason


def predict(model, classifier, cutoff, source):
    for idx, (r, _, neural, items) in enumerate(route.evaluate(model, source)):
        values = classifier.predict([z[3] for z in items]) if items else []
        yield candidate(r, neural, items, values, cutoff)
        if idx % 400 == 0:
            print(idx)


def signature():
    from . import judge_whole_eaves as judge

    return {
        str(f): digest(f)
        for f in [
            Path(__file__),
            PRED,
            OUT / "route.json",
            REG,
            LOCAL,
            Path(judge.__file__),
            Path(judge.scoring.__file__),
            parent.FRAMES,
            archive.PRIOR / "extent.json",
            WORK / "packet.json",
        ]
    }


def run():
    info = route.check("route.json")
    model = route.load()
    classifier = joblib.load(route.MODEL)

    def infer(source):
        return list(predict(model, classifier, info["cutoff"], source))

    examples = list(local_inputs())
    data = infer([(r, None) for r in examples] + [None])
    full_view(data, examples)
    print("local", len(data))
    evaluation = infer(damage())
    if len(data) != 190 or len(evaluation) != 1920:
        raise ValueError("Missing predictions")
    save(PRED, dict(local=data, evaluation=evaluation))
    save(LOCK, dict(files=signature(), strict=STRICT, paired=960, local=len(data)))
    print(digest(LOCK))


if __name__ == "__main__":
    run()
