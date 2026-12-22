"""Apply the offline trial to frozen inputs. Do not pass source review photos or labels to inference."""

from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from . import collect_eave_shadow_join as trainset
from . import infer_eave_shadow_join as decision
from .collect_eave_shadow_join import OUT, SPLIT, WORK, archive, digest, old, read, save

LOCK = OUT / "lock.json"
LOCAL = OUT / "local.json"
SURVEY = WORK / "decisions.json"
STRESS = WORK / "stress.json"
GUIDES = archive.prior.run.supervisor.guides.OUT / "guides.json"
INPUTS = archive.prior.score.LOCAL / "local-inputs.json"
FRAMES = archive.prior.archive.parts.PREV / "predictions.json"


def bound_inputs():
    if digest(INPUTS) != read(INPUTS.parent / "local.json")["inputs"]:
        raise ValueError("Local inputs changed")
    records = {r["id"]: r for r in read(INPUTS)}
    _, guides = archive.prior.run.supervisor.identity()
    frames = read(FRAMES)["rows"]
    wide = read(archive.OLD / "wide.json")["id"]
    for r in read(old.LOCAL):
        k = r["code"]
        x = records[k]
        photo = old.original(r, frames, wide)
        info = frames[k]["frame"]
        off = np.asarray(info["offset"]) + r["pad"]
        if not np.array_equal(np.asarray(info["bounds"][:2]) + info["offset"], x["bounds"][:2]):
            raise ValueError("Source frame changed")
        a = guides[k]
        guide = translate(Polygon(a["ring"], a["holes"]), *off) if a else None
        before = translate(Polygon(x["eave"]["ring"], x["eave"]["holes"]), *off)
        with Image.open(photo) as file:
            rgb = np.asarray(file.convert("RGB"))
        yield r, before, guide, rgb


def stress(x, p):
    """Challenge on actual recessed eaves, once intact and once filled in by 40 cm.
    A shifted guide points inwards even on the intact trial. No pixels are changed.
    """
    if not p.is_valid or p.interiors or p.is_empty or not 6 <= len(p.exterior.coords) - 1 <= 24:
        return []
    g = x["metresPerPixel"]
    xy = decision.ccw(p)
    for i in range(len(xy)):
        pts = np.roll(xy, -i, axis=0)
        a, b, c = pts[:3]
        u = a - b
        v = c - b
        if u[0] * v[1] - v[0] * u[1] < 0:
            continue
        if abs(decision.unit(u) @ decision.unit(v)) > 0.03:
            continue
        base = Polygon(np.vstack([a + c - b, pts[3:]]))
        box = decision.step(p, base, g)
        if box is None:
            continue
        start, along, side, long, short = box
        if short < 0.96:
            continue
        xy0 = (pts - start) @ np.linalg.inv(np.stack([along, side])) * g
        move = (
            (np.abs(xy0[:, 1] - short) < 0.03) & (xy0[:, 0] >= -0.03) & (xy0[:, 0] <= long + 0.03)
        )
        if move.sum() != 2:
            continue

        def altered(delta, pts=pts, move=move, side=side):
            a = pts.copy()
            a[move] += delta * side / g
            return Polygon(a)

        harmed, misleading = altered(-0.40), altered(0.40)
        if not harmed.is_valid or not misleading.is_valid:
            continue
        rgb = np.asarray(archive.bank.image(x))
        checks = []
        for kind, old_p, guide in (("intact", p, misleading), ("simulated", harmed, p)):
            r = dict(
                code=x["id"],
                g=g,
                after=decision.ccw(old_p).tolist(),
                holes=[],
                pad=0,
                sha=x["image"]["sha256"],
                levels=dict(route="one"),
                frame="local",
                route="test",
            )
            out = decision.perimeter(r, base, guide, rgb)
            checks.append(dict(**out, kind=kind))
        return checks
    return []


def signature():
    return (
        decision.fit.sources()
        | {
            str(p): digest(p)
            for p in [
                Path(__file__),
                Path(decision.__file__),
                Path(decision.align.__file__),
                Path(trainset.parent.__file__),
                Path(__file__).with_name("judge_eave_shadow_join.py"),
                Path(old.infer.geom.__file__),
                Path(old.__file__),
                Path(old.infer.__file__),
                Path(old.infer.fit.__file__),
                Path(old.archive.prior.score.__file__),
                Path(trainset.parent.gate.judge.__file__),
                Path(trainset.parent.gate.judge.grade.__code__.co_filename),
                INPUTS,
                GUIDES,
                FRAMES,
                decision.fit.WEIGHTS,
                LOCAL,
                SURVEY,
                STRESS,
            ]
        }
        | read(SPLIT)["files"]
    )


def verify():
    if read(LOCK) != signature() or any(digest(Path(k)) != v for k, v in read(LOCK).items()):
        raise ValueError("Stale forecast lock")
    decision.fit.load()


def run():
    if trainset.verify() != read(SPLIT):
        raise ValueError("Stale parent")
    heads = decision.fit.load()
    save(LOCAL, [decision.perimeter(*entry) for entry in bound_inputs()])
    forecasts = {}
    challenges = []
    for group, oldrows in read(old.LEVELS).items():
        batch = []
        for x, r in zip(old.source(group), oldrows, strict=True):
            if (x["id"], x["image"]["sha256"], x["metresPerPixel"]) != (
                r["code"],
                r["sha"],
                r["g"],
            ):
                raise ValueError("Input mismatch")
            p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
            seam = r["after"]["route"] == "split" and r.get("probe")
            rgb = np.asarray(archive.bank.image(x)) if seam else None
            out = decision.seam(rgb, p, r["g"], r, heads)
            out["after"] = dict(route="check shadow") if out["veto"] else r["after"]
            if out["after"].get("route") == "split":
                trainset.parent.emit(p, out["after"])
            batch.append(out)
            if group == "additional":
                challenges.extend(stress(x, p))
        forecasts[group] = batch
        print(group, len(batch), flush=True)
    save(SURVEY, forecasts)
    save(STRESS, challenges)
    save(LOCK, signature())
    verify()
    print(digest(LOCK), len(challenges))


if __name__ == "__main__":
    run()
