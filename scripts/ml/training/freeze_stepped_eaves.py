"""Generate the paired forecast once and require an identical replay. No local labels."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from . import calibrate_stepped_eaves as cal
from . import local_eave_routing as local
from . import score_eave_routing as old
from .train_stepped_eaves import OUT, PRIOR, WORK, digest, model, read, save

LOCK = OUT / "locked.json"
PRED = OUT / "predictions.json"
CAND = WORK / "rectangles.json"
MODES = ("edges", "shapeOnly", "rank", "trial")
TEST = ("confirmation", "unseen")
PARENT = "763c66887eb4c74968c6d6ae9d100203b3045fce3f6f0bcdf50b57259a598572"


def init():
    global heads, ranker
    cv2.setNumThreads(1)
    heads = cal.weights()
    meta = read(OUT / "selector.json")
    if (
        meta["signature"] != cal.signature()
        or meta["sha"] != digest(OUT / "selector.npz")
        or meta["fit"] != digest(OUT / "fit.json")
    ):
        raise ValueError("Selector identity")
    ranker = dict(np.load(OUT / "selector.npz"))


def signature():
    files = [
        Path(__file__),
        Path(__file__).with_name("score_stepped_eaves.py"),
        Path(model.__file__),
        Path(model.continuation.__code__.co_filename),
        Path(model.logits.__code__.co_filename),
        Path(model.sample.__code__.co_filename),
        Path(cal.__file__),
        Path(cal.bank.__file__),
        Path(cal.losses.__code__.co_filename),
        Path(cal.weights.__code__.co_filename).with_name("train_stepped_eaves.py"),
        Path(local.__file__),
        Path(old.__file__),
        Path(old.old.parent.judge.measure.__code__.co_filename),
        OUT.parent / "2026-12-15-stepped-eaves.md",
        PRIOR / "extent-inputs.json",
        PRIOR / "predictions.json",
        PRIOR / "report.json",
        *[
            OUT / n
            for n in (
                "inside.npz",
                "stop.npz",
                "selector.npz",
                "fit.json",
                "selector.json",
                "splits.json",
                "calibration.json",
            )
        ],
        PRED,
        CAND,
    ]
    # The experiment decision is append-only after the initial plan.
    return {
        str(f.resolve().relative_to(Path.cwd())): hashlib.sha256(
            f.read_bytes().split(b"\n## Result")[0].rstrip()
        ).hexdigest()
        if f.suffix == ".md"
        else digest(f)
        for f in files
    }


def calibration():
    x, t, keys = cal.load("calibration")
    idx = np.repeat(np.arange(len(keys)), keys[:, 2])
    scores = model.scores(x, model.expit(model.logits(x, ranker)))
    results = {}
    for name, score in scores.items():
        order = np.argsort(-score, kind="stable")
        i = order[np.unique(idx[order], return_index=True)[1]]
        i = i[score[i] > 0]
        results[name] = dict(
            n=len(i),
            intact=int((keys[idx[i], 1] == 0).sum()),
            wrong=int((t[i, 0] < 0.65).sum()),
            otherLevel=int((t[i, 2] > 0.05).sum()),
            supported=int(((t[i, 0] >= 0.65) & (t[i, 1] >= 0.65)).sum()),
        )
    save(
        OUT / "calibration.json",
        dict(total=len(keys), cases=int(keys[:, 1].sum()), options=len(x), results=results),
    )


def local_inputs():
    if digest(PRIOR / "predictions.json") != PARENT:
        raise ValueError("Parent changed")
    base = {v["code"]: v for v in read(PRIOR / "predictions.json")["local"]}
    windows = read(PRIOR / "extent-inputs.json")["windows"]
    seen = []
    for uid, p, rgb, g, near, protect, src in local.sources():
        oldrow = base[uid]
        if (
            not p.equals_exact(Polygon(oldrow["before"], oldrow["holes"]), 1e-6)
            or g != oldrow["g"]
            or oldrow["frame"] != src["frame"]["chipSha256"]
        ):
            raise ValueError("Wrong starting geometry or crop")
        seen.append([uid, None, oldrow["frame"]])
        extra = windows.get(uid)
        pad = 0
        image = oldrow["frame"]
        if extra:
            file = WORK.parent / "eave-routing" / "extent/chips" / (uid + ".png")
            pad = extra["pad"]
            image = extra["chipSha256"]
            if digest(file) != image or pad <= 0:
                raise ValueError("Wrong window")
            wide = cv2.imread(str(file))[:, :, ::-1].copy()
            if not np.array_equal(wide[pad:-pad, pad:-pad], rgb):
                raise ValueError("Failed pixel registration")
            rgb = wide
            p = translate(p, pad, pad)
            near = [translate(v, pad, pad) for v in near]
        yield uid, p, rgb, g, near, protect, pad, image
    if sorted(seen) != sorted(read(OUT / "splits.json")["local"]) or len(seen) != 190:
        raise ValueError("Local membership")


def predict(uid, p, rgb, g, near, protect, pad, sha):
    reason, active, items = model.recover(p, rgb, g, near, heads, ranker, protect)

    def coords(a):
        return (np.asarray(a) - pad).tolist()

    actions = {k: coords(a["ring"].exterior.coords) for k, a in active.items() if k in MODES}
    vote = active.get("trial")
    hit = None
    if vote:
        q = vote["ring"]
        # Insert a mapped building into the far portion. A veto must
        # preserve the entire source, even when several shapes scored well.
        rect = vote["rect"].copy()
        rect[[0, 3]] = (rect[[0, 3]] + rect[[1, 2]]) * 0.5
        blocked, other, _ = model.recover(
            p, rgb, g, near + [Polygon(rect)], heads, ranker, protect
        )
        if blocked != "neighbour" or "trial" in other or not model.permit(p, q, g, near):
            raise ValueError("Failed peer veto")
        hit = dict(
            area=float(vote["area"]),
            patch=coords(vote["rect"]),
            inside=vote["inside"],
            stop=vote["stop"],
            peerTest=blocked,
        )
    result = dict(
        code=uid, image=sha, reason=reason, actions=actions, n=len(items), pad=pad, selected=hit
    )
    return result, [np.round(a["rect"] - pad, 5).tolist() for a in items]


def external(job):
    group, idx, row = job
    p, _, rgb, g, seed = cal.bank.survey(row)
    photo = row["input"]["image"]["sha256"]
    out = []
    for name, q in [("clean", p)] + [(n, v) for n, v in cal.losses(p, g, seed) if n == "wing"]:
        uid = f"{group}-{idx}-{name}"
        result, candidates = predict(uid, q, rgb, g, [], False, 0, photo)
        result.update(before=list(q.exterior.coords), g=g, index=idx, kind=name, site=group)
        out.append((result, candidates))
    return out


def run():
    init()
    calibration()
    groups = {"local": [], "survey": []}
    cache = {}

    def accept(group, out):
        row, rects = out
        if row["code"] in cache:
            raise ValueError("Duplicate case")
        groups[group].append(row)
        cache[row["code"]] = rects

    for data in local_inputs():
        accept("local", predict(*data))
    print("Local outputs generated", flush=True)

    def jobs():
        for group in TEST:
            for i, row in cal.tasks(group):
                yield group, i, row

    with ProcessPoolExecutor(5, initializer=init) as pool:
        for batch in pool.map(external, jobs(), chunksize=5):
            for out in batch:
                accept("survey", out)
    save(CAND, cache)
    save(PRED, groups)
    save(LOCK, signature())
    print("Locked", digest(LOCK), {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    run()
