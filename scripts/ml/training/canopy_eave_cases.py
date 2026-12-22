"""Repeatable ridge obstructions, including the frozen 102-tip comparison."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Point
from shapely.ops import transform

from . import finish_vicmap_canopy_ridge as paired
from . import learn_vicmap_ridge_continuation as old

OUT = Path("docs/mooroolbark-residential/vicmap-photographed-eave")
WORK = Path(".run/vicmap-photographed-eave")
PARENT = old.PARENT.parent / "c13702375b9d6627"
FOCUS = "4fa078ff5ac6a8d4"
bound = old.roofs.sources.bound
corpus = old.corpus


@lru_cache(maxsize=1)
def groups():
    prior = old.groups()
    reg = old.read(bound(PARENT, "enrollment.json"))
    seen = [r for part in reg.values() for r in part]
    seen += old.read(bound(PARENT, "paired-end/exposed-end-controls.json"))["photos"]
    ids, chips = {r["id"] for r in seen}, {r["chip"] for r in seen}

    def select(split, key, cells, count):
        pool = [
            r
            for r in corpus.records(corpus.SURVEY / (split + ".jsonl"))
            if r["source"] == "Swiss roof survey"
            and r["spatialGroup"] in cells
            and old.roofs.sources.viable(r)
            and r["id"] not in ids
            and r["image"]["sha256"] not in chips
        ]
        out = []
        for cell in sorted(cells):
            members = old.roofs.source.order([r for r in pool if r["spatialGroup"] == cell], key)
            n = 0
            for r in members:
                if r["id"] in ids or r["image"]["sha256"] in chips:
                    continue
                out.append(r)
                ids.add(r["id"])
                chips.add(r["image"]["sha256"])
                n += 1
                if n == count:
                    break
        return out

    fit_cells = {r["cell"] for r in reg["train"] if r["role"].startswith("ch-")}
    dev_cells = {r["cell"] for r in reg["dev"] if r["role"].startswith("ch-")}
    test_cells = {r["cell"] for r in reg["fresh"]}
    if fit_cells & dev_cells or fit_cells & test_cells or dev_cells & test_cells:
        raise ValueError("Split shares survey cells")
    extra = select("train", "exposed-eave-training/", fit_cells, 22)
    fresh = select("test", "exposed-eave-confirmation/", test_cells, 6)
    historical = {r["id"] for r in reg["fresh"]}
    frozen = [r for r in corpus.records(corpus.SURVEY / "test.jsonl") if r["id"] in historical]
    return dict(
        train=prior["train"] + [("ch-eave-fit", r) for r in extra],
        dev=prior["dev"],
        original=[("ch-canopy-fresh", r) for r in frozen],
        fresh=[("ch-eave-fresh", r) for r in fresh],
        historical=prior["historic"],
    )


def enroll():
    g = groups()
    rows = {
        name: [
            dict(
                id=r["id"],
                chip=old.roofs.source.vectors.chip(k, r),
                cell=r.get("spatialGroup", r.get("cell")),
                role=k,
            )
            for k, r in group
        ]
        for name, group in g.items()
    }
    prior_model = set(old.read(paired.learned.OUT / "training.json")["fitRoofs"])
    for name in ("original", "fresh", "historical"):
        if prior_model & {r["id"] for r in rows[name]}:
            raise ValueError("Earlier endpoint model used a test roof")
    if (OUT / "enrollment.json").exists() and old.read(OUT / "enrollment.json") != rows:
        raise ValueError("Enrollment changed")
    corpus.save(OUT / "enrollment.json", rows)
    return rows


def control(job):
    k, r = job
    cv2.setNumThreads(1)
    previous = old.earlier.new((k, r))
    row = old.apply(k, r, previous)
    drawn = paired.implications(k, r, row, paired.policy())
    return dict(row=drawn, prior=row["before"])


def fresh_baseline():
    enroll()
    photos = [(k, old.roofs.sources.survey_row(r)) for k, r in groups()["fresh"]]
    old.roofs.source.vectors.make_maps(photos)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(old.fit.prepared, photos, chunksize=2))
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(control, photos, chunksize=2))
    corpus.jsonl(WORK / "fresh-control.jsonl", rows)
    print("Blind baseline on fresh aerials", len(rows), flush=True)


def sites(roof, g, marks, uid, complete, phase):
    rng = np.random.default_rng(old.trials.seed("canopy-ridge/" + phase + "/" + uid))
    edges = []
    ridges = [m for m in marks if m["kind"] == "ridge" and len(m["points"]) == 2]
    for m in ridges:
        p = old.model.path(m)
        if np.linalg.norm(p[1] - p[0]) * g >= 4.2:
            edges += [
                (p, j, True) for j in (0, 1) if roof.exterior.distance(Point(p[j])) * g < 0.42
            ]
    if not ridges and complete and not roof.interiors:
        rim = np.array(roof.minimum_rotated_rectangle.exterior.coords)
        dims, dirs = old.model.axes(np.stack((rim[:-1], rim[1:]), axis=1))
        mid = np.array(roof.representative_point().coords)[0]
        u = dirs[np.argmax(dims)]
        hits = [
            old.model.distances_on_ray(mid, v, roof.exterior, dims.max() * 1.7) for v in (-u, u)
        ]
        if all(hits):
            p = np.stack([mid - u * hits[0][0], mid + u * hits[1][0]])
            if np.linalg.norm(p[1] - p[0]) * g >= 4.2:
                edges.append((p, int(rng.integers(2)), False))
    if len(edges) > 4:
        edges = [edges[i] for i in rng.choice(len(edges), 4, replace=False)]
    return edges, rng


def stimuli(im, roof, g, marks, uid, complete, phase):
    """Use the original cut, canopy and random stream; expose the actual input pixels to either model."""
    edges, rng = sites(roof, g, marks, uid, complete, phase)
    for index, (p, end, real) in enumerate(edges):
        for hidden in (False, True):
            pack = old.trials.clipped(im, roof, g, p, end, rng)
            if pack is None:
                continue
            cut, tip, u = pack
            picture = old.trials.canopy(im, tip, u, g, rng, hidden)
            short = p.copy()
            short[end] = tip
            stub = dict(kind="ridge", points=short.tolist())
            key = f"{uid}/{index}/{'covered' if hidden else 'beside'}"
            group = ("covered" if hidden else "beside") if real else "false-crease"
            yield key, group, picture, cut, [stub], end, p[end] if real else tip
            if not real:
                continue
            shift = tip - p[end]
            src = np.array(im.convert("RGB"))
            shifted = cv2.warpAffine(
                src,
                np.array([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]]),
                src.shape[1::-1],
                borderMode=cv2.BORDER_REFLECT,
            )
            rr = np.random.default_rng(
                old.trials.seed(uid + str(end) + str(hidden) + str(float(tip[0])))
            )
            stopped = old.trials.canopy(Image.fromarray(shifted), tip, u, g, rr, hidden)
            yield key, "true-stop", stopped, cut, [stub], end, tip
            n = u[::-1] * [-1, 1]
            fan = [
                dict(
                    kind="hip", points=[tip.tolist(), (tip + (-u * 1.4 + d * n * 1.7) / g).tolist()]
                )
                for d in (-1, 1)
            ]
            yield key, "intact-junction", picture, cut, [stub, *fan], end, tip


def stepped_outline(cut, origin, direction, shift, g):
    def move_cap(x, y):
        pts = np.column_stack([x, y])
        amount = np.clip(((pts - origin) @ direction * g + 3.0) / 2.75, 0, 1)
        moved = pts + amount[:, None] * shift
        return moved[:, 0], moved[:, 1]

    return transform(move_cap, cut)


def old_choice(frame, lines, slot, end):
    qs = frame.proposals(lines, slot, end)
    if not qs:
        return None
    screen, t = old.policy()
    x = np.array([q["x"] for q in qs])
    scores = old.screened(x, old.posterior(x), screen)
    j = int(np.argmax(scores))
    return qs[j] if scores[j] >= t else None


if __name__ == "__main__":
    fresh_baseline()
