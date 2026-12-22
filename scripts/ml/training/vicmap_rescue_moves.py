"""Find alternative lines within individual wings and describe the change to the whole drawing."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import draw_vicmap_fold_rescue as first
from . import fit_vicmap_fold_rescue as fit
from . import vicmap_rescue_roofs as roofs
from .vicmap_rescue_roofs import OUT, WORK

model = first.model


def extras():
    group = roofs.roster()
    taken = {r["id"] for rows in group.values() for k, r in rows}
    chips = {roofs.source.vectors.chip(k, r) for rows in group.values() for k, r in rows}
    cells = {q["spatialGroup"] for k, q in group["fit"] if k.startswith("ch-")}
    pool = [
        q
        for q in roofs.corpus.records(roofs.corpus.SURVEY / "train.jsonl")
        if q["source"] == "Swiss roof survey"
        and q["spatialGroup"] in cells
        and q["id"] not in taken
        and q["image"]["sha256"] not in chips
        and roofs.sources.viable(q)
    ]
    extra = []
    for cell in sorted(cells):
        ordered = roofs.source.order(
            [q for q in pool if q["spatialGroup"] == cell], "train-drawing-delta/"
        )
        for pitched, limit in [(True, 10), (False, 7)]:
            found = [
                q
                for q in ordered
                if any(v["kind"] in model.KINDS for v in q["internalLines"]) == pitched
            ]
            extra.extend(("ch-fit", q) for q in found[:limit])
    return extra


def prepare():
    rows = extras()
    record = [
        dict(id=r["id"], chip=roofs.source.vectors.chip(k, r), cell=r["spatialGroup"])
        for k, r in rows
    ]
    dest = OUT / "additional-fit.json"
    if dest.exists() and json.loads(dest.read_bytes()) != record:
        raise ValueError("Additional fitting roofs changed")
    roofs.corpus.save(dest, record)
    jobs = [(k, roofs.sources.survey_row(r)) for k, r in rows]
    roofs.source.vectors.make_maps(jobs)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(fit.prepared, jobs, chunksize=2))
    print("Additional separate fitting roofs", len(rows), flush=True)


def nearby_choices(p, prob, x, n, g):
    """Give each roof region and bearing a chance, including weaker but longer folds."""
    length, axis = model.axes(p * g)
    span = max(1.0, float(x[0, 67]))
    size = max(2.3, 0.22 * np.expm1(span))
    main = axis[np.argmax(length)]
    basis = np.stack([main, main[::-1] * [-1, 1]])
    mid = (p.mean(1) - p.mean((0, 1))) * g @ basis.T
    cell = np.floor(mid / size).astype(int)
    theta = (np.arctan2(axis @ basis[1], axis @ basis[0]) % np.pi) / np.pi
    direction = np.floor(theta * 6).astype(int)
    bysize = (length > size * 1.7).astype(int)
    groups = np.column_stack((cell, direction, bysize))
    qmap = {(c.index, c.kind): c for c in model.shortlist(p, prob, n, g)}
    for i, kind in enumerate(model.KINDS, 1):
        score = prob[:, i]
        rank = score * (0.30 + 0.70 * np.minimum(length, 18) / 18)
        visual = np.clip(x[:, 3 + 9 * (i - 1) + 2] + x[:, 63] * 0.12 + x[:, 65] * 0.06, 0, 1.5)
        keep = np.flatnonzero((score > 0.10) & (score > 0.50 * prob[:, 1:].max(1)))
        for merit, limit in [
            (rank, 78),
            ((score + 0.03) ** 0.40 * (0.10 + visual) * np.sqrt(np.minimum(length, 16)), 45),
        ]:
            order = keep[np.argsort(-merit[keep], kind="stable")]
            _, firstidx = np.unique(groups[order], axis=0, return_index=True)
            for j in order[np.sort(firstidx)[:limit]]:
                qmap[j, kind] = model.Choice(int(j), kind, float(score[j]), float(rank[j]))
    return list(qmap.values())


def geometry(p, base, g):
    if not len(base):
        return [], []
    lengths, dirs = model.axes(base * g)
    size, u = model.axes(p[None] * g)
    u = u[0]
    size = size[0]
    alignment = abs(dirs @ u)
    change = (base - p[0]) @ u * g
    common = np.maximum(0.0, np.minimum(change.max(1), size) - np.maximum(change.min(1), 0.0))
    offset = abs((base.mean(1) - p.mean(0)) @ (u[::-1] * [-1, 1])) * g
    similar = (
        (alignment >= np.cos(np.deg2rad(11)))
        & (offset <= 0.86)
        & (common >= 0.47 * np.minimum(size, lengths))
    )
    # Filter impossible pairs cheaply, then use the production overlap rule on nearby parallels.
    far = segment_boxes(p, base, g)
    parallel = [
        j
        for j in np.flatnonzero((alignment >= 0.965) & far & ~similar)
        if model.graph.conflicts(p, base[j], g)
    ]
    ab = p[1] - p[0]
    cd = base[:, 1] - base[:, 0]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    den = cross(ab, cd)
    allowed = abs(den) > 1.0e-8
    delta = base[:, 0] - p[0]
    t = np.divide(cross(delta, cd), den, out=np.zeros(len(base)), where=allowed)
    s = np.divide(cross(delta, ab), den, out=np.zeros(len(base)), where=allowed)
    crossids = np.flatnonzero(
        allowed & (np.minimum(t, 1 - t) * size > 0.4) & (np.minimum(s, 1 - s) * lengths > 0.4)
    )
    return list(np.flatnonzero(similar)) + parallel, [(int(j), float(t[j])) for j in crossids]


def segment_boxes(p, base, g):
    return ((base.max(1) + 0.9 / g >= p.min(0)) & (p.max(0) + 0.9 / g >= base.min(1))).all(1)


def continuous_run(candidate, fragments, g):
    """A single physical axis may replace end-to-end fragments, without flattening a bend."""
    if not 2 <= len(fragments) <= 3:
        return False
    length, unit = model.axes(candidate[None] * g)
    sizes, dirs = model.axes(fragments * g)
    if np.min(abs(dirs @ dirs.T)) < np.cos(np.deg2rad(9)) or np.min(abs(dirs @ unit[0])) < np.cos(
        np.deg2rad(10)
    ):
        return False
    st = (fragments - candidate[0]) @ unit[0] * g
    order = np.argsort(st.min(1))
    left, right = st.min(1)[order], st.max(1)[order]
    gap = left[1:] - right[:-1]
    if np.any(gap < -0.42) or np.any(gap > 0.70):
        return False
    if any(
        np.linalg.norm(fragments[a, :, None] - fragments[b, None, :], axis=2).min() * g > 0.78
        for a, b in zip(order[:-1], order[1:], strict=True)
    ):
        return False
    return (
        left[0] >= -0.43
        and right[-1] <= length[0] + 0.43
        and length[0] >= sizes.max() + 0.85
        and length[0] <= 1.55 * (right[-1] - left[0]) + 0.6
    )


def proposals(a):
    p = a["paths"]
    x = a["x"]
    g = float(a["g"])
    base = json.loads(str(a["base"]))
    n = len(base)
    if not len(p):
        return [], []
    prob = model.graph.probabilities(fit.weights(), x)
    routes = first.surface.scores(a)
    choices = nearby_choices(p, prob, x, n, g)
    size, directions = model.axes(p * g)
    # Also inspect the strongest extended alternative along each incumbent's direction.
    corridors = []
    for j, b in enumerate(base):
        u = directions[j]
        st = (p - p[j, 0]) @ u * g
        dist = abs((p.mean(1) - p[j].mean(0)) @ (u[::-1] * [-1, 1])) * g
        overlap = np.minimum(st.max(1), size[j]) - np.maximum(st.min(1), 0.0)
        idx = np.flatnonzero(
            (abs(directions @ u) > 0.982)
            & (dist < 0.9)
            & (overlap > 0.50 * np.minimum(size[j], size))
        )
        corridors.append(idx)
        kind = b["kind"]
        ki = 1 + model.KINDS.index(kind)
        mer = prob[idx, ki] * (0.30 + 0.70 * np.minimum(size[idx], 18) / 18)
        choices.extend(
            model.Choice(int(i), kind, float(prob[i, ki]), float(prob[i, ki]))
            for i in idx[np.argsort(-mer, kind="stable")[:4]]
        )
    for j, b in enumerate(base):
        for h in range(j):
            if (
                base[h]["kind"] != b["kind"]
                or abs(directions[j] @ directions[h]) < np.cos(np.deg2rad(9))
                or np.linalg.norm(p[h, :, None] - p[j, None, :], axis=2).min() * g > 0.78
            ):
                continue
            idx = np.intersect1d(corridors[h], corridors[j])
            idx = idx[size[idx] >= max(size[h], size[j]) + 0.85]
            ki = 1 + model.KINDS.index(b["kind"])
            merit = prob[idx, ki] * np.minimum(size[idx], 1.5 * (size[h] + size[j]))
            choices.extend(
                model.Choice(int(i), b["kind"], float(prob[i, ki]), float(prob[i, ki]))
                for i in idx[np.argsort(-merit, kind="stable")[:8]]
            )
    moves = []
    features = []
    seen = set()
    for c in choices:
        i = c.index
        k = 1 + model.KINDS.index(c.kind)
        if (i, k) in seen:
            continue
        seen.add((i, k))
        v = p[i]
        cut = 0.0
        block, crosses = geometry(v, p[:n], g)
        block = sorted(set(int(b) for b in block))
        crosses = [(h, t) for h, t in crosses if h not in block or not model.same_axis(v, p[h], g)]
        merge = len(block) > 1
        if merge and (
            any(base[h]["kind"] != c.kind for h in block) or not continuous_run(v, p[block], g)
        ):
            continue
        if len(crosses) > 1 or (block and crosses):
            continue
        if crosses:
            j, t = crosses[0]
            cut = min(t, 1 - t) * size[i]
            if cut > min(1.5, 0.27 * size[i]):
                continue
            v = v.copy()
            v[0 if t < 0.5 else 1] = v[0] + t * (v[1] - v[0])
        j = max(block, key=lambda h: size[h]) if block else -1
        swap = j >= 0
        if swap:
            if not model.same_axis(v, p[j], g):
                continue
            if (
                c.kind == base[j]["kind"]
                and min(
                    np.linalg.norm(v - p[j], axis=1).max(),
                    np.linalg.norm(v - p[j, ::-1], axis=1).max(),
                )
                * g
                < 0.15
            ):
                continue
            if size[j] - (size[i] - cut) > min(0.9, 0.12 * size[j]):
                continue
            neighbours = [p[idx] for idx in range(n) if idx not in block]
            if any(not model.keeps_junctions(p[h], v, neighbours, g) for h in block):
                continue
        elif i < n:
            continue
        new = dict(
            kind=c.kind,
            points=v.round(5).tolist(),
            score=round(c.probability, 5),
            source="native roof drawing change",
        )
        oldprob = float(prob[j, 1 + model.KINDS.index(base[j]["kind"])]) if swap else 0.0
        # Use independent photographic, structural and incumbent evidence when comparing the actual change.
        cols = [
            k,
            float(swap),
            float(swap and c.kind == base[j]["kind"]),
            size[i] - cut,
            cut,
            size[j] if swap else 0.0,
            (size[i] - cut) / max(1, size[j]) if swap else 1.0,
            c.probability,
            oldprob,
            c.probability - oldprob,
            routes["roof"],
            routes[c.kind],
            *prob[i],
            float(crosses != []),
            len(base),
            len(block),
            sum(size[h] for h in block),
        ]
        selected = [
            0,
            2,
            4,
            5,
            13,
            14,
            22,
            23,
            31,
            33,
            34,
            39,
            44,
            48,
            50,
            52,
            54,
            58,
            62,
            64,
            66,
            67,
            68,
            70,
            73,
            81,
            86,
            96,
            102,
            107,
            111,
        ]
        curr = x[i, selected]
        cols = np.r_[
            cols, curr, (curr - x[j, selected]) if swap else np.zeros(len(selected)), x[i, -21:]
        ]
        features.append(cols)
        moves.append(
            dict(
                action="merge" if merge else "replace" if swap else "add",
                slot=int(j),
                replaces=block,
                after=new,
            )
        )
    return moves, np.asarray(features, dtype="float32")


@lru_cache(maxsize=1)
def signature():
    return first.old.sha(Path(__file__)) + first.packet_signature()


def load(k, r):
    a = fit.pack(k, r)
    uid = r["id"]
    chip = str(a["chip"])
    dest = WORK / "moves" / (uid + ".npz")
    if dest.exists():
        with np.load(dest, allow_pickle=False) as cached:
            if str(cached["sig"]) == signature() and str(cached["chip"]) == chip:
                return (
                    json.loads(str(cached["moves"])),
                    cached["x"],
                    json.loads(str(a["base"])),
                    float(a["g"]),
                )
    moves, x = proposals(a)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp, sig=signature(), chip=chip, moves=json.dumps(moves, sort_keys=True), x=x
    )
    temp.replace(dest)
    return moves, x, json.loads(str(a["base"])), float(a["g"])


if __name__ == "__main__":
    cv2.setNumThreads(1)
    prepare()
