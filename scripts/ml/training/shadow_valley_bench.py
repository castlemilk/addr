"""Train on separate roofs and compare shadow-affected valley reviews against sealed surveys."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import eave_valley_paths as paths
from .. import review_drainage_steps as runs
from .. import roof_drainage_seams as seams
from .. import shadow_valleys as model
from .. import valley_path_ranking as parent
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..query_small_eaves import rank_path_options
from ..roof_skeleton_events import bounded_solver
from . import bench_valley_path_ranking as earlier
from . import fit_eave_valley_paths as candidates
from .audit_raised_valleys import ARCHIVE, REPORT, WORK
from .drainage_roof_samples import photographs
from .score_drainage_seams import eave, inputs, refs
from .score_stepped_roofs import drawn, shell
from .small_eave_returns import digest, read, write

OUT = REPORT / "shadow-valleys"
TMP = Path(".run/shadow-valleys")
FRESH = ("stgallen", "zug", "biel")
FIT = earlier.FIT
REPLAY = ("schaffhausen", "luzern", "replay84", "aarau")
SCENARIOS = ("original", "cast")


def seed(uid):
    return int(hashlib.sha256(("roof-lighting/" + uid).encode()).hexdigest()[:12], 16)


def cast(photo, roof, g, uid):
    """Apply a reproducible partial cast independently of interior annotations and predictions."""
    rng = np.random.default_rng(seed(uid))
    a = np.asarray(photo.convert("RGB"))
    yy, xx = np.indices(a.shape[:2])
    lo = np.array(roof.bounds[:2])
    hi = np.array(roof.bounds[2:])
    center = (hi + lo) / 2
    center += (hi - lo) * rng.uniform(-0.13, 0.13, size=2)
    angle = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(angle), np.sin(angle)])
    tangent = ((xx - center[0]) * u[0] + (yy - center[1]) * u[1]) * g
    normal = (-(xx - center[0]) * u[1] + (yy - center[1]) * u[0]) * g
    if rng.random() < 0.5:
        normal += 0.18 * np.tanh(tangent / 0.45)
    else:
        normal += rng.uniform(0.25, 1.15) * np.sin(
            tangent / rng.uniform(0.65, 2.2)
        ) + 0.25 * np.sin(2.1 * tangent + 0.7)
    alpha = (0.5 + 0.5 * np.tanh(normal / rng.uniform(0.10, 0.42))).astype(np.float32)
    s = rng.uniform(0.25, 0.48)
    gain = np.array([s * 0.93, s, s * 1.18], np.float32)
    dark = a * gain + [1, 2, 3]
    mixed = np.uint8(np.clip(np.rint(a + (dark - a) * alpha[:, :, None]), 0, 255))
    return Image.fromarray(mixed), alpha


def truth_quality(proposals, missing):
    if not len(missing) or not len(proposals):
        return np.zeros((len(proposals), 2), np.float32)
    q = np.asarray(proposals)
    r = np.asarray(missing)

    # Sample both directions so a stripe covering half a valley cannot earn a full label.
    def fraction(a, b):
        t = np.linspace(0, 1, 25)
        pt = a[:, :1] + (a[:, 1:] - a[:, :1]) * t[None, :, None]
        v = pt[:, None] - b[None, :, 0, None]
        delta = b[:, 1] - b[:, 0]
        loc = np.clip(
            np.einsum("abkd,bd->abk", v, delta) / (delta**2).sum(1).clip(0.001)[None, :, None], 0, 1
        )
        dist = np.linalg.norm(v - loc[:, :, :, None] * delta[None, :, None], axis=3)
        return np.mean(dist <= 0.50, axis=2)

    qd = q[:, 1] - q[:, 0]
    rd = r[:, 1] - r[:, 0]
    direction = abs(qd @ rd.T) / (
        np.linalg.norm(qd, axis=1)[:, None] * np.linalg.norm(rd, axis=1)
    ).clip(0.001)
    share = np.minimum(fraction(q, r), fraction(r, q).T)
    share[direction < np.cos(np.deg2rad(20))] = 0
    return np.column_stack([share.max(1) >= 0.50, share.max(1) >= 0.87]).astype(np.float32)


def store(split, mode, uid):
    return TMP / "features" / split / mode / (uid + ".npz")


def scene_case(job):
    split, row, base_sha, extra_sha, labels = job
    cv2.setNumThreads(1)
    uid = row["id"]
    g = row["g"]
    root = WORK / split
    old = candidates.load(split, uid, {"features": {uid: base_sha}})
    extra = earlier.cache(split, uid)
    assert digest(extra) == extra_sha
    with np.load(extra, allow_pickle=False) as f:
        ctx = f["context"]
    h, c = parent.registered()
    with np.load(paths.WEIGHTS) as f:
        ps = paths.rank(old["x"], dict(f))
    score = parent.combine(parent.components(old["x"], ctx, ps, h), c["blend"]) if len(ps) else ps
    base = old["baseline"]
    orig = (old["paths"] * 2, old["anchors"], score)
    bound = read(root / "graphs" / (uid + ".json"))
    outline = shell(bound)
    poly = eave(bound)
    image, views = photographs(ARCHIVE / "confirmation" if split == "replay84" else root, row)
    modes = SCENARIOS if split not in REPLAY else ("original",)
    if split in FIT and seed(uid) % 3 != 0:
        modes = ("original",)
    scored = root / "scores" / (uid + ".json")
    graph = None

    def predict(pic, other):
        nonlocal graph
        if graph is None:
            raw = (
                read(scored)
                if scored.is_file()
                else seams.score(
                    *seams.features(image, poly, 2 * g, bound["graph"], views=views, factor=2)
                )
            )
            graph = runs.resolve(bound["graph"], poly, 2 * g, raw, seams.registered()[1]["policy"])
            np.testing.assert_allclose(
                np.asarray(drawn(graph)).reshape(-1, 2, 2), base, atol=1.0e-5
            )
        with bounded_solver():
            opts, p, _, _ = rank_path_options(
                pic, poly, 2 * g, graph, other, 2, (0, 0), ranked=True
            )
        return (
            np.asarray([z["points"] for z in opts]).reshape(-1, 2, 2) * 2,
            np.asarray([z["anchor"] for z in opts], int),
            p,
        )

    outputs = {}
    remaining = None
    if labels is not None:
        truth = (np.asarray(labels) * g).tolist()
        found = {i for i, _ in line_match_pairs(truth, (base * 2 * g).tolist())}
        remaining = [q for i, q in enumerate(truth) if i not in found]
    for mode in modes:
        current = image
        alpha = None
        if mode == "cast":
            current, alpha = cast(image, outline, g, uid)
        before = orig if mode == "original" else predict(current, views)
        swap, change = model.alternate_light(current, views, outline, g)
        if swap:
            chosen, others = views[0], [current]
            active = predict(chosen, others)
        else:
            chosen, others = current, views
            active = before
        proposed, anchors, scores = active
        pq, group, x, dark = model.observation(
            chosen, outline, g, proposed, views=others, existing=base * 2
        )
        # Keep original and chosen capture geometry so exact incumbent and
        # capture-only comparisons are available after locking the release.
        bq, ba, bs = before

        def on_cast(lines, alpha=alpha):
            if alpha is None or not len(lines):
                return np.zeros(len(lines))
            v = lines[:, 1] - lines[:, 0]
            n = v[:, ::-1] * [-1, 1] / np.linalg.norm(v, axis=1)[:, None].clip(0.001)
            probes = lines[:, :1] + np.linspace(0.10, 0.90, 13)[None, :, None] * v[:, None]
            sides = (
                probes[:, :, None]
                + n[:, None, None] * np.array([-0.42, 0.42])[None, None, :, None] / g
            )
            return np.mean(np.abs(np.diff(parent.samples(alpha, sides), axis=2)[:, :, 0]) > 0.55, 1)

        shadow0 = model.low_light(image, outline, g)
        payload = dict(
            x=x,
            group=group,
            dark=dark,
            pq=pq / 2,
            anchors=anchors,
            scores=scores,
            bp=bq / 2,
            ba=ba,
            bs=bs,
            base=base,
            boundary=on_cast(pq),
            bboundary=on_cast(bq),
            swap=swap,
            paired=bool(views),
            lowLight=shadow0,
            realShare=[change["primaryShade"], change["alternateShade"]],
            g=g,
        )
        if remaining is not None:
            payload["y"] = truth_quality(pq * g, remaining)
        file = store(split, mode, uid)
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, **payload)
        outputs[mode] = digest(file)
    return uid, outputs


def features(split):
    old = candidates.OUT / (split + "-inputs.json")
    ext = earlier.OUT / (split + "-features.json")
    b = read(old)["features"]
    e = read(ext)["features"]
    truth = refs(split) if split in FIT else {}
    rows = inputs(split)
    engine = digest(Path(model.__file__))
    jobs = [
        (split, r, b[r["id"]], e[r["id"]], truth[r["id"]]["valleys"] if truth else None)
        for r in rows
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(scene_case, jobs, chunksize=2))
    assert engine == digest(Path(model.__file__))
    write(
        OUT / (split + "-inputs.json"),
        dict(engine=engine, baselines=[digest(old), digest(ext)], files=files),
    )


def cached(split, mode, uid, seal):
    f = store(split, mode, uid)
    assert digest(f) == seal["files"][uid][mode] and seal["engine"] == digest(Path(model.__file__))
    with np.load(f, allow_pickle=False) as a:
        return dict(a)


def train():
    packs = {n: ([], [], []) for n in ("valley", "extent")}
    training = set()
    naug = 0
    for split in FIT:
        seal = read(OUT / (split + "-inputs.json"))
        for uid, modes in seal["files"].items():
            if earlier.interior_validation(uid):
                continue
            training.add(uid)
            rng = np.random.default_rng(seed(uid))
            for mode in modes:
                d = cached(split, mode, uid, seal)
                x = d["x"]
                y = d["y"]
                naug += mode == "cast"
                if not len(x):
                    continue
                pos = np.flatnonzero(y[:, 0])
                neg = np.flatnonzero(y[:, 0] == 0)
                ids = np.r_[
                    pos, rng.choice(neg, min(len(neg), max(38, 4 * len(pos))), replace=False)
                ]
                for j, k in enumerate(packs):
                    X, Y, W = packs[k]
                    X.append(x[ids])
                    Y.append(y[ids, j])
                    W.append(np.full(len(ids), 1 / np.sqrt(len(ids))))
    raw = {}
    counts = {}
    for k, (x, y, w) in packs.items():
        h, counts[k] = earlier.fit_head(x, y, w, depth=4)
        raw.update({k + "_" + j: v for j, v in h.items()})
    np.savez_compressed(model.WEIGHTS, **raw)
    write(
        OUT / "training.json",
        dict(
            weights=digest(model.WEIGHTS),
            fittedRoofs=sorted(training),
            augmentedRoofs=naug,
            heads=counts,
        ),
    )


def get_heads():
    assert read(OUT / "training.json")["weights"] == digest(model.WEIGHTS)
    with np.load(model.WEIGHTS) as w:
        return {
            k: {n.removeprefix(k + "_"): w[n] for n in w.files if n.startswith(k + "_")}
            for k in ("valley", "extent")
        }


def scored(split):
    seal = read(OUT / (split + "-inputs.json"))
    heads = get_heads()
    data = {}
    for uid, modes in seal["files"].items():
        if split in FIT and not earlier.interior_validation(uid):
            continue
        for mode in modes:
            d = cached(split, mode, uid, seal)
            prob = model.evidence(d.pop("x"), heads)
            d.pop("y", None)
            data.setdefault(mode, {})[uid] = {
                **{k: v.tolist() for k, v in d.items()},
                "prob": prob.tolist(),
            }
    file = TMP / (split + "-prob.json")
    write(file, data)
    write(
        OUT / (split + "-probs.json"),
        dict(
            inputs=digest(OUT / (split + "-inputs.json")),
            weights=digest(model.WEIGHTS),
            prob=digest(file),
        ),
    )


def predictions(split):
    seal = read(OUT / (split + "-probs.json"))
    file = TMP / (split + "-prob.json")
    assert (
        seal["prob"] == digest(file)
        and seal["weights"] == digest(model.WEIGHTS)
        and seal["inputs"] == digest(OUT / (split + "-inputs.json"))
    )
    return read(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("features", "train", "score"))
    parser.add_argument("split", nargs="?")
    args = parser.parse_args()
    if args.action == "features":
        features(args.split)
    elif args.action == "train":
        train()
    else:
        scored(args.split)
