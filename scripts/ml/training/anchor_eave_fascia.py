"""Learn relative eave profiles in a frame estimated without the proposed edge."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit
from shapely import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_photo_alignment as alignment
from ..roof_eave_layers import ccw, mag, sample, unit
from . import train_eave_fascia as train
from .collect_eave_shadow_join import archive, digest, old, read, save
from .reserve_eave_fascia import OUT, WORK, check
from .train_eave_layers import truth
from .train_interior_valleys import export

MODEL = OUT / "other-eaves.npz"
SPEC = OUT / "other-eaves.json"
SEED = 161695


def frame(rgb, ring, line, g):
    # Both alternatives use identical positions for all the other sides.
    # Remove the whole disputed run and trim the stub of each return.
    i = mag(ring - line[0]).argmin()
    j = mag(ring - line[1]).argmin()
    if (i - j) % len(ring) == 1:
        i, j = j, i
    if (j - i) % len(ring) != 1:
        return
    xy = np.roll(ring, -j, axis=0)
    d = xy[1:] - xy[:-1]
    n = unit(d)[:, ::-1] * [1, -1]
    length = mag(d) * g
    # Use the same distances from the distant fixed ends of the returns.
    for idx in [0, -1]:
        if length[idx] > 2.5:
            length[idx] = 1.8
            if idx == 0:
                xy[0] = xy[1] - unit(d[0]) * 1.8 / g
            else:
                xy[-1] = xy[-2] + unit(d[-1]) * 1.8 / g
        else:
            length[idx] = 0.0
    used = length >= 1.35
    if used.sum() < 3 or not (np.abs(n[used] @ n[used].T) < 0.35).any():
        return
    raw = alignment.scan(rgb, g, xy, n, length, np.zeros(2))
    off, margin, spread = alignment.search(raw, n, length)
    samples = alignment.scan(rgb, g, xy, n, length, off)
    good = used & (samples[:, :, 28:33].mean(1).max(1) > 0.28)
    if good.sum() < 2 or not (np.abs(n[good] @ n[good].T) < 0.35).any():
        return
    centers = (xy[:-1] + xy[1:]) / 2 + off / g
    a = (
        centers[good, None]
        + unit(d[good])[:, None, :] * np.linspace(-0.48, 0.48, 7)[None, :, None] / g
    )
    rgbref = profiles(rgb, a, n[good], g)
    return off, np.median(rgbref.mean(1), 0), [round(float(margin), 4), round(float(spread), 4)]


def profiles(rgb, xy, n, g):
    pix = sample(
        rgb,
        xy[:, :, None, :]
        + n[:, None, None, :] * np.arange(-9, 10)[None, None, :, None] * 0.108 / g,
    )
    brightness = pix.mean(-1)
    hue = np.log(0.05 + pix)
    hue -= hue.mean(-1, keepdims=True)
    return np.concatenate(
        [
            brightness,
            mag(pix[:, :, 2:] - pix[:, :, :-2]),
            mag(hue[:, :, 2:] - hue[:, :, :-2]),
            brightness[:, :, 2:] - brightness[:, :, :-2],
        ],
        -1,
    )


def compare(rgb, g, a, b, n, offset, ref):
    lines = np.array([a, b]) + offset / g
    outward = np.tile(n, (2, 1))
    p, clip = train.model.patches(rgb, lines, outward, g)
    if clip.any():
        return
    end = train.model.ends(p)
    # Compare the line and its continuation beyond each endpoint. Compare
    # both the central strip and each endpoint against intact roof edges.
    u = unit(lines[:, 1] - lines[:, 0])
    inside = (
        lines[:, :1]
        + (lines[:, 1:] - lines[:, :1]) * np.linspace(0.055, 0.945, 19)[None, :, None]
    )
    rim = profiles(rgb, inside, outward, g)
    data = []
    for k in (rim[:, :6], rim[:, 6:13], rim[:, 13:]):
        avg = k.mean(1)
        data.extend([avg, np.abs(avg - ref), k.std(1)])
    for i, sign in enumerate([1, -1]):
        arm = (
            lines[:, i, None]
            - sign * u[:, None, :] * np.linspace(0.16, 0.94, 8)[None, :, None] / g
        )
        beyond = profiles(rgb, arm, outward, g)
        data.extend([beyond.mean(1), end[:, i]])
    both = np.column_stack(data)
    return both[1] - both[0]


def build(job):
    idx, r = job
    x = r["input"]
    g = x["metresPerPixel"]
    _, p = truth(r)
    if p.is_empty or not p.is_valid or p.geom_type != "Polygon":
        return []
    runs = list(train.steps(p, g))
    if not runs:
        return []
    rng = np.random.default_rng(SEED + idx)
    ring = ccw(p.simplify(0.04 / g))
    # Independent jitter of the entire frame, shared by the intact and
    # damaged trials, prevents reliance on a perfectly registered input.
    shift = rng.uniform(-0.8, 0.8, 2) / g
    rgb = np.asarray(archive.bank.image(x))
    out = []
    for i in rng.permutation(len(runs))[:4]:
        line, v = runs[i]
        ref = frame(rgb, ring + shift, line + shift, g)
        if ref is None:
            continue
        offset, other, quality = ref
        delta = rng.uniform(0.24, 0.52) * v / g
        yes = compare(rgb, g, line + shift + delta, line + shift, v, offset, other)
        no = compare(rgb, g, line + shift, line + shift - delta, v, offset, other)
        if yes is not None and no is not None:
            out.extend([np.r_[idx, 1, yes], np.r_[idx, 0, no]])
    return out


def source():
    return train.sources() | {
        str(p): digest(p)
        for p in [
            Path(__file__),
            Path(alignment.__file__),
            Path(alignment.samples.__code__.co_filename),
            train.SPEC,
        ]
    }


def table(part):
    if part not in ("train", "calibration"):
        raise ValueError(part)
    path = WORK / ("anchor-" + part + ".npy")
    stamp = path.with_suffix(".json")
    if not path.exists():
        with ProcessPoolExecutor(4, initializer=old.infer.fit.data.fit.init) as pool:
            rows = pool.map(build, enumerate(archive.data(part)), chunksize=16)
            a = np.vstack([row for group in rows for row in group]).astype("f4")
        np.save(path, a)
        save(stamp, dict(source=source(), file=digest(path)))
    if read(stamp) != dict(source=source(), file=digest(path)):
        raise ValueError("Stale examples")
    a = np.load(path)
    return a[:, 2:], a[:, 1].astype(int), len(np.unique(a[:, 0]))


def fit():
    check()
    x, y, n = table("train")
    print(x.shape, n)
    a, b, m = table("calibration")
    print(a.shape, m)
    est = HistGradientBoostingClassifier(
        random_state=SEED,
        max_iter=145,
        max_leaf_nodes=12,
        min_samples_leaf=30,
        learning_rate=0.064,
        l2_regularization=4,
        early_stopping=False,
    ).fit(x, y)
    w = export(est)
    if not MODEL.exists():
        np.savez_compressed(MODEL, **w)
    head = dict(np.load(MODEL))
    for k in w:
        np.testing.assert_array_equal(w[k], head[k])
    scores = expit(train.model.logits(a, head))
    np.testing.assert_allclose(scores, est.predict_proba(a)[:, 1], atol=1e-8)
    grid = [dict(t=j / 100, **train.grade(scores >= j / 100, b)) for j in range(50, 101)]
    selected = next(r for r in grid if r["wrong"] <= r["limit"])
    save(
        SPEC,
        dict(
            seed=SEED,
            sha=digest(MODEL),
            source=source(),
            train=n,
            pairs=int(y.sum()),
            validation=m,
            chosen=selected,
            grid=grid,
        ),
    )
    print(selected)


def load():
    info = read(SPEC)
    if info["source"] != source() or digest(MODEL) != info["sha"]:
        raise ValueError("Invalid anchor weights")
    return dict(np.load(MODEL)), info["chosen"]["t"]


def predict(x, rgb, weights):
    r = x["input"]
    if not r.get("evidence", {}).get("correct"):
        return dict(action="unchanged")
    if rgb is None or r["g"] <= 0 or not np.isfinite(r["g"]):
        return dict(action="hold")
    pair = train.model.oriented(r)
    if pair is None:
        return dict(action="hold")
    u, v, n = pair
    g = r["g"]
    u -= np.array(r["evidence"]["offset"]) / g
    v -= np.array(r["evidence"]["offset"]) / g
    ref = frame(rgb, ccw(Polygon(r["before"])), u, g)
    if ref is None:
        return dict(action="hold")
    off, other, quality = ref
    f = compare(rgb, g, u, v, n, off, other)
    if f is None:
        return dict(action="hold")
    w, t = weights
    score = float(expit(train.model.logits(f[None], w))[0])
    return dict(
        action="draw" if score >= t else "hold",
        score=score,
        offset=off.round(3).tolist(),
        quality=quality,
        line=(v + off / g).tolist(),
    )


if __name__ == "__main__":
    fit()
