"""Learn the change in typed, length-supported agreement for each complete conflict repair."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import vicmap_valley_conflicts as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as trees
from . import vicmap_valley_alternates as alternates
from . import vicmap_valley_conflict_data as data
from .fit_mooroolbark_vicmap import seed
from .vicmap_valley_conflict_data import OUT

KINDS = model.KINDS


class Targets:
    def __init__(self, marks, g, complete):
        self.g = g
        self.complete = complete
        self.segments = {
            k: np.asarray(
                [m["points"] for m in marks if m["kind"] == k and len(m["points"]) == 2], float
            ).reshape(-1, 2, 2)
            * g
            for k in (*KINDS, "none")
        }
        self.cache = {}

    @staticmethod
    def distance(points, a, b):
        v = b - a
        t = np.sum((points - a) * v, axis=-1) / np.maximum(np.sum(v * v, axis=-1), 1.0e-8)
        return np.linalg.norm(points - a - np.clip(t, 0, 1)[..., None] * v, axis=-1)

    def near(self, path, kind):
        segments = self.segments[kind]
        if not len(segments):
            return segments
        middle = segments.mean(1)
        length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        return segments[
            np.linalg.norm(middle - path.mean(0), axis=1)
            < (np.linalg.norm(path[1] - path[0]) + length) * 0.55 + 1.5
        ]

    def best(self, p, marks):
        if not len(marks):
            return 0.0, 0.0
        v = marks[:, 1] - marks[:, 0]
        angle = np.abs(v @ model.unit(p)) / np.maximum(np.linalg.norm(v, axis=1), 1.0e-8)
        marks = marks[angle > 0.92]
        if not len(marks):
            return 0.0, 0.0
        t = np.linspace(0.0, 1.0, 17)[None, :, None]
        ref = marks[:, :1] + (marks[:, 1:] - marks[:, :1]) * t
        candidate = p[None, :1] + (p[None, 1:] - p[None, :1]) * t
        d_ref = self.distance(ref, p[:1], p[1:])
        d_cand = self.distance(candidate, marks[:, :1], marks[:, 1:])
        recall = np.exp(-0.5 * (d_ref / 0.40) ** 2).mean(1)
        precision = np.exp(-0.5 * (d_cand / 0.40) ** 2).mean(1)
        hit = bool(line_match_pairs(marks.tolist(), [p.tolist()]))
        pair = 2 * recall * precision / np.maximum(precision + recall, 1.0e-8)
        return float(hit), float((0.80 * pair + 0.20 * recall).max())

    def score(self, p, kind):
        key = (kind, tuple(p.ravel()))
        if key in self.cache:
            return self.cache[key]
        metres = p * self.g
        hit, soft = self.best(metres, self.near(metres, kind))
        anti, nonfold = self.best(metres, self.near(metres, "none"))
        # A partial native annotation can confirm an error only with explicit evidence.
        value = 1.20 * hit + soft - 0.55 * anti - 0.35 * nonfold
        if self.complete and not hit:
            value -= 0.30
        self.cache[key] = value
        return value


def jitter(p, g, rng, side, tip):
    v = model.unit(p)
    normal = v[::-1] * [-1, 1]
    return p + normal * rng.uniform(-side, side) / g + v * rng.uniform(-tip, tip, (2, 1)) / g


def nearby_folds(t, marks, g):
    out = []
    for m in marks:
        if m["kind"] not in ("ridge", "hip"):
            continue
        p = np.asarray(m["points"])
        if len(p) != 2 or model.length(p, g) < 1.3 or abs(model.unit(t) @ model.unit(p)) > 0.78:
            continue
        for tip in (0, 1):
            v = model.unit(p)
            s = (t[tip] - p[0]) @ v
            closest = p[0] + np.clip(s, 0, np.linalg.norm(p[1] - p[0])) * v
            if np.linalg.norm(t[tip] - closest) * g <= 0.55:
                out.append((np.linalg.norm(t[tip] - closest), tip, m["kind"], p))
    return sorted(out, key=lambda a: a[0])


def observations(marks, frame, rng, training):
    """Produce realistic duplicate offsets and overruns around separate, known roof folds."""
    g = frame.g
    marks = [
        m
        for m in marks
        if m["kind"] in KINDS
        and len(m["points"]) == 2
        and model.length(np.asarray(m["points"]), g) >= 1.7
    ]
    real = [m for m in marks if m["kind"] == "valley"]
    decoy = [m for m in marks if m["kind"] != "valley"]
    rng.shuffle(real)
    rng.shuffle(decoy)
    for m in real[:11] + decoy[:3]:
        t = np.asarray(m["points"], float)
        if model.length(t, g) < 2.4:
            continue
        near = nearby_folds(t, marks, g)
        tag = (
            "marked valley junction"
            if m["kind"] == "valley" and near
            else "marked valley"
            if m["kind"] == "valley"
            else "other roof fold"
        )
        for k in range(6 if training and m["kind"] == "valley" else 3):
            if near:
                _, end, kind, peer = near[k % min(3, len(near))]
                p = t[[end, 1 - end]]
                z = p[0]
                v = model.unit(peer)
                zone = (peer - z) @ v * g
                # Use the observed neighboring axis. Slight overtracing is necessary to make the old graph cross.
                lo = min(zone.min(), -rng.uniform(0.54, 1.6))
                hi = max(zone.max(), rng.uniform(0.54, 1.6))
                cross = z + np.array([lo, hi])[:, None] * v / g
            else:
                end = int(rng.integers(2))
                p = t[[end, 1 - end]]
                u = model.unit(p)
                z = p[0] + u * rng.uniform(0, 0.95) / g
                angle = rng.uniform(0.72, 2.27)
                v = u * np.cos(angle) + u[::-1] * [-1, 1] * np.sin(angle)
                cross = (
                    z + np.array([-rng.uniform(0.7, 2.5), rng.uniform(1.5, 3.3)])[:, None] * v / g
                )
                kind = "ridge" if rng.random() < 0.8 else "hip"
            if k % 3 == 0:
                # The new optical proposal may be the poorer of the two observations.
                duplicate = jitter(p, g, rng, 0.12, 0.16)
                candidate = jitter(p, g, rng, 0.70, 0.60)
            else:
                duplicate = jitter(p, g, rng, 0.72, 0.75)
                duplicate[1] -= model.unit(p) * rng.uniform(0.0, 1.2) / g
                candidate = jitter(p, g, rng, 0.18, 0.35)
            candidate[0] -= model.unit(p) * rng.uniform(0.50, 1.58) / g
            cross = jitter(cross, g, rng, 0.17, 0.11)

            def line(k, z):
                return dict(kind=k, points=z.tolist())

            base = [line("valley", duplicate), line(kind, cross)]
            proposals = [dict(line("valley", candidate), level="span", score=0.65)]
            es = model.conflicts(base, proposals, g)
            if es:
                yield base, es, tag


def examples(job, training):
    k, r = job
    if training and k not in ("fit", "earlier", "added-fit", "ch-fit"):
        raise ValueError("Confirmation or calibration in fit")
    if not training and k not in ("tune", "ch-train", "ch-extra", "ch-gate-dev", "ch-compound-dev"):
        raise ValueError("Confirmation labels in development")
    cv2.setNumThreads(1)
    marks = field.labels(k, r)
    im, roof, g = field.photo_roof(k, r)
    f = model.Evidence(im, roof, g)
    answers = Targets(marks, g, k.startswith("ch-"))
    obs = data.input_for(k, r)
    base = obs["previous"]
    events = model.conflicts(base, obs["proposals"] + alternates.candidates(k, r, obs), g)
    cases = [(base, events, "observed model conflicts")] if events else []
    rng = np.random.default_rng(seed("compound-valley-observations/" + r["id"]))
    cases.extend(observations(marks, f, rng, training))
    out = []
    for base, es, tag in cases:
        pair, x = model.alternatives(f, base, es)
        for e in es:
            ids = [i for i, (event, _) in enumerate(pair) if event is e]
            if not ids:
                continue
            kind = base[e.cross]["kind"]
            prev_v = answers.score(model.path(base[e.duplicate]), "valley")
            prev_r = answers.score(model.path(base[e.cross]), kind)
            if not k.startswith("ch-") and not any(
                len(answers.near(model.path(e.proposal) * g, j)) for j in ("valley", kind, "none")
            ):
                continue
            ys = []
            for i in ids:
                a = pair[i][1]
                delta_val = answers.score(a.valley, "valley") - prev_v
                delta_other = answers.score(a.cross, kind) - prev_r
                # Protect a supported ridge or hip when deciding which fold should terminate.
                ys.append(delta_val + 1.20 * delta_other - 0.03 * (a.action != "valley ends"))
            out.append(
                (
                    x[ids],
                    np.array(ys),
                    tag,
                    [pair[i][1].action for i in ids],
                    e.proposal.get("score", 0.0),
                    e.proposal.get("level"),
                )
            )
    return r["id"], out


def packet(job):
    return examples(job, True)


def fit():
    parts = []
    weights = []
    counts = Counter()
    used = []
    roofs = data.enrollment()["fit"]
    for_model = Counter()
    with ProcessPoolExecutor(6) as pool:
        for (k, _), (uid, cases) in zip(roofs, pool.map(packet, roofs, chunksize=2), strict=True):
            if not cases:
                continue
            used.append(uid)
            for x, y, tag, _, _, _ in cases:
                parts.append((x, y))
                w = (
                    8.0
                    if tag == "observed model conflicts"
                    else 1.3
                    if tag == "marked valley junction"
                    else 1.0
                )
                weights.append(
                    np.full(len(y), w * (2.7 if not k.startswith("ch-") else 1.0) / len(y))
                )
                counts[tag] += 1
                for_model["better"] += int((y > 0.1).sum())
                for_model["worse"] += int((y < -0.1).sum())
    x, y = (np.concatenate(v) for v in zip(*parts, strict=True))
    w = np.concatenate(weights)
    learner = HistGradientBoostingRegressor(
        max_iter=145,
        learning_rate=0.065,
        max_depth=4,
        max_leaf_nodes=14,
        min_samples_leaf=22,
        l2_regularization=2.4,
        early_stopping=False,
        random_state=3715,
    )
    with threadpool_limits(limits=3):
        learner.fit(x, y, sample_weight=w)
    packed = trees.export(learner)
    np.testing.assert_allclose(
        trees.endpoint_score(packed, x[::37]), learner.predict(x[::37]), rtol=0, atol=1.0e-8
    )
    dest = OUT / "conflict-weights.npz"
    np.savez_compressed(dest, **packed)
    corpus.save(
        OUT / "training.json",
        dict(
            parent=data.PARENT.name,
            counts=counts,
            alternatives=len(y),
            features=x.shape[1],
            outcomes=for_model,
            fitRoofs=sorted(used),
            nativeRoofs=sum(not k.startswith("ch-") and r["id"] in used for k, r in roofs),
            enrollment=old.sha(OUT / "enrollment.json"),
            model=old.sha(Path(model.__file__)),
            trainer=old.sha(Path(__file__)),
            weights=old.sha(dest),
            opticalAlternates=old.sha(Path(alternates.__file__)),
            armWeights=old.sha(model.old_head.OUT / "termination-weights.npz"),
        ),
    )
    print("Learned joint valley decision", len(used), len(y), dict(counts), flush=True)


@lru_cache(maxsize=1)
def weights():
    card = json.loads((OUT / "training.json").read_bytes())
    fn = OUT / "conflict-weights.npz"
    if (
        card["model"] != old.sha(Path(model.__file__))
        or card["trainer"] != old.sha(Path(__file__))
        or card["weights"] != old.sha(fn)
        or card["enrollment"] != old.sha(OUT / "enrollment.json")
        or card["armWeights"] != old.sha(model.old_head.OUT / "termination-weights.npz")
    ):
        raise ValueError("Changed conflict model, supervision or split")
    with np.load(fn, allow_pickle=False) as arr:
        return dict(arr)


if __name__ == "__main__":
    fit()
