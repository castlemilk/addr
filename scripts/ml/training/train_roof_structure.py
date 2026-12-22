"""Fit local valley placement and summit recognition on geography separate from all benchmarks."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_structure_evidence as ev
from ..scene_training import atomic_json
from ..valley_branches import probabilities
from . import automatic_roof_cases as data
from . import train_seam_valleys as prior
from .prepare_roof_crests import bern_sets, registered_roofs, surveyed_crests
from .train_valley_branches import export

panel, cases = data.panel, prior.cases
FOLDER = panel.WORK / (
    "samples-" + cases.digest(ev.__file__)[:12] + "-" + cases.digest(data.model.REGISTRATION)[:10]
)
WEIGHTS = {k: panel.WORK / (k + "-fit.npz") for k in ("valley", "apex", "placement")}
FIT = panel.OUT / "training.json"


def labelled_sources(job):
    if job[1].endswith("bern"):
        folder, spec = bern_sets()[job[0]]
        for uid, im, roof, g, shift, tri in registered_roofs(folder, job[0], spec):
            yield str(uid), im, roof, g, (shift, tri)
    else:
        for uid, im, roof, g, _, _ in cases.fit.old.cases(job):
            yield uid, im, roof, g, None


def swiss_apexes(extra, g):
    if extra is None:
        return None
    shift, tri = extra
    pts = np.array(surveyed_crests(tri)["apex"]).reshape(-1, 2)
    pts[:, 1] = 1000 - pts[:, 1]
    return pts / g - 0.5 + shift


def quality(points, refs, g):
    """Smooth localization targets distinguish two proposals passing the same binary gate."""
    if not len(refs):
        return np.zeros(len(points), np.float32)
    p, q = points * g, np.asarray(refs) * g
    u, _, length = ev.vectors(p)
    v, n, span = ev.vectors(q)
    dot = u @ v.T
    err = p[:, None] - q[None, :, :1]
    cross = np.abs((err * n[None, :, None]).sum(-1)).mean(2)
    proj = (err * v[None, :, None]).sum(-1)
    low, high = proj.min(2), proj.max(2)
    err_end = (abs(low) + abs(high - span)) * 0.5
    oa = (np.minimum(high, span) - np.maximum(low, 0)) / np.maximum(length[:, None], span)
    value = np.exp(
        -0.5
        * (
            (cross / 0.38) ** 2
            + (np.arccos(np.clip(abs(dot), 0, 1)) / 0.17) ** 2
            + (err_end / (0.50 + 0.095 * span)) ** 2
        )
    ) * np.clip(oa, 0, 1)
    return value.max(1)


def sample_path(split, job):
    return FOLDER / split / ("-".join(job) + ".npz")


def write_samples(arg):
    split, job = arg
    path = sample_path(split, job)
    if path.exists():
        return
    cv2.setNumThreads(1)
    records = {r["uid"]: (r, bundle) for r, bundle, _ in prior.records(split, job)}
    rules, w, wp = data.model.parent.registered()
    xs, ys, qs, ap, ap_lab = [], [], [], [], []
    meta = []
    for uid, im, roof, g, extra in labelled_sources(job):
        if uid not in records:
            continue
        rec, bundle = records.pop(uid)
        rank = data.model.parent.Ranked(bundle, data.model.parent.score_bundle(bundle, w), g, wp)
        layers = {
            t: data.model.checked(rank.choose(rec["base"][t], rules[t]), g) for t in cases.TIERS
        }
        ref = rec["refs"]
        photo = ev.Photo(im, roof, g)
        groups = ev.valley_groups(photo, layers)
        points = []
        for group in groups:
            q = quality(group.points, ref, g)
            y = prior.matching(group.points, ref, g)
            xs.append(group.features)
            ys.append(y)
            qs.append(q)
            points.append(
                dict(
                    id=group.parent["id"],
                    parent=group.parent,
                    n=len(y),
                    pts=group.points.round(4).tolist(),
                    kinds=group.kinds,
                )
            )
        a = ev.apex_group(photo, layers)
        apex = swiss_apexes(extra, g)
        ap.append(a.features)
        ap_lab.append(
            np.full(len(a.points), -1)
            if apex is None
            else (ev.closest(a.points, apex, g) <= 0.50).astype(int)
        )
        meta.append(
            dict(
                id=uid,
                region=rec["region"],
                g=g,
                groups=points,
                refs=ref,
                apex=None if apex is None else apex.tolist(),
                points=a.points.tolist(),
                layers=layers,
            )
        )
    if records:
        raise ValueError("Training thumbnails missing")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.npz")

    def cat(rows, width=None):
        return np.concatenate(rows) if rows else np.empty((0, width) if width else (0,))

    np.savez_compressed(
        tmp,
        x=cat(xs, len(ev.VALLEY_FEATURES)),
        y=cat(ys).astype(np.int8),
        q=cat(qs),
        ax=cat(ap, len(ev.APEX_FEATURES)),
        ay=cat(ap_lab).astype(np.int8),
        meta=np.frombuffer(json.dumps(meta, separators=(",", ":")).encode(), np.uint8),
    )
    os.replace(tmp, path)
    print(split, job, len(meta), sum(map(len, xs)), flush=True)


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(31051)
    all_x = {k: [] for k in WEIGHTS}
    all_y = {k: [] for k in WEIGHTS}
    all_w = {k: [] for k in WEIGHTS}
    roster = {s: [] for s in ("train", "validation")}
    for s in roster:
        for job in sorted(cases.fit.old.jobs(s)):
            with np.load(sample_path(s, job), allow_pickle=False) as f:
                meta = json.loads(f["meta"].tobytes())
                roster[s].extend([[r["region"], r["id"]] for r in meta])
                if s != "train":
                    continue
                x, y, q = f["x"], f["y"], f["q"]
                nz = not job[1].endswith("bern")
                pos = 0
                for r in meta:
                    for group in r["groups"]:
                        size = group["n"]
                        ix = np.arange(pos, pos + size)
                        pos += size
                        # Elsewhere on a partially surveyed NZ roof the reference is unknown.
                        if nz and not y[ix].any():
                            continue
                        keep = rng.random(size) < min(1, 44 / size)
                        keep[0] = True
                        ix = ix[keep]
                        if (
                            q[ix].max() > 0.30
                            and group["parent"]["source"] != "candidateValleyBridge"
                        ):
                            px = ev.relative_features(x[ix], x[ix[0]])
                            # Only choose between placements when the survey resolves which is closer.
                            gain = q[ix] - q[ix[0]] + 0.30 * (y[ix].astype(float) - y[ix[0]])
                            decisive = abs(gain) > 0.055
                            if decisive.any():
                                all_x["placement"].append(px[decisive])
                                all_y["placement"].append(gain[decisive] > 0)
                                all_w["placement"].append(
                                    np.minimum(1.4, 0.3 + abs(gain[decisive]))
                                )
                        all_x["valley"].append(x[ix])
                        # Bern surfaces and measured NZ folds supervise both qualification
                        # and relative alignment. The paired soft labels reward exact placement.
                        soft = 0.48 * y[ix] + 0.52 * q[ix]
                        all_y["valley"].append(soft)
                        all_w["valley"].append(np.full(len(ix), 1 / np.sqrt(max(size / 50, 1))))
                ax, ay = f["ax"], f["ay"]
                use = ay >= 0
                if use.any():
                    all_x["apex"].append(ax[use])
                    all_y["apex"].append(ay[use])
                    all_w["apex"].append(np.ones(use.sum()))
    if set(map(tuple, roster["train"])) & set(map(tuple, roster["validation"])):
        raise ValueError("Training split overlaps validation")
    past = data.baseline.drawings()
    forbidden = {(k[1], k[2]) for k in past}
    forbidden |= {("Christchurch", uid) for uid in panel.roster()[1]}
    forbidden |= {
        ("Bern", uid)
        for ids in data.baseline.read(panel.SWISS_IDS)["tiles"].values()
        for uid in ids
    }
    if forbidden & set(map(tuple, roster["train"] + roster["validation"])):
        raise ValueError("Training roof in evaluation")
    stats = {}
    for kind in all_x:
        x, y, w = map(np.concatenate, (all_x[kind], all_y[kind], all_w[kind]))
        model = HistGradientBoostingClassifier(
            max_iter=110,
            max_leaf_nodes=20,
            max_depth=6,
            min_samples_leaf=26,
            learning_rate=0.075,
            l2_regularization=3.5,
            early_stopping=False,
            random_state=3105,
        )
        if kind == "valley":
            xx = np.tile(x, (2, 1))
            yy = np.repeat((1, 0), len(x))
            ww = np.r_[y * w, (1 - y) * w]
            model.fit(xx[ww > 0], yy[ww > 0], sample_weight=ww[ww > 0])
        else:
            model.fit(x, y, sample_weight=w)
        weights = export(model)
        names = {
            "valley": ev.VALLEY_FEATURES,
            "placement": ev.RELATIVE_FEATURES,
            "apex": ev.APEX_FEATURES,
        }[kind]
        np.savez_compressed(WEIGHTS[kind], features=names, **weights)
        if not np.allclose(
            probabilities(x[:1000], weights), model.predict_proba(x[:1000])[:, 1], atol=1e-7
        ):
            raise ValueError("Exported model differs")
        stats[kind] = dict(samples=len(x), weights=cases.digest(WEIGHTS[kind]))
    atomic_json(
        FIT,
        dict(
            roster=roster,
            counts=stats,
            extractor=cases.digest(ev.__file__),
            fitCode=cases.digest(__file__),
            parent=cases.digest(data.model.REGISTRATION),
        ),
    )
    print("Fit", stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "fit"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "fit":
        fit()
    else:
        with ProcessPoolExecutor(args.workers) as ex:
            list(
                ex.map(
                    write_samples,
                    [
                        (s, j)
                        for s in ("validation", "train")
                        for j in sorted(cases.fit.old.jobs(s))
                    ],
                )
            )
