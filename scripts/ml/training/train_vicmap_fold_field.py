"""Fit the dense native fold field on a geographically isolated set of roofs."""

import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely.geometry import Polygon
from torch import optim

from .. import vicmap_fold_field as field
from . import evaluate_vicmap_long_folds as ev
from . import mooroolbark_vicmap_corpus as corpus
from . import mooroolbark_vicmap_trial as trial
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prev
from .fieldwork_native_fold_check import OUT
from .fit_mooroolbark_vicmap import seed


def prepared():
    prior = prev.enrollment()
    enrolled = json.loads((OUT / "native-enrollment.json").read_bytes())
    rr = {r["id"]: r for r in corpus.records(old.parent("corpus.jsonl"))}
    for role in ("fit", "check"):
        extra = [(role, rr[t["id"]]) for t in enrolled if t["role"] == role]
        for _, r in extra:
            item = next(t for t in enrolled if t["id"] == r["id"])
            if (
                r["split"] != ("train" if role == "fit" else "validation")
                or r["chipSha256"] != item["chipSha256"]
            ):
                raise ValueError("Wrong native learning split")
        prior["added-" + role] = [("added-" + role, r) for _, r in extra]
    local = sum([q for q in prior.values()], [])
    survey = prev.swiss_roster()
    roles = {"field": [], "rank": [], "tune": [], "check": []}
    fit = [(k, r) for k, r in local if k in ("fit", "earlier", "added-fit")]
    # Connected overlap components stay together between the pixel learner and line ranker.
    components = []
    for k, r in fit:
        adjacent = [z for z in components if any(ev.overlaps(r, a) for _, a in z)]
        components = [z for z in components if z not in adjacent]
        components.append([(k, r), *[item for z in adjacent for item in z]])
    chosen = sorted(components, key=lambda z: seed("native-vector/" + min(r["id"] for _, r in z)))
    for i, z in enumerate(chosen):
        roles["rank" if i % 3 == 0 else "field"].extend(z)
    # The earlier Swiss tuning rows share cells with confirmation. Use distinct survey cells.
    roles["tune"] = [(k, r) for k, r in local if k == "tune"]
    roles["check"] = [(k, r) for k, r in local if k in ("human", "check", "added-check")] + [
        (k, {a: b for a, b in r.items() if a != "internalLines"})
        for k, r in survey
        if k == "ch-check"
    ]
    for k, r in survey:
        if k in ("ch-train", "ch-extra"):
            fold = seed("separate-pixel/" + r["spatialGroup"]) % 7
            target = "tune" if fold == 0 else ("rank" if fold in (1, 2) else "field")
            roles[target].append((k, r))
    for i, key in enumerate(roles):
        for other in list(roles)[i + 1 :]:
            a, b = roles[key], roles[other]
            if {r["id"] for _, r in a} & {r["id"] for _, r in b} or {
                r["spatialGroup"] for k, r in a if k.startswith("ch-")
            } & {r["spatialGroup"] for k, r in b if k.startswith("ch-")}:
                raise ValueError("A roof or survey region crosses splits")
            if any(
                ev.overlaps(s, t)
                for k, s in a
                if not k.startswith("ch-")
                for other_kind, t in b
                if not other_kind.startswith("ch-")
            ):
                raise ValueError("Local tile or frame crosses learner, ranker, tuning or test")
    return roles


@lru_cache(maxsize=2)
def additions(role):
    return {
        r["id"]: r["lines"] for r in json.loads((OUT / ("native-" + role + ".json")).read_bytes())
    }


def photo_roof(k, r):
    if k.startswith("ch-"):
        return (
            trial.survey_image(r),
            Polygon(r["eave"]["ring"], r["eave"]["holes"]),
            r["metresPerPixel"],
        )
    return trial.image(r), Polygon(r["rings"][0], r["rings"][1:]), r["g"]


def labels(k, r):
    if k in ("human", "check", "added-check", "ch-check"):
        raise ValueError("No held-out geometry in a learning job")
    if k == "added-fit":
        return [v for v in additions("fit")[r["id"]] if v.get("use", True) and v["inside"] >= 0.72]
    if k.startswith("ch-"):
        return [v for v in r["internalLines"] if v["kind"] in field.KINDS]
    return prev.local_marks(k, r)


def device():
    return os.environ.get("ADDR_FOLD_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")


def fit():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(81437)
    rng = np.random.default_rng(81437)
    roles = prepared()
    train = []
    local = []
    swiss = []
    for k, r in roles["field"]:
        im, poly, g = photo_roof(k, r)
        if not poly.is_valid or poly.area * g * g < 12:
            continue
        f = field.view(im, poly, g)
        marks = labels(k, r)
        train.append((f["x"], field.targets(f, marks, k.startswith("ch-"))))
        (swiss if k.startswith("ch-") else local).append(len(train) - 1)
    d = device()
    net = field.FoldField().to(d)
    opt = optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.008)
    steps = 460
    last = []
    for step in range(steps):
        ids = np.r_[rng.choice(local, 4), rng.choice(swiss, 4)]
        xx, yy = zip(*(field.augment(*train[int(i)], rng) for i in ids), strict=True)
        x = torch.as_tensor(np.stack(xx), device=d)
        y = torch.as_tensor(np.stack(yy), device=d)
        opt.zero_grad(set_to_none=True)
        err = field.loss(net(x), y)
        err.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
        opt.step()
        last.append(float(err.detach().cpu()))
        if step == 300:
            opt.param_groups[0]["lr"] = 0.00065
        if step == 399:
            opt.param_groups[0]["lr"] = 0.00024
        if (step + 1) % 80 == 0:
            print(step + 1, round(float(np.mean(last[-40:])), 4), flush=True)
    with (OUT / "fold-field.npz").open("wb") as fp:
        np.savez_compressed(
            fp, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        )
    per = {k: sorted(r["id"] for _, r in vs) for k, vs in roles.items()}
    corpus.save(
        OUT / "field-training.json",
        dict(
            steps=steps,
            device=d,
            seed=81437,
            source=old.sha(Path(field.__file__)),
            trainer=old.sha(Path(__file__)),
            weights=old.sha(OUT / "fold-field.npz"),
            fitLocal=len(local),
            fitSurvey=len(swiss),
            last40Loss=round(float(np.mean(last[-40:])), 6),
            roofs=per,
        ),
    )
    print("Fitted", len(local), len(swiss), flush=True)


def network():
    info = json.loads((OUT / "field-training.json").read_bytes())
    if info["source"] != old.sha(Path(field.__file__)) or info["weights"] != old.sha(
        OUT / "fold-field.npz"
    ):
        raise ValueError("Changed dense model or source")
    net = field.FoldField()
    with np.load(OUT / "fold-field.npz", allow_pickle=False) as a:
        net.load_state_dict({k: torch.from_numpy(a[k]) for k in a.files})
    return net.to(device()).eval()


if __name__ == "__main__":
    fit()
