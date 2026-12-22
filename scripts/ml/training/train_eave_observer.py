"""Train on new, isolated eaves. Record optimiser, validation errors and layer behaviour."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely import Polygon, box
from shapely.geometry import shape

from . import mooroolbark_vicmap_corpus as vic
from . import side_roof_decoder as side
from .capture_eave_observer import OUT, WEIGHT, WORK, digest, read, verify

MARKS = OUT / "annotations.json"
FIT = OUT / "fit.json"
CAT = WORK / "catalog.json"
ARMS = ("rgb", "features")


def sources():
    runs = read(CAT)
    local = read(side.fit.SPLIT)["rows"]
    if set(runs) & set(local):
        raise ValueError("Source conflict")
    seen = {}
    for k, r in (runs | local).items():
        role = r["role"]
        ids = [r["sha"]]
        if k in runs:
            if ("train" if int(k[7:10]) <= 19 else "check") != role:
                raise ValueError(k)
            t = r["transform"]
            ids += [r["source"], (t[0], t[3])]
            if digest(r["file"]) != r["source"]:
                raise ValueError(k)
        else:
            ids += [h for x, y, h in r["tiles"]] + [tuple(z[:2]) for z in r["tiles"]]
        for item in ids:
            if seen.setdefault(item, role) != role:
                raise ValueError("Shared image across splits")
    blocked = set()
    for z in read(side.fit.WORK / "catalog.json"):
        x, y = z["origin"]
        blocked.update(vic.tile_keys([x, y, x + z["w"], y + z["h"]]))
        if seen.get(z["sha"]) == "train":
            raise ValueError("Local replay photo in training")
    for k, r in local.items():
        if r["role"] == "train" and blocked.intersection(vic.tile_keys(r["bounds"])):
            raise ValueError(("Replay tile", k))
    return runs | local


def latent(photo, sha, stats):
    path = WORK / "features" / (sha + ".npz")
    if not path.exists():
        return side.fit.inputs(photo, sha, stats)[1]
    with np.load(path) as f:
        if str(f["encoder"]) != WEIGHT or str(f["source"]) != sha:
            raise ValueError("Wrong maps")
        return side.fit.m.project(f, stats)


def extra(stats, src):
    rng = np.random.default_rng(3717)
    seen = {}
    bank = []
    names = []
    reasons = {}
    for _, r, _ in side.fit.training("train"):
        seen.setdefault(r["source"], []).append(shape(r["full"]))
    for r in read(MARKS)["rows"]:
        s = src[r["source"]]
        key = r["id"]
        if (
            s["role"] != "train"
            or r["role"] != "train"
            or r["confidence"] not in ("high", "medium")
            or any(r[k] != s[k] for k in ["sha", "photo", "g"])
            or digest(r["photo"]) != r["sha"]
        ):
            raise ValueError(key)
        p = Polygon(r["points"])
        before = seen.setdefault(r["source"], [])
        if any(p.intersection(q).area > 0.04 * min(p.area, q.area) for q in before):
            raise ValueError("Another label at " + key)
        before.append(p)
        with Image.open(r["photo"]) as im:
            rgb = np.asarray(im.convert("RGB"))
            if not (
                p.is_valid
                and p.exterior.is_ccw
                and box(0, 0, im.width - 1, im.height - 1).covers(p)
            ):
                raise ValueError(key)
        feature = latent(rgb, r["sha"], stats)
        span = side.edges.spans(p)[3] * s["g"]
        use = np.ones(len(span), bool)
        use[r["excludeEdges"]] = False
        reasons[key] = dict(uncertain=int((~use).sum()), short=int((use & (span < 1)).sum()))
        use &= span >= 1
        if not use.any():
            raise ValueError(key)
        names.extend([key + "/" + str(i) for i in np.where(use)[0]])
        for j in range(5):
            jitter = rng.normal(0, [0.42, 0.26], size=(len(span), 2)) if j else None
            bank.append(side.ribbons(rgb, feature, p, s["g"], jitter)[use])
    if len(set(names)) != len(names):
        raise ValueError("Duplicate")
    return torch.tensor(np.concatenate(bank)), names, reasons


def net(arm):
    model = side.EaveNet(arm == "features")
    model.load_state_dict(torch.load(WORK / (arm + ".pt"), map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def validate(model, val):
    dn = torch.randint(-12, 13, (len(val),), generator=torch.Generator().manual_seed(side.SEED))
    x = val.gather(2, (dn[:, None] + torch.arange(12, 79))[:, None].expand(-1, val.shape[1], -1))
    z = model(x)
    target = -dn + z.shape[-1] // 2
    soft = torch.softmax(-0.5 * ((torch.arange(z.shape[1])[None] - target[:, None]) / 1.4) ** 2, 1)
    loss = -(soft * z.log_softmax(1)).sum(1)
    err = (z.argmax(1) - target).float() / 10
    return dict(
        loss=loss.mean().item(),
        mae=err.abs().mean().item(),
        p90=torch.quantile(err.abs(), 0.9).item(),
        failures=int((err.abs() > 0.35).sum()),
        signedM=err.tolist(),
        perEdge=loss.tolist(),
    )


def train_model(arm, data, val):
    torch.manual_seed(side.SEED)
    rng = torch.Generator().manual_seed(side.SEED)
    model = side.EaveNet(arm == "features")
    previous = side.load(arm)
    old = validate(previous, val)
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, 32, eta_min=0.0002)
    logs = []
    best = float("inf")
    for epoch in range(32):
        model.train()
        losses = []
        norms = []
        for idx in torch.randperm(len(data), generator=rng).split(80):
            optimiser.zero_grad(set_to_none=True)
            loss, _ = side.step(model, data, idx, rng, True)
            loss.backward()
            norms.append(
                [float(t.grad.norm()) for k, t in model.named_parameters() if k.endswith(".weight")]
            )
            losses.append(loss.item())
            optimiser.step()
        result = validate(model.eval(), val)
        logs.append(
            dict(
                epoch=epoch + 1,
                rate=schedule.get_last_lr()[0],
                trainLoss=float(np.mean(losses)),
                gradNorm=np.mean(norms, axis=0).tolist(),
                **result,
            )
        )
        schedule.step()
        if result["loss"] < best:
            best = result["loss"]
            chosen = epoch + 1
            state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    file = WORK / (arm + ".pt")
    if not file.exists():
        with file.open("xb") as f:
            torch.save(state, f)
    reloaded = net(arm)
    if any(not torch.equal(v, reloaded.state_dict()[k]) for k, v in state.items()):
        raise ValueError("Training drift")
    layers = {
        k: dict(
            change=float((t - previous.state_dict()[k]).norm()),
            parent=float(previous.state_dict()[k].norm()),
            current=float(t.norm()),
        )
        for k, t in state.items()
        if k.endswith(".weight")
    }
    print(
        arm, "selected", chosen, old["mae"], logs[chosen - 1]["mae"], logs[chosen - 1]["failures"]
    )
    return dict(old=old, layers=layers, selected=chosen, epochs=logs, model=digest(file))


def seal(file, data):
    import json

    data = json.loads(json.dumps(data, allow_nan=False))
    if not file.exists():
        side.save(file, data)
    if read(file) != data:
        raise ValueError("Drift " + str(file))


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    verify()
    side.fit.splits()
    src = sources()
    stats = side.fit.load_stats()
    added, names, excluded = extra(stats, src)
    train, val = [side.build(k, stats) for k in ("train", "calibration")]
    valid = [
        k + "/" + str(i)
        for k, r, s in side.fit.training("calibration")
        for i, length in enumerate(side.edges.spans(shape(r["full"]))[3])
        if length * s["g"] >= 1
    ]
    if len(val) != len(valid) or len(train) != 329 * 5 or len(added) != 5 * len(names):
        raise ValueError("Denominator")
    print(len(train) // 5, len(names), len(valid))
    inputs = [
        Path(__file__),
        Path(side.__file__),
        MARKS,
        CAT,
        side.fit.SPLIT,
        side.fit.MARKS,
        side.fit.STATS,
        *[
            WORK / "features" / (r["sha"] + ".npz")
            for r in read(CAT).values()
            if r["role"] == "train"
        ],
    ]
    data = torch.cat((train, added))
    result = {arm: train_model(arm, data, val) for arm in ARMS}
    seal(
        FIT,
        dict(
            arms=result,
            trainEdges=len(train) // 5,
            added=names,
            excluded=excluded,
            validation=valid,
            seed=side.SEED,
            files={str(k): digest(k) for k in inputs},
        ),
    )


if __name__ == "__main__":
    main()
