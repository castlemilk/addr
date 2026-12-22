"""Freeze the split by building, image and map sheet before learning."""

import hashlib
import json
from pathlib import Path

from . import audit_eave_fascia as prior
from .collect_eave_shadow_join import archive, digest, old, read, save

OUT = Path("docs/roof-model-loops/whole-eaves")
WORK = Path(".run/roof-model-loop/whole-eaves")
SEED = 161271
SPLIT = OUT / "split.json"
PARENT = "f33193544081a4ee39c69ec6f66e8ca438eb58d95a2bf9434940800a841555b1"


def reserve():
    if digest(prior.DECISION) != PARENT or prior.verify() != read(prior.DECISION):
        raise ValueError("Wrong parent")
    if old.reserve() != read(old.SPLIT):
        raise ValueError("Split drift")
    groups = read(archive.HOLD)["groups"]
    manifest = read(archive.GROUPS["holdout"].MANIFEST)["cases"]
    used = [set() for _ in range(3)]
    out = {}
    for group, L, count in [
        ("train", groups["train"], None),
        ("calibration", groups["calibration"], None),
        ("evaluation", manifest, 960),
        ("local", groups["local"], None),
    ]:
        ordered = sorted(
            range(len(L)), key=lambda i: hashlib.sha256(str((L[i][0], SEED)).encode()).hexdigest()
        )
        if count:
            ordered = ordered[:count]
        chosen = [L[i] for i in ordered]
        for j in range(3):
            raw = {r[j] for r in chosen if r[j]}
            if raw & used[j]:
                raise ValueError("overlap")
            used[j].update(raw)
        out[group] = dict(
            n=len(chosen),
            tiles=len({r[1] for r in chosen if r[1]}),
            indices=ordered,
            sha=hashlib.sha256(json.dumps(chosen).encode()).hexdigest(),
        )
    return dict(
        groups=out,
        files={
            str(p): digest(p)
            for p in [
                prior.DECISION,
                prior.gate.PRED,
                archive.HOLD,
                archive.GROUPS["holdout"].MANIFEST,
                old.SPLIT,
                Path(__file__),
                WORK / "packet.json",
            ]
        },
    )


def verify():
    x = read(SPLIT)
    for f, h in x["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    return x["groups"]


if __name__ == "__main__":
    save(SPLIT, reserve())
    print([(k, v["n"], v["tiles"]) for k, v in verify().items()])
