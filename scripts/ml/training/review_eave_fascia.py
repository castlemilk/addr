"""Post-score photo readings and separate proposals. No training targets or Fieldwork writes."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon

from . import gate_eave_fascia as run
from . import register_eave_fascia as photos
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_eave_fascia import OUT, WORK

SKILL = Path(".opencode/skills/addr-roof-model-loop/scripts/review_frames.py")
PLAN = OUT / "review.json"
# Manually identified features in two photos. Each row is original x,y,
# native Vicmap x,y. The disputed step is excluded from estimation.
LANDMARKS = {
    312: dict(
        fit=[
            [141.7, 144.4, 226.9, 195.7],
            [143.7, 170.4, 227.9, 219.1],
            [155, 182.4, 238.6, 230.2],
            [91.2, 106, 180.5, 161],
        ],
        test=[[157.6, 229.3, 241.5, 269.3], [195, 166, 274.5, 213.3]],
        features="Three roof fittings and the hip by the field",
    ),
    310: dict(
        fit=[[237, 237, 144.6, 196], [357.6, 161.8, 214.5, 152.8], [357, 254, 214.3, 208.2]],
        test=[[464, 334, 275.9, 248.5], [357, 396, 214.5, 287.5]],
        features="Two upper corners and the central vent",
    ),
    224: dict(
        fit=[[196, 236, 175.5, 216], [243.5, 254.5, 218, 238.7], [205, 178.6, 181.1, 162.3]],
        test=[[270.7, 317, 239.5, 286.5], [167, 235, 150.1, 213.6]],
        features="Two roof fittings and the top hip",
    ),
}
# Nonblind readings. 224 uses original review pixels. 221 uses the wider
# Vicmap chip, and has no closed rear edge because of tree cover.
ADJACENT = [
    [204.6, 178.4],
    [245.8, 204.9],
    [241.9, 212.2],
    [299.7, 250.5],
    [292.5, 266.9],
    [298.1, 272.1],
    [270.3, 317.5],
    [191.3, 268.3],
    [198.5, 256.2],
    [167.1, 235.6],
]
PALE = [[134, 136], [105, 180], [118, 189], [105, 212], [160, 245], [201, 179]]


def project(points, v):
    return np.c_[points, np.ones(len(points))] @ np.array(v["transform"]).T


def align(a, v, g):
    def residual(rows):
        x = np.array(rows)
        return x[:, 2:] - project(x[:, :2], v)

    vectors = residual(a["fit"])
    off = np.median(vectors, axis=0)
    held = residual(a["test"])

    def distance(x):
        return np.round(np.linalg.norm(x, axis=1) * g, 3).tolist()

    return dict(
        **a,
        px=off.round(3).tolist(),
        length=round(float(np.linalg.norm(off)) * g, 3),
        fitErrors=distance(vectors - off),
        before=distance(held),
        after=distance(held - off),
    )


def independent():
    packet = read(WORK / "packet.json")
    data = read(WORK / "anonymous.json")
    lookup = {r["code"]: r for r in data}
    if len(data) != len(lookup) or set(lookup) != {r["code"] for r in packet}:
        raise ValueError("Partial read")
    out = {}
    for a in packet:
        r = lookup[a["code"]]
        for p in [Path(a["file"]), WORK / "photo-only" / (a["code"] + ".png")]:
            with Image.open(p) as img:
                if (
                    list(img.size) != a["size"]
                    or hashlib.sha256(img.convert("RGB").tobytes()).hexdigest() != r["sha"]
                    or r["sha"] != a["rgb"]
                ):
                    raise ValueError("Reader photo changed")
        if digest(Path(a["file"])) != a["digest"]:
            raise ValueError("Source changed")
        out[a["uid"]] = r
    return out


def review():
    if read(run.LOCK) != run.signature():
        raise ValueError("Changed predictions")
    save(OUT / "reader.json", independent())
    v = read(photos.REG)
    names = {r["code"]: r["number"] for r in read(archive.PRIOR / "extent.json")["audit"]}
    local = read(run.PRED)["local"]
    rows = read(run.replay.run.LOCAL)
    outlines = [
        dict(z, sha=r["input"]["sha"], g=r["input"]["g"])
        for r, z in zip(rows, local, strict=True)
    ]
    if not (OUT / "outlines.json").exists():
        (OUT / "outlines.json").write_text(
            json.dumps(outlines, separators=(",", ":"), allow_nan=False)
        )
    if read(OUT / "outlines.json") != outlines:
        raise ValueError("Stale outline")
    flags = json.loads(
        subprocess.check_output(
            [sys.executable, "-B", str(SKILL), str(OUT / "outlines.json"), str(photos.REG)]
        )
    )
    if not (OUT / "flags.json").exists():
        (OUT / "flags.json").write_text(json.dumps(flags, separators=(",", ":"), allow_nan=False))
    if read(OUT / "flags.json") != flags:
        raise ValueError("Stale flag")
    choices = {}
    for z, row in zip(outlines, rows, strict=True):
        r = row["input"]
        k = z["code"]
        n = names[k]
        if n not in (*LANDMARKS, 221):
            continue
        if v[k]["sha"] != z["sha"] or k != r["code"]:
            raise ValueError("Changed photo")
        item = dict(
            code=k,
            photo=z["sha"],
            original=v[k]["source"],
            allowed="review only",
            split="replay",
            blind=False,
        )
        if n in LANDMARKS:
            item["preview"] = align(LANDMARKS[n], v[k], z["g"])
        if n in (310, 312):
            if z["action"] != "review" or z["ring"] != r["before"]:
                raise ValueError("Not held")
            item.update(
                decision="retain step draft",
                ring=r["draft"],
                confidence="medium" if n == 310 else "low",
            )
        elif n == 224:
            item.update(
                decision="inspect separate trace",
                ring=project(ADJACENT, v[k]).round(4).tolist(),
                sourcePoints=ADJACENT,
                confidence="low",
            )
        else:
            item.update(decision="open trace only", visible=PALE, confidence="low")
        choices[str(n)] = item
    save(
        PLAN,
        dict(
            source=digest(run.LOCK),
            flags=digest(OUT / "flags.json"),
            reviewer="primary agent",
            cases=choices,
        ),
    )
    print("flags", flags["counts"])
    for k, r in choices.items():
        if "preview" in r:
            print(k, r["preview"]["px"], r["preview"]["before"], r["preview"]["after"])
    grade = run.replay.earlier.metric
    summary = run.replay.earlier.summary
    cases = []
    adjacent = {}
    for z, row, (_, truth, meta) in zip(
        outlines, rows, archive.prior.score.local_targets(), strict=True
    ):
        k = z["code"]
        if k != meta["code"]:
            raise ValueError("Different target")
        n = names[k]
        base = Polygon(z["ring"], row["input"]["holes"])
        change = choices.get(str(n), {})
        trial = Polygon(change["ring"]) if change.get("ring") else base
        if not trial.is_valid or trial.is_empty:
            raise ValueError(k)
        auto = grade.local(dict(row["input"], after=z["ring"]), truth)["values"]["after"]
        step = auto
        if n in (310, 312):
            step = grade.local(row["input"], truth)["values"]["after"]
        if n == 224:
            g = z["g"]
            adjacent = dict(
                number=n,
                auto=auto,
                trace=grade.grade(base, trial, truth, g),
                missing=round(truth.difference(trial).area * g * g, 3),
            )
            print("224", auto["iou"], adjacent["trace"])
        cases.append(dict(code=k, group=meta["group"], values=dict(auto=auto, steps=step)))
    save(
        OUT / "review-scores.json",
        dict(
            lock=digest(PLAN),
            adjacent=adjacent,
            summary={
                t: summary([r for r in cases if r["group"] == t]) for t in ["edited", "accepted"]
            },
        ),
    )


if __name__ == "__main__":
    review()
