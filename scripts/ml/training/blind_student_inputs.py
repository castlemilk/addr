"""Build the untouched aerial benchmark with the original ranker, no survey answers."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely import from_wkb, from_wkt

from .collect_contact_rows import before, collect_row
from .section_colour_samples import chips
from .student_roof_data import CHIPS, DEST, WORK, G, digest, prev, read, write

ROOT = WORK / "sealed"


def inputs(dest=DEST):
    plan = read(dest / "reserve.json")
    if plan["prior"] != digest(prev.WORK / "plan.json") or plan["sources"] != digest(
        dest / "sources.json"
    ):
        raise ValueError("Different allocation")
    for t, sums, *_ in plan["tiles"]:
        images = ROOT / (t + "-inputs.json")
        x = ROOT / (t + ".npy")
        if digest(images) != sums[1] or digest(x) != sums[0]:
            raise ValueError("Changed sample")
        entries = read(images)
        near = {
            u: [from_wkb(b) for name, b in other if name != u]
            for u, other in entries["neighbours"].items()
        }
        yield t, entries["items"], near, np.load(x)


def run(dest=DEST, work=WORK, group="new"):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = before.load()
    out = []
    vectors = []
    for t, samples, near, x in inputs(dest):
        parts = []
        for r in samples:
            if r["q"]:
                rgb = cv2.imread(str(CHIPS / (r["uid"] + ".png")))[:, :, ::-1].copy()
                if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
                    raise ValueError("Wrong frame")
                parts.append(chips(rgb, r["q"], G))
        patch = np.vstack(parts)
        response = before.choices.responses(x, model[0])
        a = before.select.votes(
            response,
            np.concatenate(
                [
                    before.pixels.predict(model[1], p)
                    for p in np.array_split(patch, 1 + len(patch) // 512)
                ]
            ),
        )
        i = 0
        for key, r in enumerate(samples):
            s = slice(i, i + len(r["q"]))
            other = near[r["uid"]]
            args = from_wkt(r["p"]), r["edges"], r["q"]
            _, baseline = before.evaluate(*args, a[s], x[s], G, model, neighbours=other)
            rec, v = collect_row(
                group, r["uid"], t, key, *args, x[s], a[s], patch[s], G, other, baseline
            )
            if v is not None:
                rec["position"] = len(vectors)
                vectors.append(v)
            out.append(rec)
            i = s.stop
        if i != len(a):
            raise ValueError("Different candidate count")
        print(t, len(out))
    file = work / (group + ".npy")
    np.save(file, np.vstack(vectors))
    write(
        work / (group + ".json"),
        dict(
            rows=out,
            photo=digest(file),
            plan=digest(dest / "reserve.json"),
            code=digest(Path(__file__)),
            base=digest(prev.OUT / "scale.json"),
        ),
    )


if __name__ == "__main__":
    run()
