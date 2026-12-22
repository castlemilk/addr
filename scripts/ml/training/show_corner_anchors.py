"""Local review page in the original chip coordinates. Never move the human reference."""

import json
import os
from pathlib import Path

from PIL import Image

from . import evaluate_cycle_corner_anchors as cycle
from . import isolate_corner_anchors as isolate
from . import judge_corner_anchors as judge
from . import nodes_corner_anchors as nodes
from . import run_corner_anchors as run
from .run_corner_anchors import OUT, WORK, digest, read


def rows():
    if read(run.LOCK)["output"] != digest(run.PRED) or read(isolate.LOCK)[
        str(isolate.OUTPUT)
    ] != digest(isolate.OUTPUT):
        raise ValueError("Unlocked drafts")
    pool = {x["code"]: x for x in read(run.PRED) if x["kind"] == "local"}
    archive = read(judge.DETAIL)
    choices = {x["code"]: x for x in read(isolate.OUTPUT)}
    target = {x["code"]: x for x in read(isolate.REPORT)["audit"]}
    lost = {x["code"]: x["lost"] for x in read(nodes.REPORT)}
    panel = read(WORK / "ids.json")
    blind = {panel[int(k["code"])]: k for k in read(WORK / "blind.json")}
    if read(cycle.LOCK)[str(cycle.OUTPUT)] != digest(cycle.OUTPUT):
        raise ValueError("Unsealed cycle")
    changed = {s["code"]: s for s in read(cycle.REPORT)["changed"]}
    joint = {s["code"]: s for s in read(cycle.OUTPUT) if s["kind"] == "local"}
    records = []
    for group in ("edited", "accepted"):
        for r in archive[group]:
            k = r["code"]
            n = r["number"]
            z = pool.pop(k)
            path = Path(z["photo"]["path"])
            if digest(path) != z["photo"]["sha256"]:
                raise ValueError(path)
            with Image.open(path) as image:
                w, h = image.size
            keys = ["before", "after", "free", "anchored", "colour", "fused"]
            shapes = {key: z["shapes"][key] for key in keys}
            values = {key: r["values"][key] for key in keys}
            shapes["edit"] = r["truth"]
            if k in target:
                values["tips"] = target[k]["values"]
                shapes["tips"] = choices[k]["shape"]
            for key in ("automatic", "open", "review"):
                shapes[key] = joint[k]["shapes"][key]
                values[key] = changed[k]["values"][key] if k in changed else values["before"]
            row = dict(
                id=str(n) if n is not None else k,
                group=group,
                path=os.path.relpath(path, OUT),
                w=w,
                h=h,
                shapes=shapes,
                values=values,
                marks=lost.get(k, []),
                read=blind.get(n),
                route=z["audit"]["status"],
            )
            records.append(row)
    if pool:
        raise ValueError("Incomplete data")
    lead = "250 224 248 89 212 76 145 175 199 231 236 241 227 238 218 249 79 74 75".split()
    return sorted(
        records,
        key=lambda r: (
            lead.index(r["id"]) if r["id"] in lead else 99,
            r["group"] != "edited",
            -r["values"]["before"]["maxM"],
        ),
    )


def main():
    payload = json.dumps(rows(), separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    page = Path(__file__).with_suffix(".html").read_text().replace("__PAYLOAD__", payload)
    (OUT / "index.html").write_text(page)


if __name__ == "__main__":
    main()
