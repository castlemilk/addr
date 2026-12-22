"""Read-only replay of all 250 footprints from the sealed native-image evidence."""

import hashlib
import json

from PIL import Image

from . import isolate_corner_anchors as isolate
from . import judge_corner_anchors as judge
from . import nodes_corner_anchors as nodes
from . import run_corner_anchors as run
from . import tips_corner_anchors as tips
from .run_corner_anchors import OUT, WORK, digest, read


def check(f, value):
    if read(f) != json.loads(json.dumps(value)):
        raise ValueError(f)


def verify():
    run.fit.verify()
    check(run.PRED, run.predict())
    scores, summary = judge.evaluate()
    check(judge.REPORT, summary)
    check(judge.DETAIL, scores)
    for m in (nodes, tips, isolate):
        for f, h in read(m.LOCK).items():
            if digest(f) != h:
                raise ValueError(f)
        check(m.OUTPUT, m.predict())
        check(m.REPORT, m.evaluate())
    blind = read(WORK / "blind.json")
    ids = read(WORK / "ids.json")
    codes = {r["number"]: r["code"] for r in scores["edited"] + scores["accepted"]}
    keys = {r["code"]: r["photo"]["sha256"] for r in read(run.PRED) if r["kind"] == "local"}
    if not (len(ids) == len(blind) == len({r["code"] for r in blind}) == 12):
        raise ValueError("Panel size")
    for r in blind:
        path = WORK / "panel" / (r["code"] + ".png")
        if keys[codes[ids[int(r["code"])]]] != digest(path):
            raise ValueError(path)
        with Image.open(path) as im:
            if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() != r["sha"]:
                raise ValueError(r["code"])
    return dict(
        verified=True,
        panel=len(ids),
        predictions=len(read(run.PRED)),
        sealed=digest(run.PRED),
        rows={k: len(v) for k, v in scores.items()},
        evaluations=[digest(m.REPORT) for m in [judge, nodes, tips, isolate]],
    )


if __name__ == "__main__":
    status = verify()
    dest = OUT / "replay.json"
    if not dest.exists():
        run.save(dest, status)
    check(dest, status)
    print(status)
