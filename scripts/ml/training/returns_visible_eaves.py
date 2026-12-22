"""Keep corresponding side-step drafts separate from the scored saved-frame prediction."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import roof_eave_returns as returns
from . import freeze_visible_eaves as run
from . import judge_visible_eaves as judge
from .collect_eave_shadow_join import digest, read, save
from .reserve_visible_eaves import OUT, WORK

PRED = WORK / "offsets.json"
LOCK = OUT / "offsets-lock.json"
REPORT = OUT / "offsets.json"


def inputs():
    return {
        str(p): digest(p)
        for p in (Path(__file__), Path(returns.__file__), run.LOCK, judge.REPORT, PRED)
    }


def main():
    if run.signature() != read(run.LOCK)["files"] or REPORT.exists():
        raise ValueError("Check prior")
    raw = read(run.PRED)
    cv2.setNumThreads(1)
    pixel = run.pixels.load()
    out = {}
    local = list(run.parent.local_inputs())
    for key in ("local", "replay"):
        rows = []
        for i, row in enumerate(raw[key]):
            u = row["full"]
            p = run.poly(u["wide"])
            q, detail = p, []
            if row["review"]["view"] == "fitted extension":
                if key == "local":
                    r = local[i]
                    rgb = r["rgb"]
                    others = list(run.neighbours(r, local))
                else:
                    path = Path(row["photo"]["path"])
                    if digest(path) != row["photo"]["sha256"]:
                        raise ValueError("Photo drift")
                    with Image.open(path) as f:
                        rgb = np.asarray(f.convert("RGB"))
                    others = []
                q, detail = returns.paired(p, rgb, row["g"], pixel, others)
            rows.append(
                dict(
                    code=row["code"],
                    g=row["g"],
                    kind=key,
                    steps=detail,
                    shapes=dict(before=u["before"], first=u["wide"], steps=run.dump(q)),
                )
            )
        out[key] = rows
    save(PRED, out)
    save(LOCK, inputs())
    if read(LOCK) != inputs():
        raise ValueError("Unsigned")
    data = read(judge.DETAIL)
    result = {}
    for k, tag in [("photo", "local"), ("noisy", "replay")]:
        sources = {r["code"]: r for r in read(PRED)[tag]}
        batch = []
        for t in data[k]:
            r = sources[t["code"]]
            b = judge.base.score(r, run.poly(t["truth"]), t["number"])
            if b["values"]["first"] != t["values"]["wide"]:
                raise ValueError("Different input")
            batch.append(dict(b, steps=r["steps"]))
        result[k] = dict(
            metrics=judge.base.metrics(batch), changes=[r for r in batch if r["steps"]]
        )
        print(
            k,
            [
                (
                    r["number"] or r["code"],
                    [
                        (j, round(z["iou"], 4), z["falseAdd"], round(z["maxM"], 3))
                        for j, z in r["values"].items()
                    ],
                )
                for r in result[k]["changes"]
            ][:8],
        )
    save(REPORT, dict(results=result, lock=digest(LOCK)))


if __name__ == "__main__":
    main()
