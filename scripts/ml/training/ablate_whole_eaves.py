"""Diagnostic replay only. How many apparent wins came from the straight edges alone?"""

from pathlib import Path

import numpy as np
from PIL import Image

from . import judge_whole_eaves as judge
from . import rays_whole_eaves as rays
from . import stress_whole_eaves as guard
from .collect_eave_shadow_join import digest, read, save
from .reserve_whole_eaves import OUT, WORK


def main():
    if guard.lock() != read(guard.LOCK):
        raise ValueError("Wrong source")
    known = read(WORK / "rays-scores.json")["crop"]
    raw = read(rays.DATA)["survey"][::2]
    report = read(guard.DATA)
    paired = {v["code"] for v in report["noisy"]}
    rows = []
    for r, y, result in zip(raw, known, report["clean"], strict=True):
        if r["code"] != y["code"] or r["code"] != result["code"]:
            raise ValueError("Wrong pair")
        g = r["g"]
        p = guard.poly(r["shapes"]["before"])
        f = guard.poly(r["frame"])
        with Image.open(r["photo"]["path"]) as im:
            w, h = im.size
        # Constant support disables endpoint detection for parallel walls.
        corner, _ = rays.model.complete(
            p, f, np.zeros((h, w, 3), "u1"), g, np.ones((h, w, 2), "f4")
        )
        only = guard.context.protect(p, corner).wider
        shapes = dict(result["shapes"], geometry=guard.dump(only))
        rows.append(judge.score(dict(r, shapes=shapes), guard.poly(y["truth"])))
    groups = dict(
        all=judge.metrics(rows), cleanPair=judge.metrics([v for v in rows if v["code"] in paired])
    )
    save(
        OUT / "ablation.json",
        dict(code=digest(Path(__file__)), parent=digest(guard.LOCK), metrics=groups),
    )
    print(groups["all"]["geometry"])
    print(groups["cleanPair"]["protected"])


if __name__ == "__main__":
    main()
