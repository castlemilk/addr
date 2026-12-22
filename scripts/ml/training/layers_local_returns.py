"""Record aligned mask boundaries for the matched primary-surface check."""

import cv2

from . import inputs_local_returns as inp
from . import transfer_local_returns as test
from .reserve_local_returns import WORK, read, save


def paths(field, mat):
    d = cv2.invertAffineTransform(mat)
    curves = cv2.findContours(
        (field > 0.5).astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    return [(c.reshape(-1, 2) @ d[:, :2].T + d[:, 2]).round(2).tolist() for c in curves]


def main():
    inp.init()
    info = read(test.REPORT)["groups"]["intact"]
    batch = [
        (r["code"], inp.load_case(r)[2])
        for r in inp.observations()["check"]
        if r["kind"] == "intact"
    ]
    # Match the preceding comparison batch order, including all three locator versions.
    full = [inp.load_case(r)[2] for r in inp.observations()["check"]]
    old = inp.fit.m.fields(inp.trainer.parent.load(), [(x["image"], x["prior"]) for x in full])
    prior = {
        r["code"]: a
        for r, a in zip(inp.observations()["check"], old, strict=True)
        if r["kind"] == "intact"
    }
    outlines = {}
    for k, d in batch:
        out = {}
        for i, v in enumerate(("full", "primary")):
            out[v] = [paths(f[:, :, i], d["matrix"]) for f in (prior[k], d["field"])]
        outlines[k] = dict(values=info[k], paths=out)
    save(WORK / "layers.json", outlines)


if __name__ == "__main__":
    main()
