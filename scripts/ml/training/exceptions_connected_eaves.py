"""Locate every false new corner on a clipped outline for photo-based error review."""

import json

from PIL import Image

from . import final_connected_eaves as result
from .reserve_connected_eaves import WORK, read


def examples():
    out = []
    trials = read(result.run.PRED)["extra"]
    jobs = (
        item for group in ("unseen", "confirmation") for item in result.run.stress.cases(group)
    )
    for rec, (x, y) in zip(trials, jobs, strict=True):
        if rec["code"] != x["code"] or rec["kind"] != x["kind"]:
            raise ValueError("Mismatch")
        if rec["shapes"]["before"] == rec["shapes"]["after"]:
            continue
        v = result.score.grade.score(rec, y)["values"]
        if (
            v["after"]["falseAdd"]
            or v["after"]["falseCut"]
            or v["after"]["iou"] < v["before"]["iou"]
        ):
            with Image.open(x["photo"]["path"]) as im:
                dims = im.size
            out.append(
                dict(
                    photo=x["photo"],
                    dims=dims,
                    code=x["code"],
                    truth=result.run.source.dump(y),
                    values=v,
                    **rec["shapes"],
                )
            )
    return out


if __name__ == "__main__":
    findings = examples()
    (WORK / "exceptions.json").write_text(json.dumps(findings))
    print([(r["code"], r["values"]["after"]["extra"]) for r in findings])
