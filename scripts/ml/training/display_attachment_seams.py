"""Render locked roof comparisons with original survey coordinates and native photos."""

import json
from pathlib import Path

from . import display_join_review as prior
from .score_extension_check import CACHE, NAME, OUT, SETS, check, read


def build():
    check()
    report = read(OUT / "report.json")
    from .freeze_extension_check import digest

    returns = read(OUT / "return-check.json")
    assert returns["locked"] == digest(OUT / "locked.json")
    cards = []
    for g in SETS:
        draws = read(OUT / (g + "-drawings.json"))
        for r in read(CACHE / (g + "-scores.json")):
            d = draws.get(str(r["index"]), {})
            if not d:
                continue
            alt = returns["groups"][g]["changes"].get(str(r["index"]))
            if alt:
                assert alt["uid"] == r["uid"] and r["proposed"] == alt["before"]
                c = prior.record(
                    r,
                    d["proposed"],
                    alt,
                    r["proposed"],
                    alt["after"],
                    "Garden check",
                    "Nearer edge",
                    "-return",
                )
                c["path"] = "../../" + c["path"]
                cards.append(c)
            for mode in ("proposed", "straight", "queue"):
                if mode == "queue":
                    if "queue" not in r or g != NAME:
                        continue
                    left = "baseline"
                    tag = "Review queue"
                    e = d["deferred"]
                elif mode == "straight":
                    if not d.get("straight"):
                        continue
                    left = "proposed"
                    tag = "Shadow check"
                    e = d["straight"]
                else:
                    if r["proposed"] == r["baseline"] == r["trial"]:
                        continue
                    left = "baseline"
                    tag = (
                        "New towns"
                        if g == NAME
                        else "First test"
                        if g in ("garageWest", "garageEast")
                        else "Earlier roofs"
                    )
                    e = d["proposed"]
                label = r["id"] + ("-" + mode if mode != "proposed" else "")
                c = prior.record(r, d[left], e, r[left], r[mode], tag, d["reason"])
                c["id"] = label
                c["path"] = "../../" + c["path"]
                if mode == "proposed":
                    trial = prior.record(
                        r, d[left], d["trial"], r[left], r["trial"], tag, d["reason"]
                    )
                    c["trial"] = trial["outline"]
                    c["mid"] = r["trial"]
                c["order"] = d.get("order")
                cards.append(c)
    assert len({r["id"] for r in cards}) == len(cards)
    priority = [
        "B764E6D3",
        "B764E6D3-return",
        "52DF57F0",
        "54907270-C",
        "922CFEE4-C",
        "987E7170",
        "817F9945",
        "6394ED7A",
        "F9EBB018-straight",
    ]

    def key(c):
        if c["id"] in priority:
            return priority.index(c["id"])
        if c["label"] == "New towns":
            return len(priority)
        if c["label"] == "Review queue":
            return 100 + c["order"]
        return len(priority) + 1

    cards.sort(key=key)
    cases = {k: report[k] for k in ["confirmation", "first", "regression"]}
    html = Path(__file__).with_name("attachment_review.html").read_text()
    (OUT / "index.html").write_text(
        html.replace("__REPORT__", json.dumps(cases)).replace(
            "__CASES__", json.dumps(cards, separators=(",", ":"), allow_nan=False)
        )
    )
    print(len(cards), "comparisons checked against survey areas")


if __name__ == "__main__":
    build()
