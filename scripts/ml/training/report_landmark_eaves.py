"""Build one local review page. Copy no human or check photos into the training pack."""

import json
import os
from pathlib import Path

from .capture_landmark_eaves import OUT, WORK, digest, read
from .judge_landmark_eaves import check
from .pack_landmark_eaves import INDEX, PACK


def main():
    check()
    if digest(PACK / "index.json") != read(INDEX)["manifest"]:
        raise ValueError("Manifest")
    for name, sha in read(INDEX)["files"].items():
        if digest(PACK / name) != sha:
            raise ValueError(name)
    train = read(PACK / "review.json")["rows"]
    drafts = read(OUT / "drafts.json")
    rows = []
    for r in train:
        r["photo"] = os.path.relpath(PACK / r["photo"], OUT)
        r["title"] = r["id"] + " · " + r["region"]
        x, y, _ = r["crop"]
        r["draft"] = [[i + x, j + y] for i, j in drafts[r["id"]]["p"]]
        r["group"] = "corpus"
        rows.append(r)
    data = read(WORK / "dashboard.json")
    scores = data["summary"]["scores"]
    for r in data["rows"]:
        if r["kind"] not in ("local", "new"):
            continue
        if digest(OUT / r["photo"]) != r["sha"]:
            raise ValueError(r["id"])
        rows.append({k: v for k, v in r.items() if k not in {"choices", "reg"}})
    doc = dict(rows=rows, scores=scores, shifts=data["summary"]["shifts"])
    page = Path(__file__).with_name("report_landmark_eaves.html").read_text()
    payload = json.dumps(doc, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (OUT / "index.html").write_text(page.replace("__REPORT__", payload))


if __name__ == "__main__":
    main()
