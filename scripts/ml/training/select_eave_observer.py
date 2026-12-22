"""Build the blind packet by detector confidence and rectangularity, before inspecting any marks."""

import json

import cv2
import numpy as np

from .capture_eave_observer import WEIGHT, WORK, digest, read


def choose(key, r):
    if digest(r["photo"]) != r["sha"]:
        raise ValueError(key)
    with np.load(WORK / "features" / (r["sha"] + ".npz")) as data:
        if str(data["source"]) != r["sha"] or str(data["encoder"]) != WEIGHT:
            raise ValueError(key)
        masks = np.unpackbits(data["masks"], axis=2)
        scores = data["scores"]
    candidates = []
    for i, (mask, score) in enumerate(zip(masks, scores, strict=True)):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or score < 0.50:
            continue
        cnt = max(contours, key=cv2.contourArea)
        (cx, cy), (w, h), angle = cv2.minAreaRect(cnt)
        if min(w, h) < 48 or max(w, h) > 450 or w * h < 3600:
            continue
        frac = cv2.contourArea(cnt) / (w * h)
        rect = cv2.boxPoints(((cx, cy), (w, h), angle))
        if frac < 0.855 or rect.min() < 45 or rect.max() >= 1107:
            continue
        side = int(np.ceil(np.max(np.ptp(rect, axis=0)))) + 86
        left, top = [int(np.clip(round(v - side / 2), 0, 1152 - side)) for v in (cx, cy)]
        candidates.append(
            dict(
                score=float(score),
                fraction=frac,
                proposal=i,
                ring=rect.tolist(),
                crop=dict(left=left, top=top, width=side, height=side),
            )
        )
    row = dict(key=key, file=r["photo"], detections=len(scores), eligible=len(candidates))
    if candidates:
        row.update(max(candidates, key=lambda x: x["fraction"] * x["score"]))
        row["code"] = "R" + r["sha"][:5]
    return row


def main():
    rows = [choose(k, r) for k, r in read(WORK / "catalog.json").items() if r["role"] == "check"]
    out = WORK / "selected.json"
    if not out.exists():
        out.write_text(json.dumps(rows, indent=2))
    if rows != read(out):
        raise ValueError("Selection drift")
    print(
        "Windows",
        len(rows),
        "detections",
        sum(r["detections"] for r in rows),
        "eligible",
        sum(r["eligible"] for r in rows),
        "selected",
        sum("crop" in r for r in rows),
    )


if __name__ == "__main__":
    main()
