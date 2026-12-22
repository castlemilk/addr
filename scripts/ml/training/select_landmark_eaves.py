"""Mine difficult development crops without showing the SAM outlines to the reader."""

import json
from unittest.mock import patch

import cv2
import numpy as np

from . import select_eave_observer as base
from .capture_landmark_eaves import OUT, WORK, read, verify


def seal(p, x):
    if not p.exists():
        p.write_text(json.dumps(x, indent=2))
    if read(p) != x:
        raise ValueError("Drift " + str(p))


def mine(k, r):
    file = WORK / "features" / (r["sha"] + ".npz")
    with np.load(file) as z:
        assert str(z["source"]) == r["sha"] and str(z["encoder"]) == base.WEIGHT
        masks = np.unpackbits(z["masks"], axis=2)
        scores = z["scores"]
    valid = []
    for j, (mask, s) in enumerate(zip(masks, scores, strict=True)):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        (cx, cy), (a, b), _ = cv2.minAreaRect(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        if (
            min(a, b) < 65
            or a * b < 14000
            or max(w, h) > 330
            or min(x, y) < 22
            or max(x + w, y + h) > 1130
            or s < 0.40
        ):
            continue
        fullness = cv2.contourArea(cnt) / (a * b)
        if fullness < 0.52:
            continue
        # Prefer low-confidence detections and material steps over tiny sheds.
        rank = abs(fullness - 0.805) + 0.43 * abs(float(s) - 0.69) + 0.05 * (a * b < 23000)
        valid.append((rank, j, [x + w // 2, y + h // 2], fullness, float(s)))
    keep = []
    for _rank, j, c, frac, score in sorted(valid):
        if len(keep) >= 2:
            break
        if any(np.linalg.norm(np.subtract(v["centre"], c)) < 285 for v in keep):
            continue
        keep.append(dict(key=k, centre=c, index=j, fullness=frac, score=score))
    return keep


def main():
    verify()
    catalog = read(WORK / "catalog.json")
    with patch.object(base, "WORK", WORK):
        checks = [base.choose(k, r) for k, r in catalog.items() if r["role"] == "check"]
    seal(WORK / "check.json", checks)
    mined = [z for k, r in catalog.items() if r["role"] == "train" for z in mine(k, r)]
    seal(WORK / "mined.json", mined)
    # Other physical subjects on eligible Vicmap imagery. Centres chosen from the unmarked view.
    picks = {
        2: [[357, 205], [340, 302], [215, 377]],
        10: [[340, 133]],
        23: [[298, 333], [397, 436]],
        39: [[328, 249], [380, 112]],
        44: [[188, 350]],
        47: [[138, 213], [463, 263]],
        48: [[287, 280]],
        49: [[117, 237], [440, 233]],
        50: [[108, 247], [273, 265]],
        51: [[467, 251]],
        56: [[299, 273], [484, 244], [165, 246]],
        57: [[340, 135], [170, 360]],
        58: [[302, 408], [373, 217], [572, 265]],
        59: [[425, 507]],
        67: [[657, 222], [405, 481], [641, 485]],
        69: [[334, 423], [351, 147]],
        70: [[247, 325], [381, 360], [613, 478]],
        71: [[280, 111], [230, 414]],
        72: [[302, 257], [275, 434], [526, 354]],
    }
    rows = []

    def add(id_, k, r, c, w, role):
        if r["role"] != role:
            raise ValueError("Role mismatch")
        left, top = np.maximum(
            np.minimum(
                np.array(c) - w // 2,
                np.array(r["bounds"][2:]) - r["bounds"][:2] - w
                if "bounds" in r
                else [1152 - w] * 2,
            ),
            0,
        )
        rows.append(
            dict(
                id=id_,
                key=k,
                photo=r["photo"],
                sha=r["sha"],
                g=r["g"],
                role=role,
                crop=[int(left), int(top), w],
            )
        )

    index = read(OUT.parent / "local-returns/split.json")["rows"]
    for k, centres in picks.items():
        for c in centres:
            add(f"V{len(rows):02d}", str(k), index[str(k)], c, 300, "train")
    for j, o in enumerate(mined):
        add(f"A{j:02d}", o["key"], catalog[o["key"]], o["centre"], 400, "train")
    for j, r in enumerate(checks):
        if "code" not in r:
            continue
        c = r["crop"]
        centre = [c["left"] + c["width"] // 2, c["top"] + c["height"] // 2]
        add(f"H{j:02d}", r["key"], catalog[r["key"]], centre, max(320, c["width"]), "check")
    seal(OUT / "sources.json", rows)
    print("Selected", len(mined), sum("code" in r for r in checks), len(rows))


if __name__ == "__main__":
    main()
