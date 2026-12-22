"""Check image-only alignment on independent strips *outside* the disputed crop."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .. import roof_capture_review as cross
from . import capture_eave_routing as inner
from .reserve_eave_routing import OUT, digest, read, save

PAD = 96
RADIUS = 16


def context(anchor, search):
    h, w = anchor.shape
    if min(h, w) <= 2 * PAD or search.shape != (h + 2 * RADIUS, w + 2 * RADIUS):
        raise ValueError("Context grid changed")
    # The four bands and their target search windows never use the inner roof pixels.
    shifts = []
    for y, b, x, r in [
        (PAD, h - PAD, 0, PAD - RADIUS),
        (PAD, h - PAD, w - PAD + RADIUS, w),
        (0, PAD - RADIUS, PAD, w - PAD),
        (h - PAD + RADIUS, h, PAD, w - PAD),
    ]:
        ref = anchor[y:b, x:r]
        tile = search[y : b + 2 * RADIUS, x : r + 2 * RADIUS]
        if (ref > 0).mean() < 0.85 or ref.std() < 4:
            shifts.append(None)
            continue
        corr = cv2.matchTemplate(tile, ref, cv2.TM_CCOEFF_NORMED)
        _, peak, _, loc = cv2.minMaxLoc(corr)
        d = np.array(loc) - RADIUS
        shifts.append(d if peak >= 0.4 and abs(d).max() < RADIUS else None)
    candidates = []
    for a, b in (shifts[:2], shifts[2:]):
        if a is None or b is None:
            continue
        if np.linalg.norm(a - b) > 2.5:
            return dict(shift=None, reason="strips disagree")
        candidates.append((a + b) / 2)
    if not candidates:
        return dict(shift=None, reason="missing opposing strips")
    if np.linalg.norm(candidates[0] - candidates[-1]) > 2.5:
        return dict(shift=None, reason="pairs disagree")
    return dict(
        shift=np.mean(candidates, axis=0).tolist(),
        pairs=len(candidates),
        reason="opposite strips",
    )


def wider():
    meta = inner.frozen.local.parts.PREV
    refs = read(meta / "predictions.json")["rows"]
    headers = {}
    for item in read(inner.HISTORY)["changes"]:
        if item["kind"] == "item" and item["operation"] != "delete":
            headers.setdefault(item["id"], item["document"]["metadata"].get("addr"))
    for a in read(inner.frozen.local.FOLDER / "local-inputs.json"):
        key = a["id"]
        frame = refs[key]["frame"]
        src = Path("data/scenes") / a["scene"] / (a["sourceFrame"] + ".png")
        dst = meta / frame["src"]
        if digest(src) != a["sourceFrame"] or digest(dst) != frame["chipSha256"]:
            raise ValueError("Photo changed")
        f = inner.earlier.vic.frame(
            a["scene"], headers[key]["base"]["modelSignature"], a["sourceFrame"]
        )
        left, top, right, bottom = a["bounds"]
        origin = inner.earlier.vic.world([[0, 0], [100, 0], [0, 100]], f) - [left, top] + PAD
        affine = np.column_stack(((origin[1:] - origin[0]).T / 100, origin[0]))
        w, h = right - left + PAD * 2, bottom - top + PAD * 2
        ref = cv2.warpAffine(cv2.imread(str(src), 0), affine, (w, h))
        x, y = np.array(frame["offset"]) - PAD - RADIUS
        if x < 0 or y < 0:
            raise ValueError("Insufficient context")
        ext = cv2.imread(str(dst), 0)[y : y + h + 2 * RADIUS, x : x + w + 2 * RADIUS]
        yield key, ref, ext


def main():
    cv2.setNumThreads(1)
    report = read(OUT / "captures.json")
    if (
        report["driver"] != digest(Path(inner.__file__))
        or report["matcher"] != digest(Path(cross.__file__))
        or inner.frozen.signature() != read(inner.frozen.LOCK)
    ):
        raise ValueError("Stale photo checks")
    data = {k: (a, b) for k, a, b in wider()}
    summary = []
    for v in report["rows"]:
        k = v["code"]
        ref, b = data[k]
        wrong = cv2.resize(data[v["negative"]][1], b.shape[::-1], interpolation=cv2.INTER_LINEAR)
        summary.append(dict(code=k, pair=context(ref, b), wrong=context(ref, wrong)))
    file = OUT / "context.json"
    save(
        file,
        dict(rows=summary, parent=digest(OUT / "captures.json"), code=digest(Path(__file__))),
    )
    proposed = {r["code"]: r for r in read(OUT / "display.json")["answers"]}
    findings = []
    for item, bands in zip(report["rows"], summary, strict=True):
        if item["code"] not in proposed:
            continue
        src = proposed[item["code"]]
        checks = {}
        for key in ("pair", "wrong"):
            a = item[key]
            q = cross.review(a["halves"], bands[key], src["shift"], src["g"])
            if (
                "disagree" in bands[key]["reason"]
                or a["regions"]["reason"] == "inconsistent regions"
                or cross.review(**a, expected_m=src["shift"], g=src["g"])["state"]
                == "conflicting photo evidence"
            ):
                q = dict(state="conflicting photo evidence", displayPx=None)
            checks[key] = q
        findings.append(dict(code=item["code"], **checks))
    save(
        OUT / "review.json",
        dict(
            context=digest(file),
            display=digest(OUT / "display.json"),
            answers=findings,
            reviewOnly=True,
        ),
    )
    print(
        Counter(v["pair"]["state"] for v in findings),
        Counter(v["wrong"]["state"] for v in findings),
    )


if __name__ == "__main__":
    main()
