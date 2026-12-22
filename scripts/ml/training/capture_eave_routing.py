"""Read-only photo-space diagnostics across the local archive. Never fit these shifts."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .. import roof_capture_review as cross
from . import diagnose_redrawn_eaves as earlier
from . import freeze_eave_routing as frozen
from .mooroolbark_eave_pairs import HISTORY
from .reserve_eave_routing import OUT, digest, read, save


def pairs():
    headers = {}
    for c in read(HISTORY)["changes"]:
        if c["kind"] == "item" and c["operation"] != "delete":
            item = c["document"]
            headers.setdefault(c["id"], item["metadata"].get("addr"))
    wider = frozen.local.parts.PREV
    meta = read(wider / "predictions.json")["rows"]
    for a in read(frozen.local.FOLDER / "local-inputs.json"):
        k = a["id"]
        base = headers[k]["base"]
        src = a["sourceFrame"]
        file = Path("data/scenes") / a["scene"] / (src + ".png")
        if digest(file) != src or base["imageSha256"] != src:
            raise ValueError("Wrong source capture")
        spec = earlier.vic.frame(a["scene"], base["modelSignature"], src)
        native = cv2.imread(str(file), 0)
        if native.shape != (spec["image_height"], spec["image_width"]):
            raise ValueError("Wrong native dimensions")
        frame = meta[k]["frame"]
        x, y = frame["offset"]
        a0, b0, x2, y2 = a["bounds"]
        w, h = x2 - a0, y2 - b0
        if min(x, y) < 16 or (np.array(frame["bounds"][:2]) + [x, y] != [a0, b0]).any():
            raise ValueError("Different chip coordinates")
        targetfile = wider / frame["src"]
        chip = Path(a["image"]["path"])
        if digest(targetfile) != frame["chipSha256"] or digest(chip) != a["image"]["sha256"]:
            raise ValueError("Wrong Vicmap capture")
        target = cv2.imread(str(targetfile))
        if not np.array_equal(target[y : y + h, x : x + w], cv2.imread(str(chip))):
            raise ValueError("Inner and outer grids differ")
        pts = earlier.vic.world([[0, 0], [100, 0], [0, 100]], spec) - [a0, b0]
        warp = np.column_stack(((pts[1:] - pts[0]).T / 100, pts[0]))
        anchor = cv2.warpAffine(native, warp, (w, h))
        search = cv2.cvtColor(
            target[y - 16 : y + h + 16, x - 16 : x + w + 16], cv2.COLOR_BGR2GRAY
        )
        yield a, anchor, search


def assess(original, search):
    half = earlier.match(original, search)
    return dict(
        halves=half.tolist() if half is not None else None,
        regions=cross.compare(original, search),
    )


def main():
    cv2.setNumThreads(1)
    if read(frozen.LOCK) != frozen.signature():
        raise ValueError("Changed baseline")
    batch = list(pairs())
    records = []
    for i, (a, anchor, search) in enumerate(batch):
        # Same pixel size and padding, but a different scene and source frame.
        for j in range(1, len(batch)):
            b, _, control = batch[(i + len(batch) // 2 + j) % len(batch)]
            if (
                b["scene"] != a["scene"]
                and b["sourceFrame"] != a["sourceFrame"]
                and np.linalg.norm(np.array(b["bounds"][:2]) - a["bounds"][:2]) > 2000
            ):
                break
        else:
            raise ValueError("Missing wrong-photo control")
        decoy = cv2.resize(control, search.shape[::-1], interpolation=cv2.INTER_LINEAR)
        records.append(
            dict(
                code=a["id"],
                sha=a["image"]["sha256"],
                original=a["sourceFrame"],
                negative=b["id"],
                pair=assess(anchor, search),
                wrong=assess(anchor, decoy),
            )
        )
    file = OUT / "captures.json"
    save(
        file,
        dict(
            driver=digest(Path(__file__)),
            matcher=digest(Path(cross.__file__)),
            earlier=digest(Path(earlier.__file__)),
            rows=records,
        ),
    )
    # Only join to the engine after saving the pixel-only measurements.
    source = {v["code"]: v for v in read(frozen.INPUT)["local"]}
    answers = []
    for r in records:
        v = source[r["code"]]
        if v["sha"] != r["sha"]:
            raise ValueError("Unpaired original")
        shift = v["action"].get("shift")
        if shift is None:
            continue
        answers.append(
            dict(
                code=r["code"],
                shift=shift,
                g=v["g"],
                check=cross.review(**r["pair"], expected_m=shift, g=v["g"]),
                decoy=cross.review(**r["wrong"], expected_m=shift, g=v["g"]),
            )
        )
    if len(source) != len(records) or len({v["code"] for v in records}) != len(source):
        raise ValueError("Incomplete coverage")
    save(
        OUT / "display.json",
        dict(parent=digest(frozen.LOCK), captures=digest(file), reviewOnly=True, answers=answers),
    )
    print(
        len(records),
        Counter(v["check"]["state"] for v in answers),
        Counter(v["decoy"]["state"] for v in answers),
    )


if __name__ == "__main__":
    main()
