"""Verify the frozen, on-disk JSON bytes, including the original tuple-valued coordinates."""

import json

import cv2

from . import freeze_eave_routing as run


def main():
    cv2.setNumThreads(1)
    run.verify()
    run.check(run.read(run.OUT / "allocation.json")["items"], run.history())
    if run.read(run.LOCK) != run.signature():
        raise ValueError("Unverified trial")
    blob = json.dumps(run.generate(), sort_keys=True, allow_nan=False, separators=(",", ":"))
    if run.INPUT.read_bytes() != blob.encode():
        raise ValueError("Prediction drift")
    print("Byte-identical", run.digest(run.INPUT), "lock", run.digest(run.LOCK))


if __name__ == "__main__":
    main()
