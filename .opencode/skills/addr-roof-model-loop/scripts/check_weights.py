"""Compare a same-schema numeric NPZ edit against a pinned parent. Never write a model."""

import argparse
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np


def limits(specs):
    result = {}
    for spec in specs:
        target, count, delta = spec.split(":")
        name, sep, col = target.partition("@")
        column = int(col) if sep else None
        n, bound = int(count), float(delta)
        if not name or name in result or n < 1 or not math.isfinite(bound) or bound <= 0:
            raise ValueError(f"Invalid or repeated edit budget {spec}")
        if column is not None and column < 0:
            raise ValueError("Use a nonnegative final-axis index")
        result[name] = (column, n, bound)
    return result


def load(path, pin=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if pin is not None and digest != pin:
        raise ValueError("Parent hash differs from the registered SHA-256")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.namelist()
        if (
            not members
            or len(set(members)) != len(members)
            or any(not m.endswith(".npy") for m in members)
        ):
            raise ValueError("Expected unique numeric NPZ entries")
    with np.load(io.BytesIO(data), allow_pickle=False) as pack:
        arrays = dict(pack)
    for name, x in arrays.items():
        if x.dtype.kind not in "biuf" or not np.isfinite(x).all():
            raise ValueError(f"Invalid or non-finite array {name}")
    return digest, arrays


def audit(parent, candidate, pin, allow):
    old_sha, old = load(parent, pin)
    new_sha, new = load(candidate)
    if old.keys() != new.keys() or not allow.keys() <= old.keys():
        raise ValueError("Array names changed or budget mentions an unknown array")
    edits = {}
    for k, x in old.items():
        y = new[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"Schema changed for {k}")
        if x.tobytes() == y.tobytes():
            continue
        if k not in allow or x.dtype.kind != "f":
            raise ValueError(f"Protected array changed {k}")
        col, count, bound = allow[k]
        if col is not None:
            if not x.ndim or col >= x.shape[-1]:
                raise ValueError(f"Invalid final-axis index for {k}")
            outside = np.arange(x.shape[-1]) != col
            if x[..., outside].tobytes() != y[..., outside].tobytes():
                raise ValueError(f"Unexpected output changed in {k}")
        with np.errstate(over="ignore"):
            shift = np.abs(y.astype(np.float64) - x.astype(np.float64))
        n = int(np.count_nonzero(shift))
        peak = float(shift.max())
        if not n or n > count or not math.isfinite(peak) or peak > bound:
            raise ValueError(f"Outside edit budget for {k} ({n} values, maximum delta {peak})")
        at = tuple(int(i) for i in np.unravel_index(shift.argmax(), shift.shape))
        edits[k] = {
            "count": n,
            "maxAbs": peak,
            "at": at,
            "before": float(x[at]),
            "after": float(y[at]),
        }
    if not edits:
        raise ValueError("No numerical change")
    return {"parent": old_sha, "candidate": new_sha, "edits": edits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--parent-sha", required=True)
    parser.add_argument(
        "--allow",
        action="append",
        required=True,
        metavar="ARRAY[@FINAL_INDEX]:MAX_COUNT:MAX_ABS_DELTA",
    )
    args = parser.parse_args()
    result = audit(args.parent, args.candidate, args.parent_sha, limits(args.allow))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        sys.exit(f"Hold for investigation. {exc}")
